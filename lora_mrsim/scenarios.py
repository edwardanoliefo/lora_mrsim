"""
Scenario plug-ins. Each returns a pandas DataFrame, one row per transmission
attempt, with the metrology-aware outputs and the conventional-simulator
outputs side by side (columns prefixed base_).
"""

import numpy as np
import pandas as pd

from . import propagation as prop
from .baseline import conventional_sample
from .receiver import SX1276Receiver, SX1262Receiver, Unit, KNOWN_UNITS


def _attach_baseline(df, rng, sf, bw_hz, table, n_ext=None):
    b = conventional_sample(df["P_in"].to_numpy(), rng, sf=sf, bw_hz=bw_hz, table=table,
                            N_ext=n_ext)
    df["base_D"] = b["D"]
    df["base_rssi"] = b["rssi"]
    df["base_snr"] = b["snr"]
    return df


def _make_unit(unit, rng):
    if isinstance(unit, Unit):
        return unit
    if unit in KNOWN_UNITS:
        return KNOWN_UNITS[unit]
    if unit == "RANDOM":
        return Unit.random("RANDOM", rng)
    return Unit(str(unit))


def _receiver(silicon, unit):
    return SX1262Receiver(unit) if silicon == "SX1262" else SX1276Receiver(unit)


# ----------------------------------------------------------------------------- distance walk
def distance_walk(cfg, rng):
    """Fixed receiver, transmitter visits locations along a route, several attempts per location."""
    n_loc = cfg["N_LOCATIONS"]
    if cfg.get("LOG_SPACING", True):
        d_loc = np.geomspace(cfg["D_MIN_M"], cfg["D_MAX_M"], n_loc)
    else:
        d_loc = np.linspace(cfg["D_MIN_M"], cfg["D_MAX_M"], n_loc)
    xy = np.column_stack([d_loc, np.zeros(n_loc)])             # straight route
    reps = cfg["ATTEMPTS_PER_LOCATION"]
    loc = np.repeat(np.arange(n_loc), reps)
    d = d_loc[loc]
    pl = _path_loss(cfg)
    frames = []
    unit = _make_unit(cfg.get("UNIT", "BENCH_RFM95"), rng)
    tx_ppm = cfg.get("TX_CRYSTAL_PPM", 0.0)
    for sf in cfg["SF_LIST"]:
        lb = prop.link_budget(d, pl, cfg["TX_POWER_DBM"], rng, xy=xy, location_index=loc,
                              shadow_sigma_db=cfg["SHADOW_SIGMA_DB"], shadow_corr_m=cfg["SHADOW_CORR_M"],
                              fading=cfg["FADING"], fading_m=cfg.get("NAKAGAMI_M", 1.0),
                              rician_k_db=cfg.get("RICIAN_K_DB", 6.0),
                              extra_loss_db=cfg.get("EXTRA_LOSS_DB", 0.0))
        n_ext = prop.ambient_noise(len(d), cfg.get("EXTERNAL_NOISE_DBM"), rng)
        for silicon, driver in cfg["RECEIVERS"]:
            rx = _receiver(silicon, unit)
            out = rx.process(lb["P_in"], n_ext, sf=sf, bw_hz=cfg["BW_HZ"], freq_hz=cfg["FREQ_HZ"],
                             driver=driver, tx_crystal_ppm=tx_ppm, rng=rng)
            df = pd.DataFrame({k: out[k] for k in ("P_in", "N_eff", "gamma_true", "D", "U", "V", "G",
                                                   "rssi", "snr", "idle_rssi", "cfo_khz")})
            df.insert(0, "location_id", loc)
            df.insert(1, "distance_m", d)
            df.insert(2, "attempt", np.tile(np.arange(reps), n_loc))
            df["mean_P"] = lb["mean_P"]
            df["shadow"] = lb["shadow"]
            df["fade"] = lb["fade"]
            df["sf"], df["bw_hz"], df["silicon"], df["driver"], df["unit"] = sf, cfg["BW_HZ"], silicon, driver, unit.name
            df = _attach_baseline(df, rng, sf, cfg["BW_HZ"], cfg["BASELINE_TABLE"],
                                  None if cfg.get("EXTERNAL_NOISE_DBM") is None else n_ext)
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _path_loss(cfg):
    m = cfg["PATH_LOSS_MODEL"]
    if m == "log_distance":
        return prop.log_distance(d0_m=cfg["D0_M"], n=cfg["PL_EXPONENT"], pl0_db=cfg["PL0_DB"])
    if m == "okumura_hata":
        return prop.okumura_hata(cfg["FREQ_HZ"], cfg.get("HB_M", 30.0), cfg.get("HM_M", 1.5),
                                 cfg.get("HATA_ENV", "urban_small"))
    if m == "free_space":
        return prop.free_space(cfg["FREQ_HZ"])
    raise ValueError(m)


# ----------------------------------------------------------------------------- conducted sweeps
def level_sweep(cfg, rng):
    """Conducted level sweep: no fading, no shadowing (v15/v17 bench equivalent)."""
    levels = np.arange(cfg["LEVEL_MAX_DBM"], cfg["LEVEL_MIN_DBM"] - 1e-9, -cfg["LEVEL_STEP_DB"])
    reps = cfg["TRIGGERS_PER_LEVEL"]
    p = np.repeat(levels, reps)
    frames = []
    for sf in cfg["SF_LIST"]:
        for silicon, driver in cfg["RECEIVERS"]:
            rx = _receiver(silicon, _make_unit(cfg.get("UNIT", "BENCH_RFM95"), rng))
            out = rx.process(p, None, sf=sf, bw_hz=cfg["BW_HZ"], freq_hz=cfg["FREQ_HZ"], driver=driver, rng=rng)
            df = pd.DataFrame({k: out[k] for k in ("P_in", "N_eff", "gamma_true", "D", "U", "V", "G", "rssi", "snr")})
            df["sf"], df["silicon"], df["driver"] = sf, silicon, driver
            frames.append(_attach_baseline(df, rng, sf, cfg["BW_HZ"], cfg["BASELINE_TABLE"]))
    return pd.concat(frames, ignore_index=True)


def noise_sweep(cfg, rng):
    """Fixed desired signal, AWGN stepped. C/N is given in the generator noise bandwidth."""
    cn_gen = np.asarray(cfg["CN_GENERATOR_DB"], float)
    cn_in = cn_gen + 10 * np.log10(cfg["GEN_NOISE_BW_HZ"] / cfg["BW_HZ"])
    reps = cfg["TRIGGERS_PER_LEVEL"]
    p = np.full(len(cn_in) * reps, cfg["SIGNAL_DBM"])
    n_ext = np.repeat(cfg["SIGNAL_DBM"] - cn_in, reps)
    frames = []
    for sf in cfg["SF_LIST"]:
        for silicon, driver in cfg["RECEIVERS"]:
            rx = _receiver(silicon, _make_unit(cfg.get("UNIT", "BENCH_RFM95"), rng))
            out = rx.process(p, n_ext, sf=sf, bw_hz=cfg["BW_HZ"], freq_hz=cfg["FREQ_HZ"], driver=driver, rng=rng)
            df = pd.DataFrame({k: out[k] for k in ("P_in", "N_eff", "gamma_true", "D", "U", "V", "rssi", "snr")})
            df["cn_in_channel_db"] = np.repeat(cn_in, reps)
            df["N_ext"] = n_ext
            df["sf"], df["silicon"], df["driver"] = sf, silicon, driver
            frames.append(_attach_baseline(df, rng, sf, cfg["BW_HZ"], cfg["BASELINE_TABLE"], n_ext))
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------- receiver comparison
def receiver_comparison(cfg, rng):
    """Identical packets reported by several silicon/driver combinations (v17 Stage-B style)."""
    reps = cfg["PACKETS"]
    p = rng.normal(cfg["MEAN_INPUT_DBM"], cfg["INPUT_SD_DB"], reps)
    frames = []
    for sf in cfg["SF_LIST"]:
        for silicon, driver in cfg["RECEIVERS"]:
            r = np.random.default_rng(rng.integers(1 << 31))          # same packets, independent noise
            rx = _receiver(silicon, _make_unit(cfg.get("UNIT", "BENCH_RFM95"), rng))
            out = rx.process(p, None, sf=sf, bw_hz=cfg["BW_HZ"], freq_hz=cfg["FREQ_HZ"], driver=driver, rng=r)
            df = pd.DataFrame({k: out[k] for k in ("P_in", "D", "U", "V", "rssi", "snr")})
            df["packet"] = np.arange(reps)
            df["sf"], df["silicon"], df["driver"] = sf, silicon, driver
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------- network
def network(cfg, rng):
    """Nodes uniformly in a disc around one receiver. Fixed SF or distance-based SF."""
    n_nodes = cfg["N_NODES"]
    r = cfg["RADIUS_M"] * np.sqrt(rng.random(n_nodes))
    th = 2 * np.pi * rng.random(n_nodes)
    xy = np.column_stack([r * np.cos(th), r * np.sin(th)])
    reps = cfg["PACKETS_PER_NODE"]
    node = np.repeat(np.arange(n_nodes), reps)
    d = np.maximum(r[node], 1.0)
    pl = _path_loss(cfg)
    lb = prop.link_budget(d, pl, cfg["TX_POWER_DBM"], rng, xy=xy, location_index=node,
                          shadow_sigma_db=cfg["SHADOW_SIGMA_DB"], shadow_corr_m=cfg["SHADOW_CORR_M"],
                          fading=cfg["FADING"], fading_m=cfg.get("NAKAGAMI_M", 1.0))
    if cfg["SF_POLICY"] == "fixed":
        sf_node = np.full(n_nodes, cfg["SF_LIST"][0])
    else:                                    # smallest SF whose datasheet sensitivity + margin covers mean power
        from .baseline import TABLES
        tab = TABLES[cfg["BASELINE_TABLE"]]
        mean_loc = cfg["TX_POWER_DBM"] - pl(np.maximum(r, 1.0))
        sf_node = np.full(n_nodes, 12)
        for sf in range(12, 6, -1):
            sf_node = np.where(mean_loc - cfg.get("SF_MARGIN_DB", 10) >= tab[sf], sf, sf_node)
    frames = []
    unit = _make_unit(cfg.get("UNIT", "BENCH_RFM95"), rng)
    for sf in np.unique(sf_node):
        m = sf_node[node] == sf
        silicon, driver = cfg["RECEIVERS"][0]
        rx = _receiver(silicon, unit)
        out = rx.process(lb["P_in"][m], None, sf=int(sf), bw_hz=cfg["BW_HZ"], freq_hz=cfg["FREQ_HZ"],
                         driver=driver, rng=rng)
        df = pd.DataFrame({k: out[k] for k in ("P_in", "gamma_true", "D", "U", "V", "rssi", "snr")})
        df.insert(0, "node", node[m])
        df.insert(1, "distance_m", d[m])
        df["sf"], df["silicon"], df["driver"] = int(sf), silicon, driver
        frames.append(_attach_baseline(df, rng, int(sf), cfg["BW_HZ"], cfg["BASELINE_TABLE"]))
    return pd.concat(frames, ignore_index=True)


SCENARIOS = {
    "distance_walk": distance_walk,
    "level_sweep": level_sweep,
    "noise_sweep": noise_sweep,
    "receiver_comparison": receiver_comparison,
    "network": network,
}
