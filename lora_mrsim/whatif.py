"""
What-if engine. A scenario is a flat dict of settings. compare() runs a base
scenario and named variants and returns a summary table with differences from
the base, plus curves. sweep() varies one setting over a list of values.
"""

from copy import deepcopy

import numpy as np
import pandas as pd

from . import profiles, propagation as prop, theory
from .baseline import conventional_sample
from .receiver import SX1276Receiver, SX1262Receiver, Unit

DEFAULT = {
    # radio
    "sf": 7, "bw_hz": 125e3, "payload_bytes": 47, "cr": 1, "tx_power_dbm": 14.0, "freq_hz": 868.1e6,
    # receiver
    "silicon": "SX1276", "driver": "RAW", "profile": None, "unit_offset_db": 0.0,
    "rx_crystal_ppm": 0.0, "tx_crystal_ppm": 0.0, "temp_c": None, "nf_temp_coef": 0.0, "link_temp_coef": 0.0,
    # environment
    "external_noise_dbm": None,
    # propagation
    "path_loss_model": "log_distance", "pl0_db": 40.0, "d0_m": 1.0, "pl_exponent": 3.0,
    "hb_m": 30.0, "hm_m": 1.5, "hata_env": "urban_small",
    "tx_gain_db": 0.0, "rx_gain_db": 0.0, "cable_loss_db": 0.0, "extra_loss_db": 0.0,
    "shadow_sigma_db": 6.0, "fading": "rayleigh", "nakagami_m": 1.0,
    # evaluation
    "d_min_m": 20.0, "d_max_m": 20000.0, "n_distances": 40, "attempts": 400,
    "input_min_dbm": None, "input_max_dbm": None, "baseline_table": "SX1276_DATASHEET", "seed": 1,
}

SETTING_LABELS = {
    "sf": "Spreading factor", "bw_hz": "Bandwidth (Hz)", "payload_bytes": "Payload (bytes)", "cr": "Coding rate index",
    "tx_power_dbm": "Transmit power (dBm)", "freq_hz": "Carrier (Hz)", "silicon": "Silicon", "driver": "Driver",
    "unit_offset_db": "Unit RSSI offset (dB)", "rx_crystal_ppm": "Receiver crystal (ppm)",
    "tx_crystal_ppm": "Transmitter crystal (ppm)", "temp_c": "Temperature (degC)",
    "nf_temp_coef": "Noise-figure temp. coef. (dB/degC)", "link_temp_coef": "Link RSSI temp. coef. (dB/degC)", "external_noise_dbm": "External noise (dBm)",
    "pl_exponent": "Path-loss exponent", "pl0_db": "Loss at d0 (dB)", "shadow_sigma_db": "Shadowing SD (dB)",
    "fading": "Fading", "nakagami_m": "Nakagami m", "extra_loss_db": "Extra loss (dB)",
    "tx_gain_db": "TX antenna gain (dBi)", "rx_gain_db": "RX antenna gain (dBi)",
}


# Measured whole-link temperature slopes of reported RSSI (transmitter and receiver
# heated together, SF7, 125 kHz, 0-50 degC, TempLab). Boano, Cattani and Roemer,
# "Impact of Temperature Variations on the Reliability of LoRa", SENSORNETS 2018,
# doi:10.5220/0006605600390050. The paper does not split the slope between
# transmitter and receiver and does not report the noise floor, so the slope is
# applied as an effective link loss in the distance view only.
TEMPERATURE_PRESETS = {
    "Boano 2018, RFM95 (SX1276), link near -60 dBm": -0.073,
    "Boano 2018, RFM95 (SX1276), link near -80 dBm": -0.090,
    "Boano 2018, SX1272 (Nucleo L073RZ)": -0.111,
}


def temperature_loss_db(sc, t_ref=25.0):
    """Extra link loss (dB, >= 0 when hotter than t_ref for a negative coefficient)."""
    if sc.get("temp_c") is None or not sc.get("link_temp_coef"):
        return 0.0
    return -float(sc["link_temp_coef"]) * (float(sc["temp_c"]) - t_ref)


def make_receiver(sc):
    t = profiles.build_table(sc.get("profile"))
    if sc.get("nf_temp_coef"):
        t = profiles.build_table({"name": "what-if", "overrides": {"NF_TEMP_COEF": sc["nf_temp_coef"]}}, base=t)
    unit = Unit("what-if unit", sc.get("unit_offset_db", 0.0), sc.get("rx_crystal_ppm", 0.0))
    cls = SX1262Receiver if sc.get("silicon") == "SX1262" else SX1276Receiver
    return cls(unit, table=t)


def path_loss_fn(sc):
    m = sc["path_loss_model"]
    if m == "log_distance":
        return prop.log_distance(d0_m=sc["d0_m"], n=sc["pl_exponent"], pl0_db=sc["pl0_db"])
    if m == "okumura_hata":
        return prop.okumura_hata(sc["freq_hz"], sc["hb_m"], sc["hm_m"], sc["hata_env"])
    if m == "free_space":
        return prop.free_space(sc["freq_hz"])
    raise ValueError(m)


def _driver_for(sc):
    return sc["driver"] if sc.get("silicon") != "SX1262" else "RAW"


def evaluate(sc):
    sc = {**DEFAULT, **(sc or {})}
    rng = np.random.default_rng(sc["seed"])
    rx = make_receiver(sc)
    sf, bw, drv = int(sc["sf"]), float(sc["bw_hz"]), sc["driver"]
    n_ext = sc["external_noise_dbm"]
    temp = sc["temp_c"]
    t_loss = temperature_loss_db(sc, rx.v("T_REF"))
    summ = theory.link_summary(SX1276Receiver(rx.unit, rx.t), sf=sf, bw_hz=bw, payload_bytes=int(sc["payload_bytes"]),
                               cr=int(sc["cr"]), tx_power_dbm=sc["tx_power_dbm"],
                               gains_db=sc["tx_gain_db"] + sc["rx_gain_db"] - sc["cable_loss_db"] - sc["extra_loss_db"] - t_loss,
                               driver=_driver_for(sc), n_ext=n_ext)

    # ---- curves against input power (conducted view) ---------------------------
    pth = summ["50% threshold (dBm)"]
    lo = sc["input_min_dbm"] if sc["input_min_dbm"] is not None else pth - 12
    hi = sc["input_max_dbm"] if sc["input_max_dbm"] is not None else pth + 30
    levels = np.arange(lo, hi + 1e-9, 1.0)
    m = sc["attempts"]
    p = np.repeat(levels, m)
    o = rx.process(p, None if n_ext is None else np.full(p.size, n_ext), sf=sf, bw_hz=bw, freq_hz=sc["freq_hz"],
                   driver=drv, tx_crystal_ppm=sc["tx_crystal_ppm"], temp_c=temp, rng=rng,
                   cr=int(sc["cr"]), payload_bytes=int(sc["payload_bytes"]))
    b = conventional_sample(p, rng, sf=sf, bw_hz=bw, table=sc["baseline_table"], N_ext=n_ext)
    dfi = pd.DataFrame({"P_in": p, "dec": o["D"] == 3, "rssi": o["rssi"], "snr": o["snr"],
                        "base_dec": b["D"] == 3, "base_rssi": b["rssi"]})
    ci = dfi.groupby("P_in").agg(delivery=("dec", "mean"), rssi=("rssi", "mean"), snr=("snr", "mean"),
                                 base_delivery=("base_dec", "mean"), base_rssi=("base_rssi", "mean")).reset_index()

    # ---- curves against distance (field view) -----------------------------------
    dist = np.geomspace(sc["d_min_m"], sc["d_max_m"], int(sc["n_distances"]))
    loc = np.repeat(np.arange(dist.size), m)
    lb = prop.link_budget(dist[loc], path_loss_fn(sc), sc["tx_power_dbm"], rng, location_index=np.arange(loc.size),
                          shadow_sigma_db=sc["shadow_sigma_db"], fading=sc["fading"], fading_m=sc["nakagami_m"],
                          tx_gain_db=sc["tx_gain_db"], rx_gain_db=sc["rx_gain_db"],
                          cable_loss_db=sc["cable_loss_db"], extra_loss_db=sc["extra_loss_db"] + t_loss)
    # every attempt is a fresh location at that distance: curves are coverage averages over shadowing
    o2 = rx.process(lb["P_in"], None if n_ext is None else np.full(loc.size, n_ext), sf=sf, bw_hz=bw,
                    freq_hz=sc["freq_hz"], driver=drv, tx_crystal_ppm=sc["tx_crystal_ppm"], temp_c=temp, rng=rng,
                    cr=int(sc["cr"]), payload_bytes=int(sc["payload_bytes"]))
    b2 = conventional_sample(lb["P_in"], rng, sf=sf, bw_hz=bw, table=sc["baseline_table"], N_ext=n_ext)
    dfd = pd.DataFrame({"distance_m": dist[loc], "mean_P": lb["mean_P"], "P_in": lb["P_in"],
                        "dec": o2["D"] == 3, "rssi": o2["rssi"], "base_dec": b2["D"] == 3, "base_rssi": b2["rssi"]})
    cd = dfd.groupby("distance_m").agg(mean_input=("mean_P", "first"), delivery=("dec", "mean"),
                                       rssi=("rssi", "mean"), base_delivery=("base_dec", "mean"),
                                       base_rssi=("base_rssi", "mean")).reset_index()

    # energy per delivered packet (transmitter only; retransmit until delivered)
    e_pkt = summ["TX energy per packet (mJ)"]
    with np.errstate(divide="ignore"):
        ci["energy per delivered packet (mJ)"] = np.where(ci["delivery"] > 0, e_pkt / ci["delivery"], np.inf)
        cd["energy per delivered packet (mJ)"] = np.where(cd["delivery"] > 0, e_pkt / cd["delivery"], np.inf)

    def range_at(col, level):
        y = cd[col].to_numpy(); x = np.log10(cd["distance_m"].to_numpy())
        below = np.where(y < level)[0]
        if below.size == 0:
            return np.inf
        i = below[0]
        if i == 0:
            return float(cd["distance_m"].iloc[0])
        return float(10 ** np.interp(level, [y[i], y[i - 1]], [x[i], x[i - 1]]))

    summ.update({
        "range at 90% delivery (m)": range_at("delivery", 0.9),
        "range at 50% delivery (m)": range_at("delivery", 0.5),
        "conventional range at 50% (m)": range_at("base_delivery", 0.5),
        "temperature link loss (dB)": t_loss,
        "energy per delivered packet at 50% range (mJ)": e_pkt / 0.5,
        "energy per delivered packet at 90% range (mJ)": e_pkt / 0.9,
    })
    return {"summary": summ, "vs_input": ci, "vs_distance": cd, "scenario": sc}


def compare(base, variants):
    """variants: {name: {setting: value, ...}}. Returns (summary table, {name: result})."""
    results = {"base": evaluate(base)}
    for name, ov in variants.items():
        results[name] = evaluate({**DEFAULT, **(base or {}), **ov})
    rows = []
    b = results["base"]["summary"]
    for name, r in results.items():
        row = {"scenario": name}
        for k, v in r["summary"].items():
            row[k] = v
            if name != "base" and isinstance(v, (int, float)) and isinstance(b[k], (int, float)) \
                    and k not in ("SF", "LDRO") and np.isfinite(v) and np.isfinite(b[k]):
                row[f"change: {k}"] = v - b[k]
        rows.append(row)
    return pd.DataFrame(rows), results


def sweep(base, setting, values):
    rows = []
    res = {}
    for v in values:
        r = evaluate({**DEFAULT, **(base or {}), setting: v})
        res[v] = r
        rows.append({setting: v, **r["summary"]})
    return pd.DataFrame(rows), res
