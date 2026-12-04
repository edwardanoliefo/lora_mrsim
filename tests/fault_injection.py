"""
Fault-injection test of the dataset intake and the conformance check.

Clean field walks are simulated with the receiver model (random SF, path-loss exponent, shadowing,
board offset). Known faults are planted one at a time, at several strengths. Each dataset then goes
through the same steps as 'Check a dataset' in the interface:
    1. intake (automatic column detection and plausibility tests)
    2. reporting chain identified from the data
    3. conformance with theory (log-distance theory, fixed tolerances)
A dataset is STOPPED when intake asks or rejects, or the verdict is REFUSE, SPLIT or ABOVE_FLOOR.
Separately, the chain gate may measure an additive RSSI offset from the SNR anchor and ask the user to
acknowledge its removal before training; the test records that estimate against the true offset
(board offset plus any injected offset).
The test reports, per fault and strength, how often the dataset is stopped, and on clean data how often
it is stopped wrongly. Tolerances are the package defaults and are not tuned here.

Press Run in VS Code. Results go to OUTPUT_DIR.
"""

# ============================== SETTINGS =====================================
SETTINGS = {
    "REPLICATES": 200,              # datasets per fault and strength
    "SEED": 2026,
    "N_LOCATIONS": 25,
    "ATTEMPTS_PER_LOCATION": 30,
    "SESSIONS": 3,                  # repeated passes along the route (time blocks)
    "TX_POWER_DBM": 14.0,
    "PL0_DB_AT_1M": 40.0,
    "EXPONENT_RANGE": (2.5, 3.5),
    "SHADOW_SD_RANGE_DB": (2.0, 5.0),
    "THEORY": "log_distance",
    "THEORY_EXPONENT": 3.0,
    "WORKERS": 0,                   # 0 = all processor cores
    "OUTPUT_DIR": "fault_injection_results",
}
# =============================================================================

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lora_mrsim import conformance as cfm, ingest, provenance as pv, propagation as prop  # noqa: E402
from lora_mrsim.receiver import SX1276Receiver, Unit  # noqa: E402

SENS = {7: -124.1, 9: -129.5, 12: -137.6}     # simulated 50 % thresholds, 125 kHz (v15)

# fault name -> list of strengths (None = single case)
FAULTS = {
    "clean": [None],
    "rssi_column_is_node_id": [None],
    "rssi_sign_flipped": [None],
    "distance_in_km_labelled_m": ["all locations", "locations beyond 200 m only"],
    "sf_declared_too_low": ["SF9 as SF7", "SF12 as SF7"],
    "sf_declared_too_high": ["SF7 as SF12"],
    "rssi_offset_db": [2, 5, 10, 20],
    "rssi_drift_across_sessions_db": [2, 4, 8],
    "rssi_clipped_at_dbm": [-105, -110, -115],
    "rssi_missing_fraction": [0.05, 0.20],
    "duplicated_locations": [1, 3],
    "two_sfs_pooled_unlabelled": ["SF7+SF9"],
}


def simulate_walk(rng, sf, S):
    """One clean field walk as an archive would store it (one row per attempt)."""
    n_loc, reps = S["N_LOCATIONS"], S["ATTEMPTS_PER_LOCATION"]
    n_exp = rng.uniform(*S["EXPONENT_RANGE"])
    p_at = lambda d: S["TX_POWER_DBM"] - S["PL0_DB_AT_1M"] - 10 * n_exp * np.log10(d)
    d_min = 10 ** ((S["TX_POWER_DBM"] - S["PL0_DB_AT_1M"] + 65) / (10 * n_exp))          # about -65 dBm
    d_max = 10 ** ((S["TX_POWER_DBM"] - S["PL0_DB_AT_1M"] - SENS[sf] + 4) / (10 * n_exp))  # 4 dB past threshold
    d_loc = np.geomspace(d_min, d_max, n_loc)
    loc = np.repeat(np.arange(n_loc), reps)
    d = d_loc[loc]
    shadow = rng.normal(0, rng.uniform(*S["SHADOW_SD_RANGE_DB"]), n_loc)[loc]
    fade = prop.small_scale_fading(len(d), "rayleigh", rng)
    p_in = p_at(d) + shadow + fade
    unit = Unit.random("u", rng)
    rx = SX1276Receiver(unit)
    out = rx.process(p_in, None, sf=sf, bw_hz=125e3, freq_hz=868.1e6, driver="RAW", rng=rng)
    dec = out["D"] == 3
    att = np.tile(np.arange(reps), n_loc)
    session = att * S["SESSIONS"] // reps
    raw = pd.DataFrame({
        "Node": loc + 1,
        "Distance (m)": np.round(d, 1),
        "Received": dec.astype(int),
        "RSSI (dBm)": np.where(dec, out["rssi"], np.nan),
        "SNR (dB)": np.where(dec, out["snr"], np.nan),
        "SF": sf, "Bandwidth (kHz)": 125, "Freq (MHz)": 868.1,
        "Session": session,
        "Seq": session * 100000 + np.arange(len(d)),
    })
    raw = raw.sort_values(["Session", "Node", "Seq"]).reset_index(drop=True)
    raw.attrs["board_offset_db"] = float(unit.rssi_offset_db)
    return raw, n_exp


def inject(fault, strength, rng, S):
    """Clean or faulted dataset; returns (raw, overrides for intake, true additive RSSI offset)."""
    raw, ov, true_off = _inject(fault, strength, rng, S)
    return raw, ov, true_off


def _inject(fault, strength, rng, S):
    ov = {}
    if fault == "sf_declared_too_low":
        true_sf = 9 if strength == "SF9 as SF7" else 12
        raw, _ = simulate_walk(rng, true_sf, S)
        off = raw.attrs["board_offset_db"]
        raw["SF"] = 7
        return raw, ov, off
    if fault == "sf_declared_too_high":
        raw, _ = simulate_walk(rng, 7, S)
        off = raw.attrs["board_offset_db"]
        raw["SF"] = 12
        return raw, ov, off
    if fault == "two_sfs_pooled_unlabelled":
        a, _ = simulate_walk(rng, 7, S)
        b, _ = simulate_walk(rng, 9, S)
        b["Node"] += 1000
        off = np.nan                                 # two boards: no single true offset
        raw = pd.concat([a, b], ignore_index=True)
        raw["SF"] = 7
        return raw, ov, off
    sf = int(rng.choice([7, 9, 12]))
    raw, _ = simulate_walk(rng, sf, S)
    off = raw.attrs["board_offset_db"]
    r = raw["RSSI (dBm)"]
    if fault == "rssi_column_is_node_id":
        ov = {"rssi": "Node"}                      # the user picks the wrong column
    elif fault == "rssi_sign_flipped":
        raw["RSSI (dBm)"] = -r
    elif fault == "distance_in_km_labelled_m":
        if strength != "all locations":
            raw = raw[raw["Distance (m)"] > 200].reset_index(drop=True)
        raw["Distance (m)"] = raw["Distance (m)"] / 1000.0
    elif fault == "rssi_offset_db":
        raw["RSSI (dBm)"] = r + strength
        off += strength
    elif fault == "rssi_drift_across_sessions_db":
        raw["RSSI (dBm)"] = r + strength * raw["Session"] / (S["SESSIONS"] - 1)
    elif fault == "rssi_clipped_at_dbm":
        raw["RSSI (dBm)"] = np.where(r.notna(), np.maximum(r, strength), np.nan)
    elif fault == "rssi_missing_fraction":
        dec_idx = raw.index[raw["Received"] == 1]
        drop = rng.choice(dec_idx, int(round(strength * len(dec_idx))), replace=False)
        raw.loc[drop, "RSSI (dBm)"] = np.nan
    elif fault == "duplicated_locations":
        locs = sorted(raw["Node"].unique())
        for k in range(strength):                  # a near location's records filed under a far location
            src, dst = locs[k], locs[-1 - k]
            dist_dst = raw.loc[raw["Node"] == dst, "Distance (m)"].iloc[0]
            raw = raw[raw["Node"] != dst]
            cp = raw[raw["Node"] == src].copy()
            cp["Node"], cp["Distance (m)"] = dst, dist_dst
            raw = pd.concat([raw, cp], ignore_index=True)
    return raw, ov, off


def check(raw, ov, S):
    """The 'Check a dataset' pipeline. Returns one result row."""
    res = {"stage": "", "verdict": "", "chain": "", "reasons": "", "offset_ack_requested": False,
           "anchored_offset_db": np.nan}
    ink = ingest.detect(raw, mode="field", overrides=ov)
    if not ink.ok:
        res.update(stage="intake", verdict="ASKED",
                   reasons="; ".join(f"{i.label}: {i.status}" for i in ink.blocking))
        return res
    f = ink.frame
    subs, chain_flag, chains = [], False, []
    for (sf_v, bw_v, fq_v), part in ingest.split_configs(f):
        dec = part[part["decoded"] & part["rssi"].notna()]     # as in the interface; I3 scores the gaps
        cert, _ = pv.identify(dec, "rssi", "snr" if "snr" in dec else None, "order" if "order" in dec else None,
                              None, sf=int(sf_v), bw_hz=float(bw_v), freq_hz=float(fq_v))
        chains.append(f"{cert.status}/{cert.offset_status}/{len(cert.segments)}seg")
        if cert.status in ("IDENTIFIED", "RAW_REGISTERS_VERIFIED") and (
                cert.offset_status == "ANCHORED" or len(cert.segments) > 1):
            chain_flag = True                       # gate asks the user to acknowledge a correction
        if cert.physics_offset is not None:
            res["anchored_offset_db"] = float(cert.physics_offset)
        d = pd.DataFrame({"decoded": part["decoded"], "rssi": part["rssi"],
                          "snr": part["snr"] if "snr" in part else np.nan,
                          "x": part["distance_m"], "grp": part["location_id"]})
        if "block" in part:
            d["blk"] = part["block"]
        subs.append(cfm.assess(d, mode="field", sf=int(sf_v), bw_hz=float(bw_v), freq_hz=float(fq_v),
                               chain_status=cert.status, chain_consistency=cert.consistency,
                               x_col="x", group_col="grp", block_col="blk" if "blk" in d else None,
                               propagation_theory=S["THEORY"], n_theory=S["THEORY_EXPONENT"]))
    rep = subs[0] if len(subs) == 1 else cfm.combine(subs, mode="field")
    res["verdict"], res["chain"] = rep.verdict, "; ".join(chains)
    res["reasons"] = " | ".join(rep.reasons)
    if rep.verdict in ("REFUSE", "SPLIT", "ABOVE_FLOOR"):
        res["stage"] = "conformance"
    res["offset_ack_requested"] = chain_flag
    t = rep.table()
    res["learn_metrics"] = ",".join(sorted(set(t.loc[t.status == "LEARN", "metric"])))
    res["out_metrics"] = ",".join(sorted(set(t.loc[t.status == "OUT", "metric"])))
    return res


def one(args):
    fault, strength, rep_i, seed = args
    rng = np.random.default_rng(seed)
    raw, ov, true_off = inject(fault, strength, rng, SETTINGS)
    try:
        r = check(raw, ov, SETTINGS)
    except Exception as e:                           # a crash is a finding, not a pass
        r = {"stage": "error", "verdict": "ERROR", "reasons": repr(e)[:200]}
    r.update(fault=fault, strength="" if strength is None else str(strength), replicate=rep_i,
             true_offset_db=true_off)
    r["stopped"] = r["stage"] not in ("", None)
    return r


def main():
    S = SETTINGS
    if os.environ.get("FI_REPLICATES"):             # quick pilot runs
        S["REPLICATES"] = int(os.environ["FI_REPLICATES"])
    if os.environ.get("FI_SEED"):
        S["SEED"] = int(os.environ["FI_SEED"])
    if os.environ.get("FI_OUTPUT_DIR"):
        S["OUTPUT_DIR"] = os.environ["FI_OUTPUT_DIR"]
    out = Path(S["OUTPUT_DIR"])
    out.mkdir(exist_ok=True)
    ss = np.random.SeedSequence(S["SEED"])
    jobs = []
    for fault, strengths in FAULTS.items():
        for st in strengths:
            for i in range(S["REPLICATES"]):
                jobs.append((fault, st, i, int(ss.spawn(1)[0].generate_state(1)[0])))
    workers = S["WORKERS"] or os.cpu_count()
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(one, jobs, chunksize=4))
    df = pd.DataFrame(rows)
    df.to_csv(out / "fault_injection_runs.csv", index=False)
    summ = (df.groupby(["fault", "strength"], sort=False)
              .agg(n=("stopped", "size"), stopped=("stopped", "mean"),
                   at_intake=("stage", lambda s: (s == "intake").mean()),
                   at_conformance=("stage", lambda s: (s == "conformance").mean()),
                   refuse=("verdict", lambda v: (v == "REFUSE").mean()),
                   split=("verdict", lambda v: (v == "SPLIT").mean()),
                   above_floor=("verdict", lambda v: (v == "ABOVE_FLOOR").mean()),
                   offset_ack_requested=("offset_ack_requested", "mean"),
                   errors=("stage", lambda s: (s == "error").mean()))
              .reset_index())
    err = df["anchored_offset_db"] - df["true_offset_db"]
    summ = summ.merge(df.assign(off_err=err).groupby(["fault", "strength"], sort=False)
                        .agg(offset_estimate_error_median_db=("off_err", "median"),
                             offset_estimate_error_p90_abs_db=("off_err", lambda e: e.abs().quantile(0.9)))
                        .reset_index(), on=["fault", "strength"])
    summ.to_csv(out / "fault_injection_summary.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
