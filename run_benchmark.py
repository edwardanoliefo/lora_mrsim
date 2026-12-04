"""Benchmark lora_mrsim against other LoRa simulators on measured conducted-bench data.

Every simulator receives the same measured inputs (receiver-input power, SF, bandwidth, CR, payload) and
predicts the same measured outputs (valid decode, reported RSSI, reported SNR). Scores are computed on
held-out data only. Edit SETTINGS, then press Run.

Simulators, as published (tables read from their source code, see lora_mrsim/competitors.py):
  LoRaSim, ns-3 (Padova), FLoRa, ns-3 (IDLab).
Charitable variants: the same simulators given a constant RSSI offset, RSSI spread and SNR noise floor
fitted on the training data, i.e. the best a constant correction can do.
"""
# ============================== SETTINGS ==============================
RUN_FOLDERS = [
    r"C:\Users\new\LORA\DRAGOS_BUCHAREST_EXP\CONFIG_BENCH_V2\CONFIG_BENCH_V2\results\E1_EXPLORATORY_20261117_151651",
]
TRAIN_BLOCKS = [1, 2, 3]            # lora_mrsim calibration and charitable fits use these blocks of the training cells
TEST_BLOCKS = [4, 5]                # held-out blocks of the training cells
HELDOUT_TAG_PREFIX = "HELDOUT"      # cells never used for training (scored on all blocks)
SIM_ATTEMPTS = 4000                 # lora_mrsim draws per test cell
SOURCE_ROOT = None                  # folder with cloned simulator sources, to re-check copied tables (optional)
OUTPUT_DIR = "benchmark_output"
SEED = 7
CONFORMANCE_LIMITS = {}             # override tolerances; {} = defaults
GENERATOR_NOISE_BW_HZ = None        # AWGN bandwidth on the generator (Hz) if runs add noise without AWGN readback
DEFAULT_BW_HZ = 125e3               # used only for attempts with no bw_hz column
DEFAULT_FREQ_HZ = 868e6             # used only for attempts with no freq_hz column
REFUSE_NONCONFORMING = True         # stop when the training data's conformance verdict is REFUSE or SPLIT
# =====================================================================
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lora_mrsim import competitors, profiles, conformance
from lora_mrsim.calibrate import calibrate_bench
from lora_mrsim.receiver import SX1276Receiver
from lora_mrsim.runio import load_run_paths
from lora_mrsim.scoring import crps_sample


def crps_normal(mu, sd, y):
    z = (y - mu) / sd
    return float(np.mean(sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))))


def score_delivery(p, y):
    p = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3)
    return float(np.mean((p - y) ** 2)), float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main(att=None, run_label=None):
    rng = np.random.default_rng(SEED)
    out = HERE / OUTPUT_DIR
    out.mkdir(exist_ok=True)
    if att is None:
        att, info = load_run_paths(RUN_FOLDERS, noise_bw_hz=GENERATOR_NOISE_BW_HZ)
        run_label = ", ".join(info["runs"])
        known = info["thresholds"]
        lib_lines = info.get("library_lines")
    else:
        known, lib_lines = {}, None
    att = att.copy()
    if "N_ext" not in att:
        cn = pd.to_numeric(att["cn_db"], errors="coerce") if "cn_db" in att else pd.Series(np.nan, index=att.index)
        att["N_ext"] = pd.to_numeric(att["P_in"], errors="coerce") - cn
    att["N_ext"] = pd.to_numeric(att["N_ext"], errors="coerce").replace([-np.inf, np.inf], np.nan)
    att["y"] = (att["D"] == 3).astype(float)
    att["R"] = att["U"] - 157.0
    att["G"] = att["V"] / 4.0
    is_ho = att["tag"].astype(str).str.startswith(HELDOUT_TAG_PREFIX)
    is_sentinel = att["tag"].astype(str).eq("SENTINEL")
    train = att[~is_ho & ~is_sentinel & att["block"].isin(TRAIN_BLOCKS)]
    crep = conformance.assess_bench(train, limits=CONFORMANCE_LIMITS or None, name=f"training data, {run_label}",
                                    library_lines=lib_lines)
    crep.to_html(out / "conformance_training_data.html"); crep.to_json(out / "conformance_training_data.json")
    crep.to_pdf(out / "conformance_training_data.pdf")
    print(f"Conformance of training data with theory: {crep.verdict}")
    for r in crep.reasons:
        print("  -", r)
    if REFUSE_NONCONFORMING and not crep.trainable:
        raise SystemExit(f"Benchmark stopped. See {OUTPUT_DIR}/conformance_training_data.html")
    if crep.verdict == "ABOVE_FLOOR":
        train = train[conformance.keep_mask_bench(train, crep)]
        print(f"ABOVE_FLOOR: lora_mrsim and the charitable offsets are fitted on {len(train)} training attempts "
              "at the kept levels only.")
    noisy = att["N_ext"].notna()
    tests = {"held-out blocks": att[~is_ho & ~is_sentinel & att["block"].isin(TEST_BLOCKS) & ~noisy],
             "held-out cells": att[is_ho & ~noisy],
             "held-out blocks (added noise)": att[~is_ho & ~is_sentinel & att["block"].isin(TEST_BLOCKS) & noisy],
             "held-out cells (added noise)": att[is_ho & noisy]}
    tests = {k: v for k, v in tests.items() if len(v)}
    if noisy.any():
        print(f"{int(noisy.sum())} attempts carry added noise. They are scored in separate test sets: the other "
              "simulators have no input for added noise, lora_mrsim receives it.")

    # ---- lora_mrsim: calibrated on the training data, and with defaults -----------------------------
    prof, rep = calibrate_bench(train[["P_in", "D", "U", "V", "N_ext", "sf", "bw_hz"]], use_D=True,
                                known_thresholds=known, name="benchmark training fit")
    rx_cal, rx_def = SX1276Receiver(table=profiles.build_table(prof)), SX1276Receiver()

    # ---- charitable constants, fitted on the same training data -----------------------------------
    dec = train[(train["y"] == 1) & train["N_ext"].isna()]    # constants from quiet attempts only
    char = {}
    dec = dec.assign(_bw=pd.to_numeric(dec["bw_hz"], errors="coerce").fillna(DEFAULT_BW_HZ) if "bw_hz" in dec else DEFAULT_BW_HZ)
    for (sf_, bwk), g in dec.groupby(["sf", "_bw"]):
        r_off = float((g["R"] - g["P_in"]).mean())
        r_sd = float((g["R"] - g["P_in"] - r_off).std(ddof=1))
        n_hat = float(np.median((g["P_in"] - g["G"])[g["G"] <= 1.0])) if (g["G"] <= 1.0).sum() >= 30 else np.nan
        g_sd = float(((g["P_in"] - n_hat) - g["G"])[g["G"] <= 1.0].std(ddof=1)) if np.isfinite(n_hat) else np.nan
        char[(int(sf_), float(bwk))] = {"rssi_offset": r_off, "rssi_sd": max(r_sd, 0.3), "noise_floor": n_hat, "snr_sd": max(g_sd, 0.3)}

    def charitable_params(sf_, bw_):
        if (sf_, bw_) in char:
            return char[(sf_, bw_)]
        same = {k[0]: v for k, v in char.items() if abs(k[1] - bw_) < 1}
        if not same:                                        # no training at this bandwidth
            return None
        ks = sorted(same)                                   # interpolate between trained SFs, else nearest
        lo = max([k for k in ks if k < sf_], default=ks[0]); hi = min([k for k in ks if k > sf_], default=ks[-1])
        f = 0 if hi == lo else (sf_ - lo) / (hi - lo)
        return {k: same[lo][k] + f * (same[hi][k] - same[lo][k]) for k in same[lo]}

    rows = []
    for setname, te in tests.items():
        te = te.assign(_nx=te["N_ext"].fillna(-999.0),
                       _bw=pd.to_numeric(te["bw_hz"], errors="coerce") if "bw_hz" in te else DEFAULT_BW_HZ,
                       _f=pd.to_numeric(te["freq_hz"], errors="coerce") if "freq_hz" in te else DEFAULT_FREQ_HZ)
        te["_bw"] = te["_bw"].fillna(DEFAULT_BW_HZ); te["_f"] = te["_f"].fillna(DEFAULT_FREQ_HZ)
        for (sf_, bw_, f_, lv, cr_, pay, nx), g in te.groupby(["sf", "_bw", "_f", "P_in", "cr", "payload_bytes", "_nx"]):
            n_ext = None if nx == -999.0 else float(nx)
            y = g["y"].to_numpy()
            yr = g.loc[g["y"] == 1, "R"].to_numpy()
            ys = g.loc[g["y"] == 1, "G"].to_numpy()
            base = {"test_set": setname, "sf": sf_, "bw_hz": bw_, "freq_hz": f_, "P_in": lv, "N_ext": n_ext,
                    "cr": f"4/{cr_}", "payload": pay, "n": len(g),
                    "measured_delivery": y.mean(), "measured_rssi": yr.mean() if yr.size else np.nan,
                    "measured_snr": ys.mean() if ys.size else np.nan}
            preds = {}
            for name, rx in (("lora_mrsim (calibrated)", rx_cal), ("lora_mrsim (defaults)", rx_def)):
                o = rx.process(np.full(SIM_ATTEMPTS, lv), None if n_ext is None else np.full(SIM_ATTEMPTS, n_ext),
                               sf=int(sf_), bw_hz=float(bw_), freq_hz=float(f_), driver="RAW", rng=rng)
                ok = o["D"] == 3
                preds[name] = {"p": ok.mean(), "rssi_s": o["rssi"][ok], "snr_s": o["snr"][ok]}
            for name, fn in competitors.EMULATORS.items():
                r = fn(np.array([lv]), int(sf_), float(bw_), cr=int(cr_), payload_bytes=int(pay))
                if r is None:
                    preds[name] = None
                    continue
                preds[name] = {"p": float(r["p_dec"][0]),
                               "rssi_pt": None if r["rssi"] is None else float(r["rssi"][0]),
                               "snr_pt": None if r["snr"] is None else float(r["snr"][0])}
                c = charitable_params(int(sf_), float(bw_)) if r["rssi"] is not None else None
                if c is not None:
                    preds[name + " + fitted offsets"] = {
                        "p": float(r["p_dec"][0]),
                        "rssi_norm": (lv + c["rssi_offset"], c["rssi_sd"]),
                        "snr_norm": None if r["snr"] is None or not np.isfinite(c["noise_floor"])
                        else (lv - c["noise_floor"], c["snr_sd"])}
            for name, pr in preds.items():
                row = {**base, "simulator": name}
                if pr is None:
                    row["note"] = "configuration not supported by this simulator"
                    rows.append(row)
                    continue
                row["pred_delivery"] = pr["p"]
                row["brier"], row["logscore"] = score_delivery(np.full(len(y), pr["p"]), y)
                if "rssi_s" in pr and yr.size:
                    row["pred_rssi"] = float(np.mean(pr["rssi_s"]))
                    row["rssi_crps"] = float(np.mean([crps_sample(pr["rssi_s"][:1500], v) for v in yr[:400]]))
                    row["pred_snr"] = float(np.mean(pr["snr_s"]))
                    row["snr_crps"] = float(np.mean([crps_sample(pr["snr_s"][:1500], v) for v in ys[:400]]))
                if pr.get("rssi_pt") is not None and yr.size:
                    row["pred_rssi"] = pr["rssi_pt"]
                    row["rssi_crps"] = float(np.mean(np.abs(yr - pr["rssi_pt"])))
                if pr.get("snr_pt") is not None and ys.size:
                    row["pred_snr"] = pr["snr_pt"]
                    row["snr_crps"] = float(np.mean(np.abs(ys - pr["snr_pt"])))
                if pr.get("rssi_norm") and yr.size:
                    row["pred_rssi"] = pr["rssi_norm"][0]
                    row["rssi_crps"] = crps_normal(*pr["rssi_norm"], yr)
                if pr.get("snr_norm") and ys.size:
                    row["pred_snr"] = pr["snr_norm"][0]
                    row["snr_crps"] = crps_normal(*pr["snr_norm"], ys)
                rows.append(row)
    per = pd.DataFrame(rows)
    for c in ("rssi_crps", "snr_crps", "pred_rssi", "pred_snr", "note"):
        if c not in per:
            per[c] = np.nan
    per["rssi_bias"] = per["pred_rssi"] - per["measured_rssi"]
    per["snr_bias"] = per["pred_snr"] - per["measured_snr"]

    def wmean(d, c):
        m = d[c].notna()
        return float(np.average(d.loc[m, c], weights=d.loc[m, "n"])) if m.any() else np.nan

    order = ["lora_mrsim (calibrated)", "lora_mrsim (defaults)"] + \
        [s for k in competitors.EMULATORS for s in (k, k + " + fitted offsets")]
    summ = []
    for (setname, sim), d in per.groupby(["test_set", "simulator"]):
        summ.append({"test_set": setname, "simulator": sim,
                     "cells_scored": int(d["brier"].notna().sum()), "cells_total": len(d),
                     "delivery_brier": wmean(d, "brier"), "delivery_logscore": wmean(d, "logscore"),
                     "rssi_crps_dB": wmean(d, "rssi_crps"), "rssi_mean_abs_bias_dB": wmean(d.assign(a=d.rssi_bias.abs()), "a"),
                     "snr_crps_dB": wmean(d, "snr_crps"), "snr_mean_abs_bias_dB": wmean(d.assign(a=d.snr_bias.abs()), "a")})
    summ = pd.DataFrame(summ)
    summ["order"] = summ["simulator"].map({s: i for i, s in enumerate(order)})
    summ = summ.sort_values(["test_set", "order"]).drop(columns="order")
    for c in ("rssi_crps_dB", "rssi_mean_abs_bias_dB", "snr_crps_dB", "snr_mean_abs_bias_dB"):
        summ.loc[summ["simulator"].isin(["ns-3 (IDLab)"]) & summ[c].isna(), c] = np.nan

    per.to_csv(out / "benchmark_per_cell.csv", index=False)
    summ.to_csv(out / "benchmark_summary.csv", index=False)
    rep.to_csv(out / "benchmark_training_calibration.csv", index=False)
    import lora_mrsim
    from lora_mrsim import reports
    items = {"conformance": reports.item("Conformance of the training data with theory", "conformance", conformance=crep),
             "summary": reports.item("Benchmark summary (held-out data)", "table", df=summ,
                                     text=f"Runs: {run_label}. Lower CRPS and Brier are better."),
             "calibration": reports.item("lora_mrsim calibration on the training blocks", "table", df=rep)}
    reports.report_pdf(items, title="Benchmark against existing simulators", version=lora_mrsim.__version__,
                       path=out / "benchmark_report.pdf")
    meta = {"runs": run_label, "train_blocks": TRAIN_BLOCKS, "test_blocks": TEST_BLOCKS,
            "charitable_constants": {f"SF{k[0]}_BW{int(k[1])}": v for k, v in char.items()},
            "sources": competitors.__doc__}
    if SOURCE_ROOT:
        meta["source_check"] = [(a, bool(b), c) for a, b, c in competitors.verify_against_source(SOURCE_ROOT)]
    (out / "benchmark_metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    pd.set_option("display.width", 250)
    print(summ.round(3).to_string(index=False))
    print(f"Written to {out}")
    return summ, per, meta


if __name__ == "__main__":
    main()
