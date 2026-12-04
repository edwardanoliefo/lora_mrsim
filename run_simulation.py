"""
Mechanism-resolved SX1276 LoRa simulator: run file.

Press Run in VS Code. Edit only the SETTINGS block.
Outputs (CSV, figures, tables) go to OUTPUT_DIR next to this file.
"""

# =============================================================================
# SETTINGS
# =============================================================================
SETTINGS = {
    "OUTPUT_DIR": "outputs",
    "SEED": 2026,

    # ---- what to run --------------------------------------------------------
    "RUN_SELF_CHECK": True,          # reproduce v15/v17 anchors (consistency, not validation)
    "SCENARIOS_TO_RUN": ["level_sweep", "noise_sweep", "distance_walk", "receiver_comparison", "network"],
    "RUN_INFERENCE_DEMO": True,      # recover a known exponent from simulated data; compare with naive OLS
    "RUN_MEASURED_VALIDATION": False,  # score both pipelines on your own data (e.g. Funchal)
    "EXPORT_PARAMETER_TABLE": True,

    # ---- common radio settings ----------------------------------------------
    "FREQ_HZ": 868.1e6,
    "BW_HZ": 125e3,
    "BASELINE_TABLE": "SX1276_DATASHEET",   # or NS3_END_DEVICE, NS3_GATEWAY

    # (silicon, driver) pairs. Drivers: RAW, DATASHEET, ARDUINO_LORA, RADIOLIB, RADIOHEAD
    "RECEIVERS": [("SX1276", "RAW"), ("SX1276", "RADIOHEAD"), ("SX1276", "RADIOLIB")],

    # ---- scenario: conducted level sweep -------------------------------------
    "LEVEL_SWEEP": {"SF_LIST": [7, 12], "LEVEL_MAX_DBM": -60.0, "LEVEL_MIN_DBM": -142.0,
                    "LEVEL_STEP_DB": 1.0, "TRIGGERS_PER_LEVEL": 60},

    # ---- scenario: conducted noise sweep (v15 bench style) --------------------
    "NOISE_SWEEP": {"SF_LIST": [7, 12], "SIGNAL_DBM": -90.3, "GEN_NOISE_BW_HZ": 1e6,
                    "CN_GENERATOR_DB": [20, 15, 12, 9, 6, 3, 0, -3, -6, -9, -12, -15, -18],
                    "TRIGGERS_PER_LEVEL": 60},

    # ---- scenario: distance walk (propagation + receiver) ---------------------
    "DISTANCE_WALK": {"SF_LIST": [7, 10], "N_LOCATIONS": 60, "D_MIN_M": 50, "D_MAX_M": 5000,
                      "LOG_SPACING": True, "ATTEMPTS_PER_LOCATION": 20,
                      "PATH_LOSS_MODEL": "log_distance",      # log_distance, okumura_hata, free_space
                      "D0_M": 1.0, "PL0_DB": 40.0, "PL_EXPONENT": 3.0,
                      "HB_M": 30.0, "HM_M": 1.5, "HATA_ENV": "urban_small",
                      "TX_POWER_DBM": 14.0, "EXTRA_LOSS_DB": 0.0,
                      "SHADOW_SIGMA_DB": 6.0, "SHADOW_CORR_M": 100.0,
                      "FADING": "rayleigh",                   # none, rayleigh, nakagami, rician, lognormal
                      "NAKAGAMI_M": 1.0, "RICIAN_K_DB": 6.0,
                      "EXTERNAL_NOISE_DBM": None,             # e.g. -118 for an interference rise
                      "UNIT": "BENCH_RFM95", "TX_CRYSTAL_PPM": 0.0},

    # ---- scenario: same packets, several receivers ----------------------------
    "RECEIVER_COMPARISON": {"SF_LIST": [7, 12], "PACKETS": 600, "MEAN_INPUT_DBM": -110.0, "INPUT_SD_DB": 1.0,
                            "EXTRA_RECEIVERS": [("SX1262", "RADIOLIB"), ("SX1276", "ARDUINO_LORA")]},

    # ---- scenario: network ----------------------------------------------------
    "NETWORK": {"N_NODES": 300, "RADIUS_M": 6000, "PACKETS_PER_NODE": 30, "SF_POLICY": "distance",
                "SF_LIST": [7], "SF_MARGIN_DB": 10, "PATH_LOSS_MODEL": "log_distance", "D0_M": 1.0,
                "PL0_DB": 40.0, "PL_EXPONENT": 3.0, "TX_POWER_DBM": 14.0, "SHADOW_SIGMA_DB": 6.0,
                "SHADOW_CORR_M": 0.0, "FADING": "rayleigh"},

    # ---- inference demo -------------------------------------------------------
    "INFERENCE_DEMO": {"FADING_MODEL": "nakagami", "SF": 7, "DRIVER": "RAW", "TRAIN_FRACTION": 0.5},

    # ---- validation on measured data -------------------------------------------
    # CSV with one row per attempt. Map your column names on the right.
    "MEASURED": {
        "CSV_PATH": r"C:\path\to\funchal_attempts.csv",
        "COLUMNS": {"location_id": "location_id", "distance_m": "distance_m",
                    "decoded": "decoded",        # 1/0 or True/False; or give D (0-3) and set USE_D=True
                    "rssi": "rssi",              # RSSI as archived
                    "snr": "snr",                # SNR as archived (None if absent)
                    "order": None,               # record order / time column, for break detection
                    "group": None,               # e.g. gateway column
                    "U": None},                  # raw register column ONLY if logged by your own firmware
        # Reporting chain: training is refused until it is established.
        "CHAIN_MODE": "identify",                # identify | raw_registers | declare
        "DECLARE": {"chain": "RADIOHEAD", "a": 0.0, "b": 1.0, "evidence": ""},
        "ACCEPT_ANCHORED_OFFSET": False,         # set True after reading the certificate
        "ACCEPT_SEGMENT_CORRECTION": False,
        "USE_D": False,
        "SF": 12, "BW_HZ": 125e3, "FREQ_HZ": 868.1e6, "DRIVER": "RADIOHEAD",   # DRIVER is used only if the chain gives none
        "FADING_MODEL": "nakagami", "SPLIT": "distance", "TRAIN_FRACTION": 0.5, "D0_M": 1.0,
        "FILTER": None,                          # e.g. "gateway == 'GA' and direction == 'up'"
        # Conformance with theory, checked before training (see README):
        "PROPAGATION_THEORY": "free_space",      # free_space | two_ray | log_distance
        "TX_HEIGHT_M": None, "RX_HEIGHT_M": None,  # for two_ray
        "THEORY_EXPONENT": None,                 # for log_distance
        "CONFORMANCE_LIMITS": None,              # None = defaults; or {"P1_exponent": (0.75, 2.0), ...}
    },
}

# =============================================================================
# CODE (no edits needed below)
# =============================================================================
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def ensure_packages(*names):
    import importlib
    for name in names:
        try:
            importlib.import_module(name)
        except ImportError:
            print(f"Installing {name} ...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", name])


ensure_packages("numpy", "scipy", "pandas", "matplotlib", "reportlab")

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

import json                                                  # noqa: E402
from lora_mrsim import params, plotting, profiles, provenance, reports, conformance  # noqa: E402
from lora_mrsim.checks import run_checks                     # noqa: E402
from lora_mrsim.inference import naive_fit, receiver_aware_fit  # noqa: E402
from lora_mrsim.scenarios import SCENARIOS                   # noqa: E402
from lora_mrsim.scoring import validate                      # noqa: E402

OUT = (HERE / SETTINGS["OUTPUT_DIR"]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
S = SETTINGS


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def scenario_cfg(name):
    common = {"FREQ_HZ": S["FREQ_HZ"], "BW_HZ": S["BW_HZ"], "BASELINE_TABLE": S["BASELINE_TABLE"],
              "RECEIVERS": S["RECEIVERS"]}
    key = {"level_sweep": "LEVEL_SWEEP", "noise_sweep": "NOISE_SWEEP", "distance_walk": "DISTANCE_WALK",
           "receiver_comparison": "RECEIVER_COMPARISON", "network": "NETWORK"}[name]
    cfg = dict(common, **S[key])
    if name == "receiver_comparison":
        cfg["RECEIVERS"] = list(S["RECEIVERS"]) + list(cfg.get("EXTRA_RECEIVERS", []))
    return cfg


REPORT = {}


def write_report():
    import lora_mrsim
    if not REPORT:
        return
    reports.report_pdf(REPORT, title="lora_mrsim simulation report", version=lora_mrsim.__version__,
                       path=OUT / "simulation_report.pdf")
    (OUT / "simulation_report.html").write_text(reports.combined_html(REPORT, title="lora_mrsim simulation report",
                                                                      version=lora_mrsim.__version__), encoding="utf-8")
    log("Report written: simulation_report.pdf (and .html)")


def main():
    try:
        _main()
    finally:
        write_report()


def _main():
    from lora_mrsim import libraries
    libraries.load_saved()          # user-defined libraries from libraries/custom_libraries.json
    rng = np.random.default_rng(S["SEED"])
    log(f"Output folder: {OUT}")

    if S["EXPORT_PARAMETER_TABLE"]:
        pd.DataFrame(params.provenance_table(), columns=["parameter", "value", "unit", "tag", "source", "note"]) \
            .to_csv(OUT / "parameters_provenance.csv", index=False)
        log("Parameter table written (every value with its source tag).")

    if S["RUN_SELF_CHECK"]:
        chk = run_checks(np.random.default_rng(S["SEED"]))
        chk.to_csv(OUT / "self_check.csv", index=False)
        print(chk.to_string(index=False))
        log(f"Self-check: {chk['pass'].sum()}/{len(chk)} anchors reproduced.")
        REPORT["self_check"] = reports.item("Self-check against measured anchors", "table", df=chk)

    for name in S["SCENARIOS_TO_RUN"]:
        log(f"Scenario: {name}")
        df = SCENARIOS[name](scenario_cfg(name), rng)
        df.to_csv(OUT / f"scenario_{name}.csv", index=False)
        plotting.PLOTS[name](df, OUT / f"fig_{name}.png")
        REPORT[f"scenario_{name}"] = reports.item(f"Scenario: {name}", "figure", images=[OUT / f"fig_{name}.png"])
        if "base_D" in df.columns:
            summ = df.groupby(["sf", "driver"]).agg(
                attempts=("D", "size"),
                model_valid=("D", lambda s: (s == 3).mean()),
                conventional_valid=("base_D", lambda s: (s == 3).mean()),
                model_rssi_mean=("rssi", "mean"),
                conventional_rssi_mean=("base_rssi", "mean")).round(3)
            summ.to_csv(OUT / f"summary_{name}.csv")
            print(summ.to_string())
            REPORT[f"scenario_{name}"] = reports.item(f"Scenario: {name}", "figure", df=summ.reset_index(),
                                                      images=[OUT / f"fig_{name}.png"])

    if S["RUN_INFERENCE_DEMO"]:
        log("Inference demo: simulate a walk with known propagation, then fit both ways.")
        cfg = scenario_cfg("distance_walk")
        cfg = dict(cfg, SF_LIST=[S["INFERENCE_DEMO"]["SF"]],
                   RECEIVERS=[("SX1276", S["INFERENCE_DEMO"]["DRIVER"])], SHADOW_CORR_M=0.0)
        df = SCENARIOS["distance_walk"](cfg, rng)
        df["decoded"] = df["D"] == 3
        df = provenance.attach(df, provenance.verify_raw_registers(df, "U", "V"))   # simulated raw registers
        truth = {"P0": cfg["TX_POWER_DBM"] - cfg["PL0_DB"], "n": cfg["PL_EXPONENT"],
                 "sigma_u": cfg["SHADOW_SIGMA_DB"]}
        est_m = receiver_aware_fit(df, sf=cfg["SF_LIST"][0], bw_hz=cfg["BW_HZ"],
                                   driver=S["INFERENCE_DEMO"]["DRIVER"], d0_m=cfg["D0_M"],
                                   fading=S["INFERENCE_DEMO"]["FADING_MODEL"])
        est_n = naive_fit(df, cfg["D0_M"])
        tab = pd.DataFrame([{"estimator": "truth", **truth},
                            {"estimator": "receiver_aware_ml", **{k: est_m[k] for k in ("P0", "n", "sigma_u")}},
                            {"estimator": "naive_ols_decoded_rssi", **{k: est_n[k] for k in ("P0", "n", "sigma_u")}}])
        tab.to_csv(OUT / "inference_demo_estimates.csv", index=False)
        print(tab.round(3).to_string(index=False))
        summ, per, _ = validate(df, sf=cfg["SF_LIST"][0], bw_hz=cfg["BW_HZ"],
                                driver=S["INFERENCE_DEMO"]["DRIVER"], freq_hz=cfg["FREQ_HZ"], d0_m=cfg["D0_M"],
                                table=S["BASELINE_TABLE"], train_fraction=S["INFERENCE_DEMO"]["TRAIN_FRACTION"],
                                fading=S["INFERENCE_DEMO"]["FADING_MODEL"], rng=rng, snr_col="snr", fate_col="D")
        summ.to_csv(OUT / "inference_demo_scores.csv", index=False)
        per.to_csv(OUT / "inference_demo_scores_per_location.csv", index=False)
        plotting.validation(per, OUT / "fig_inference_demo_validation.png")
        print(summ.round(3).to_string(index=False))
        REPORT["inference_demo_estimates"] = reports.item(
            "Inference demo: estimates against truth", "table", df=tab,
            text="Demo data come from this simulator, so this shows identifiability, not real-world accuracy.")
        REPORT["inference_demo_scores"] = reports.item("Inference demo: held-out scores", "figure", df=summ,
                                                       images=[OUT / "fig_inference_demo_validation.png"])
        log("Note: demo data come from this simulator, so this shows identifiability, not real-world accuracy.")

    if S["RUN_MEASURED_VALIDATION"]:
        m = S["MEASURED"]
        log(f"Measured validation on {m['CSV_PATH']}")
        raw = pd.read_csv(m["CSV_PATH"])
        if m.get("FILTER"):
            raw = raw.query(m["FILTER"])
        cm = m["COLUMNS"]
        df = pd.DataFrame({"location_id": raw[cm["location_id"]], "distance_m": raw[cm["distance_m"]],
                           "rssi": raw[cm["rssi"]]}, index=raw.index)
        df["decoded"] = (raw[cm["decoded"]].astype(int) == 3) if m["USE_D"] else raw[cm["decoded"]].astype(bool)
        if cm.get("snr"):
            df["snr"] = raw[cm["snr"]].to_numpy(float)
        if m["USE_D"]:
            df["D"] = raw[cm["decoded"]].astype(int).to_numpy()
        dec = raw[df["decoded"].to_numpy()]
        if m["CHAIN_MODE"] == "raw_registers":
            cert = provenance.verify_raw_registers(dec, cm["U"])
            rec = pd.DataFrame({"U_lo": dec[cm["U"]], "U_hi": dec[cm["U"]], "n_U": 1.0, "V_lo": np.nan, "V_hi": np.nan,
                                "consistent": True, "segment": 0.0, "offset_a": 0.0}, index=dec.index)
        elif m["CHAIN_MODE"] == "declare":
            dd = m["DECLARE"]
            cert, rec = provenance.declare(dec, dd["chain"], dd["evidence"], cm["rssi"], cm["snr"], dd["a"], dd["b"],
                                           m["SF"], m["BW_HZ"])
        else:
            cert, rec = provenance.identify(dec, cm["rssi"], cm["snr"], cm["order"], cm["group"],
                                            sf=m["SF"], bw_hz=m["BW_HZ"], freq_hz=m["FREQ_HZ"])
        provenance.acknowledge(cert, offset=m["ACCEPT_ANCHORED_OFFSET"], segments=m["ACCEPT_SEGMENT_CORRECTION"])
        (OUT / "chain_certificate.json").write_text(json.dumps(profiles.to_jsonable(cert.to_dict()), indent=2))
        log(f"Reporting chain: {cert.status}, {cert.chain}, offset {cert.offset_status}. Certificate written.")
        for msg in cert.messages:
            print("  -", msg)
        if not cert.trainable:
            log("Training refused: " + "; ".join(cert.blockers()) + ". Read chain_certificate.json, then set the "
                "ACCEPT_* flags or declare the chain with evidence.")
            REPORT["chain"] = reports.item("Reporting chain", "text", text="Training refused: " + "; ".join(cert.blockers()))
            return
        # conformance with theory before training
        fd = pd.DataFrame({"loc": df["location_id"].to_numpy(), "distance_m": df["distance_m"].to_numpy(float),
                           "decoded": df["decoded"].to_numpy(), "rssi": df["rssi"].to_numpy(float),
                           "snr": df["snr"].to_numpy(float) if "snr" in df else np.nan})
        crep = conformance.assess(fd, mode="field", sf=m["SF"], bw_hz=m["BW_HZ"], freq_hz=m["FREQ_HZ"],
                                  chain_status=cert.status, chain_consistency=cert.consistency, x_col="distance_m",
                                  group_col="loc", propagation_theory=m.get("PROPAGATION_THEORY", "free_space"),
                                  n_theory=m.get("THEORY_EXPONENT"), h_tx_m=m.get("TX_HEIGHT_M"),
                                  h_rx_m=m.get("RX_HEIGHT_M"), limits=m.get("CONFORMANCE_LIMITS"),
                                  name=str(m["CSV_PATH"]))
        crep.to_json(OUT / "conformance_measured.json")
        REPORT["conformance_measured"] = reports.item("Conformance with theory: measured dataset", "conformance",
                                                      conformance=crep)
        log(f"Conformance with theory: {crep.verdict}")
        for r_ in crep.reasons:
            print("  -", r_)
        if not crep.trainable:
            log("Training refused by the conformance check. See the report.")
            return
        if crep.verdict == "ABOVE_FLOOR":
            df = df[df["location_id"].isin(crep.keep_groups or [])]
        for c in ("U_lo", "U_hi", "n_U", "V_lo", "V_hi", "segment", "offset_a"):
            df[c] = np.nan
        df.loc[rec.index, ["U_lo", "U_hi", "n_U", "V_lo", "V_hi", "segment", "offset_a"]] = \
            rec[["U_lo", "U_hi", "n_U", "V_lo", "V_hi", "segment", "offset_a"]].to_numpy(float)
        df["chain_consistent"] = True
        df.loc[rec.index, "chain_consistent"] = rec["consistent"].astype(bool).to_numpy()
        df["U"] = df["U_lo"]
        df = provenance.attach(df, cert)
        summ, per, est = validate(df, split=m["SPLIT"], train_fraction=m["TRAIN_FRACTION"], sf=m["SF"],
                                  bw_hz=m["BW_HZ"], driver=cert.driver if cert.driver in ("RAW", "DATASHEET", "RADIOLIB", "RADIOHEAD") else m["DRIVER"], freq_hz=m["FREQ_HZ"], d0_m=m["D0_M"],
                                  table=S["BASELINE_TABLE"], fading=m["FADING_MODEL"], rng=rng,
                                  snr_col="snr" if "snr" in df else None, fate_col="D" if "D" in df else None)
        log("Scored at " + summ.attrs.get("scored_at", "the archive stage"))
        summ.to_csv(OUT / "measured_validation_scores.csv", index=False)
        per.to_csv(OUT / "measured_validation_per_location.csv", index=False)
        pd.DataFrame(est).T.to_csv(OUT / "measured_validation_estimates.csv")
        plotting.validation(per, OUT / "fig_measured_validation.png")
        print(summ.round(3).to_string(index=False))
        REPORT["measured_validation"] = reports.item("Measured validation: held-out scores", "figure", df=summ,
                                                     text="Fitted propagation: " + json.dumps(profiles.to_jsonable(est), default=str),
                                                     images=[OUT / "fig_measured_validation.png"])

    log("Done.")


if __name__ == "__main__":
    main()
