"""Held-out test on Bucharest run SNR_CONST (RFM95_A, 7 Dec 2026). Edit SETTINGS, then press Run.

Calibrates the receiver on the training blocks with calibrate_bench (packet-time floor, idle floor,
reception threshold from added-noise attempts), simulates every cell of the test blocks with
SX1276Receiver, and compares mean reported SNR, mean raw RSSI and valid-decode fraction per cell with
the measurement. The 1.0.0 default parameters are scored the same way for comparison.
"""
# ============================== SETTINGS ==============================
RUN_FOLDER = "data/bench/SNR_CONST_RFM95_A_20261207_140250"   # relative to the repository, or a full path
TRAIN_BLOCKS = [1, 2, 3]
TEST_BLOCKS = [4, 5]
N_SIM = 4000                 # simulated attempts per test cell
SEED = 1
# =====================================================================
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lora_mrsim.runio import load_run_paths          # noqa: E402
from lora_mrsim.calibrate import calibrate_bench     # noqa: E402
from lora_mrsim import profiles                      # noqa: E402
from lora_mrsim.receiver import SX1276Receiver       # noqa: E402

folder = Path(RUN_FOLDER)
folder = folder if folder.is_absolute() else ROOT / folder
att, info = load_run_paths([folder])
att["blk"] = pd.to_numeric(att["block"], errors="coerce")
idle = info["idle_noise"]
cols = ["P_in", "D", "U", "V", "N_ext", "sf", "bw_hz"]
tr = att[att["blk"].isin(TRAIN_BLOCKS)]
te = att[att["blk"].isin(TEST_BLOCKS) & (att["tag"] == "SNRC")]
idle_tr = idle[pd.to_numeric(idle["block"]).isin(TRAIN_BLOCKS)] if idle is not None else None
prof, rep = calibrate_bench(tr[cols], use_D=True, name="SNR_CONST training blocks",
                            known_thresholds=info["thresholds"], idle_noise=idle_tr)


def evaluate(rx, label):
    rng = np.random.default_rng(SEED)
    out = []
    for (sf, pin, nx), g in te.groupby(["sf", "P_in", "N_ext"]):
        o = rx.process(np.full(N_SIM, pin), np.full(N_SIM, nx), sf=int(sf), bw_hz=125e3, freq_hz=868e6,
                       driver="RAW", rng=rng)
        ks, km = o["D"] == 3, (g["D"] == 3).to_numpy()
        v = g["V"].to_numpy(float)
        snr_m = np.where(v > 127, v - 256, v)[km] / 4
        out.append({"label": label, "sf": sf, "P_in": pin, "N_ext": nx,
                    "pdr_meas": km.mean(), "pdr_sim": ks.mean(),
                    "snr_meas": snr_m.mean() if km.any() else np.nan,
                    "snr_sim": np.nanmean(o["V"][ks]) / 4 if ks.any() else np.nan,
                    "rssi_meas": (g["U"].to_numpy(float)[km] - 157).mean() if km.any() else np.nan,
                    "rssi_sim": np.nanmean(o["U"][ks]) - 157 if ks.any() else np.nan})
    return pd.DataFrame(out)


def summary(r):
    m = r.dropna(subset=["snr_meas", "snr_sim"])
    return pd.Series({"cells": len(r),
                      "SNR RMSE (dB)": np.sqrt(np.mean((m.snr_sim - m.snr_meas) ** 2)),
                      "SNR max (dB)": np.abs(m.snr_sim - m.snr_meas).max(),
                      "raw RSSI RMSE (dB)": np.sqrt(np.mean((m.rssi_sim - m.rssi_meas) ** 2)),
                      "raw RSSI max (dB)": np.abs(m.rssi_sim - m.rssi_meas).max(),
                      "delivery MAE": np.abs(r.pdr_sim - r.pdr_meas).mean(),
                      "delivery max": np.abs(r.pdr_sim - r.pdr_meas).max()})


res = pd.concat([evaluate(SX1276Receiver(table=profiles.build_table(prof)), "calibrated on training blocks"),
                 evaluate(SX1276Receiver(), "1.0.0 defaults")])
tab = res.groupby("label").apply(summary)
print(tab.round(3).to_string())
out = ROOT / "calibration_output"
out.mkdir(exist_ok=True)
res.to_csv(out / "heldout_snr_const_cells.csv", index=False)
tab.to_csv(out / "heldout_snr_const_summary.csv")
print(f"Per-cell results and summary written to {out.name}/")
