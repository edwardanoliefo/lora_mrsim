"""
Compare receiver calibrations on one register scale.

Sources
  1. Conducted bench sweeps in long form (columns: board, freq_mhz, rssi_raw, snr, p_in_dbm), e.g. the Jovalekic
     Novi Sad sets built from RSSI_Calibration.zip.
  2. A bench attempts file of raw registers (columns: R_raw, snr, P_in, sf), e.g. Bucharest E1.
  3. Published ESP coefficients (a, b) with ESP_cal = (ESP_unc + a) / b, e.g. Azevedo and Mendonca (Funchal).

For each set the script reports the slope of register-scale packet RSSI against input power, the offset at -90 and
-100 dBm, and the noise floor from packets at -3 <= SNR <= 3. Run from VS Code; edit SETTINGS only.
"""
import os
import sys

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- SETTINGS
SETTINGS = {
    "bench_long_csv": "nikola_rssi_calibration_long.csv",       # '' to skip
    "bench_long_chains": {                                       # (board, freq_mhz) -> reporting chain
        ("ODT", 868): "DATASHEET", ("ODT", 434): "DATASHEET_164",
        ("Uputronics", 868): "OFFSET_ONLY", ("Libelium", 868): "LIBELIUM_SX1272",
    },
    "attempts_csv": "bench_E1_attempts_RFM95_A.csv",             # '' to skip
    "attempts_label": "RFM95_A E1",
    "attempts_filter": {"D": 3},                                 # column == value, applied before the fit
    "esp_coefficients": {                                        # label -> (a, b, floor median of U or None)
        "Funchal GA (gateway)": (28.2, 0.83, 46),
        "Funchal GB (gateway)": (31.5, 0.82, 41),
        "Funchal GC (gateway, after Apr 2025)": (33.0, 0.83, 32),
        "Funchal end devices": (28.5, 0.83, None),
    },
    "esp_port_dbm": -157.0,           # register port of the ESP chain (RadioHead, SX1276 HF port)
    "fit_snr_min_db": 5.0,            # strong-signal packets only
    "fit_power_range_dbm": (-110.0, -50.0),
    "bw_hz": 125e3,
    "output_csv": "calibration_comparison.csv",
}
# ----------------------------------------------------------------------------- end of SETTINGS

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lora_mrsim import provenance as pv  # noqa: E402


def summarise(name, source, chain, R, snr, P, bw_hz):
    lo_p, hi_p = SETTINGS["fit_power_range_dbm"]
    row = {"set": name, "source": source, "chain": chain}
    hi = (snr >= SETTINGS["fit_snr_min_db"]) & (P >= lo_p) & (P <= hi_p) & np.isfinite(R)
    row["fit packets"] = int(hi.sum())
    levels = np.unique(np.round(P[hi], 1))
    if len(levels) >= 3:
        m, k = np.polyfit(P[hi], R[hi], 1)
        row.update({"slope": round(m, 3), "offset at -90 dBm": round(m * -90 + k + 90, 2),
                    "offset at -100 dBm": round(m * -100 + k + 100, 2)})
    elif len(levels):
        row.update({"slope": np.nan, "offset at -90 dBm": np.nan, "offset at -100 dBm": np.nan,
                    "note": f"{len(levels)} input level(s) only: median R - P_in at {levels.max():.1f} dBm = "
                            f"{np.median((R - P)[hi & (np.round(P, 1) == levels.max())]):.2f} dB"})
    lo = (snr >= -3) & (snr <= 3) & np.isfinite(R)
    N = R[lo] - 10 * np.log10(1 + 10 ** (snr[lo] / 10))
    row["noise floor (dBm)"] = round(float(np.median(N)), 1) if lo.sum() >= 10 else np.nan
    row["thermal + 6 dB (dBm)"] = round(-174 + 10 * np.log10(bw_hz) + 6, 1)
    return row


def main():
    rows = []
    if SETTINGS["bench_long_csv"]:
        L = pd.read_csv(SETTINGS["bench_long_csv"])
        for (board, f), g in L.groupby(["board", "freq_mhz"]):
            chain = SETTINGS["bench_long_chains"][(board, int(f))]
            R = pv.packet_rssi_from_archive(g.rssi_raw.values, g.snr.values, chain)
            rows.append(summarise(f"{board} {int(f)} MHz", "bench sweep", chain, np.asarray(R, float),
                                  g.snr.values.astype(float), g.p_in_dbm.values.astype(float), SETTINGS["bw_hz"]))
    if SETTINGS["attempts_csv"]:
        E = pd.read_csv(SETTINGS["attempts_csv"])
        for c, v in SETTINGS["attempts_filter"].items():
            E = E[E[c] == v]
        E = E[E.R_raw.notna() & E.snr.notna() & E.P_in.notna()]
        for sf, g in E.groupby("sf"):
            rows.append(summarise(f"{SETTINGS['attempts_label']} SF{int(sf)}", "bench attempts", "raw registers",
                                  g.R_raw.values.astype(float), g.snr.values.astype(float),
                                  g.P_in.values.astype(float), SETTINGS["bw_hz"]))
    port = SETTINGS["esp_port_dbm"]
    for name, (a, b, u_floor) in SETTINGS["esp_coefficients"].items():
        # ESP_unc = b P - a; at high SNR ESP equals the RadioHead value port + floor(16U/15); register R = port + U
        reg = lambda p: (b * p - a - port) * 15.0 / 16.0 + port  # noqa: E731
        rows.append({"set": name, "source": "published ESP coefficients", "chain": "ESP calibration",
                     "fit packets": np.nan, "slope": round(b * 15 / 16, 3),
                     "offset at -90 dBm": round(reg(-90) + 90, 2), "offset at -100 dBm": round(reg(-100) + 100, 2),
                     "noise floor (dBm)": port + u_floor if u_floor is not None else np.nan,
                     "thermal + 6 dB (dBm)": round(-174 + 10 * np.log10(SETTINGS["bw_hz"]) + 6, 1),
                     "note": "implied by the coefficients; reference instrument not stated"})
    T = pd.DataFrame(rows)
    T.to_csv(SETTINGS["output_csv"], index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(T.to_string(index=False))
    print(f"\nwritten {SETTINGS['output_csv']}")


if __name__ == "__main__":
    main()
