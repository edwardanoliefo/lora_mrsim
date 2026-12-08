"""
Consistency checks against measured anchors (v15 bench, v17 Stage B, run SNR_CONST from 1.1.0).

These reproduce the data the parameters were taken from. They show the code
implements the parameters correctly. They are not independent validation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from .receiver import SX1276Receiver


def _fit_probit(levels, k, m):
    def nll(t):
        p = np.clip(norm.cdf((levels - t[0]) / np.exp(t[1])), 1e-9, 1 - 1e-9)
        return -(k * np.log(p) + (m - k) * np.log(1 - p)).sum()
    r = minimize(nll, [levels.mean(), 0.0], method="Nelder-Mead")
    return r.x[0], np.exp(r.x[1])


def run_checks(rng=None, n=4000):
    rng = rng or np.random.default_rng(7)
    rx = SX1276Receiver()
    rows = []

    def add(name, sim, target, tol, source):
        rows.append({"check": name, "simulated": round(float(sim), 3), "target": target,
                     "tolerance": tol, "pass": abs(sim - target) <= tol, "source": source})

    for sf, target in ((7, -124.1), (12, -137.6)):
        lv = np.arange(target - 3, target + 3.01, 0.25)
        k = np.array([(rx.process(np.full(n // 4, l), sf=sf, rng=rng)["D"] == 3).sum() for l in lv])
        pth, w = _fit_probit(lv, k, np.full(len(lv), n // 4))
        add(f"50% reception threshold SF{sf} (dBm)", pth, target, 0.3, "v15 Sec. V-C")

    for bw, target in ((62.5e3, -126.5), (500e3, -117.3)):
        lv = np.arange(target - 3, target + 3.01, 0.25)
        k = np.array([(rx.process(np.full(n // 4, l), sf=7, bw_hz=bw, rng=rng)["D"] == 3).sum() for l in lv])
        pth, w = _fit_probit(lv, k, np.full(len(lv), n // 4))
        add(f"50% reception threshold SF7/{bw/1e3:g} kHz (dBm)", pth, target, 0.3, "v15 Sec. V-C")

    for lv, target, tol in ((-106.0, 0.84, 0.05),):
        a = rx.rssi_mean(np.array([lv - 0.5]), rx.noise_floor(7, 125e3))[0]
        b = rx.rssi_mean(np.array([lv + 0.5]), rx.noise_floor(7, 125e3))[0]
        add(f"raw RSSI slope at {lv:.0f} dBm (dB/dB)", b - a, target, tol, "v15 Sec. V-A")

    # noise sweep: median raw RSSI rise at in-channel C/N = -9 dB, signal -90.3 dBm
    s = np.full(n, -90.3)
    r0 = np.nanmedian(rx.process(s, None, sf=7, rng=rng)["U"])
    r1 = np.nanmedian(rx.process(s, np.full(n, -90.3 + 9.0), sf=7, rng=rng)["U"])
    add("raw RSSI rise, noise sweep to C/N -9 dB (dB)", r1 - r0, 12.0, 1.0, "v15 Sec. V-A")

    o = rx.process(np.full(n, -60.0), sf=7, rng=rng)
    add("reported SNR plateau (dB)", np.nanmean(o["V"]) / 4, 9.75, 0.3, "v15 Sec. V-C")

    o_raw = rx.process(np.full(n, -110.0), sf=7, driver="RAW", rng=np.random.default_rng(1))
    o_rh = rx.process(np.full(n, -110.0), sf=7, driver="RADIOHEAD", rng=np.random.default_rng(1))
    add("RadioHead raw-U shift vs RAW (dB)", np.nanmean(o_rh["U"]) - np.nanmean(o_raw["U"]), -5.10, 0.3,
        "v17 Table I")

    o = rx.process(np.full(n, -100.0), sf=11, driver="ARDUINO_LORA", rng=rng)
    add("Arduino-LoRa SF11 valid fraction", (o["D"] == 3).mean(), 0.0, 0.0, "v17 Table I")

    # strong-signal slope
    a = rx.rssi_mean(np.array([-80.0]), rx.noise_floor(7, 125e3))[0]
    b = rx.rssi_mean(np.array([-60.0]), rx.noise_floor(7, 125e3))[0]
    add("strong-signal raw RSSI slope (dB/dB)", (b - a) / 20, 0.923, 0.01, "v15 Sec. V-A")

    # ---- 1.1.0: anchors from run SNR_CONST, with its bundled profile ----------------------------------
    prof_path = Path(__file__).resolve().parents[1] / "profiles" / SNR_CONST_PROFILE
    if prof_path.exists():
        from .profiles import load, build_table
        rxp = SX1276Receiver(table=build_table(load(prof_path)))
        o = rxp.process(np.full(n, -118.0), np.full(n, -118.0), sf=7, rng=rng)
        add("reported SNR, SF7, noise -118 dBm, C/N 0 dB (dB)", np.nanmean(o["V"][o["D"] == 3]) / 4, -7.87, 0.3,
            "run SNR_CONST")
        lv = np.array([-100.0, -110.0, -115.0, -119.0, -123.0])
        y = []
        for l in lv:
            o = rxp.process(np.full(n // 4, l), np.full(n // 4, l + 5.0), sf=9, rng=rng)
            k_ = o["D"] == 3
            y.append(np.nanmean(o["U"][k_] + rxp.v("C_PORT_HF") + np.minimum(o["V"][k_] / 4, 0)))
        add("slope of RSSI + min(SNR, 0), SF9, C/N -5 dB (dB/dB)", np.polyfit(lv, y, 1)[0], 1.007, 0.05,
            "run SNR_CONST")
        o = rxp.process(np.full(n // 4, -200.0), None, sf=7, rng=rng)
        add("idle register, RF off (dBm)", np.mean(o["idle_rssi"]), -121.1, 0.5, "run SNR_CONST, cell_noise.csv")
    return pd.DataFrame(rows)


SNR_CONST_PROFILE = "RFM95_A_SNR_CONST_Dec2026.json"
