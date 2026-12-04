"""
Conventional simulator receiver convention (ns-3 LoRaWAN, LoRaSim style).

  RSSI  = P_in                       (received power reported as RSSI)
  SNR   = P_in - thermal floor       (-174 + 10log10(BW) + NF)
  decode iff P_in >= sensitivity[SF] (hard threshold)

No quantization, no estimator compression, no selection, no driver law.
An optional BER-curve mode mimics FLoRa (soft, but still reports P_in as RSSI).
"""

import numpy as np
from scipy.stats import norm

from . import params as prm

TABLES = {
    "SX1276_DATASHEET": prm.SENSITIVITY_SX1276_125K,
    "NS3_END_DEVICE": prm.SENSITIVITY_NS3_ED,
    "NS3_GATEWAY": prm.SENSITIVITY_NS3_GW,
}


def conventional(P_in, *, sf=7, bw_hz=125e3, nf_db=6.0, table="SX1276_DATASHEET",
                 mode="hard", N_ext=None):
    P_in = np.asarray(P_in, float)
    sens = TABLES[table][sf] + 10 * np.log10(bw_hz / 125e3)
    floor = -174 + 10 * np.log10(bw_hz) + nf_db
    if N_ext is not None:
        floor = 10 * np.log10(10 ** (floor / 10) + 10 ** (np.asarray(N_ext, float) / 10))
    snr = P_in - floor
    if mode == "hard":
        decoded = P_in >= sens
        p = decoded.astype(float)
    else:                                  # FLoRa-like smooth curve on SNR, width 1 dB
        snr_req = sens - (-174 + 10 * np.log10(bw_hz) + nf_db)
        p = norm.cdf((snr - snr_req) / 1.0)
        decoded = None
    return {"rssi": P_in, "snr": snr, "p_decode": p, "decoded": decoded, "sensitivity": sens}


def conventional_sample(P_in, rng, **kw):
    out = conventional(P_in, **kw)
    if out["decoded"] is None:
        out["decoded"] = rng.random(len(out["p_decode"])) < out["p_decode"]
    d = out["decoded"]
    out["D"] = np.where(d, 3, 0)
    out["rssi"] = np.where(d, out["rssi"], np.nan)
    out["snr"] = np.where(d, out["snr"], np.nan)
    return out
