"""
Receiver abstractions of other LoRa simulators, re-implemented from their source code.

Each emulator maps a known receiver-input power P_in (dBm) and configuration to what that simulator
would produce for one attempt: valid-decode probability, reported RSSI, reported SNR (None where the
simulator produces no such output). Only the reception and reporting rules are emulated; propagation,
interference and MAC are irrelevant on a conducted bench, where P_in is known.

Sources (tables are copied verbatim; verify_against_source() re-reads them from a clone and checks):
  LoRaSim     github.com/adwaitnd/lorasim (mirror of Bor & Voigt's LoRaSim) @392d23a, loraDir.py L72-80, L410-411
              sensitivity table measured by Bor et al.; packet lost if rssi < sensitivity; rssi = Prx.
  ns-3        github.com/signetlabdei/lorawan @723a88a, model/end-device-lora-phy.cc (SENSITIVITY),
              model/simple-end-device-lora-phy.cc L200 (lost if rxPowerDbm < sens), tag.SetReceivePower(rxPower),
              model/adr-component.cc RxPowerToSNR: SNR = P + 174 - 10log10(B) - NF, B = 125 kHz, NF = 6 dB.
  FLoRa       github.com/florasim/flora @17b8d25, src/LoRaPhy/LoRaReceiver.cc getSensitivity (reception if
              power >= sensitivity), LoRaAnalogModel.cc getBackgroundNoisePower (noise = same table),
              RSSI = reception power, SNIR = power / (background noise + interference).
  IDLab ns-3  github.com/imec-idlab/ns-3-dev-git branch lorawan @0b80ed1, src/lorawan/model/lorawan-error-model.cc
              (log10 BER = a exp(b SNR), SNR clipped to [snr_min, 0]; header cutoff getSNRCutoffForRX),
              lorawan-phy.cc (packet lost with probability 1 - (1-BER)^nbits, nbits = ToA x SF*BW/2^SF),
              lorawan-spectrum-value-helper.cc (noise = k*290 K*125 kHz, noise factor 1). No RSSI output.
  LoRaWANSim (Marini et al. 2021): source not publicly available; not emulated.
"""

import math
import re
from pathlib import Path

import numpy as np

from . import theory

LORASIM_SENS = {7: -126.5, 8: -127.25, 9: -131.25, 10: -132.75, 11: -134.5, 12: -133.25}      # BW 125 kHz column
NS3_ED_SENS = {7: -124.0, 8: -127.0, 9: -130.0, 10: -133.0, 11: -135.0, 12: -137.0}
NS3_NF_DB = 6.0
FLORA_SENS = {7: -124.0, 8: -127.0, 9: -130.0, 10: -133.0, 11: -135.0, 12: -137.0}
IDLAB_A = {(7, 1): -30.25798896, (7, 3): -105.19660816, (8, 1): -77.10020378, (8, 3): -289.81333927,
           (9, 1): -244.64237268, (9, 3): -1114.33115567, (10, 1): -725.95557882, (10, 3): -4285.44400727,
           (11, 1): -2109.80642246, (11, 3): -20771.69446082, (12, 1): -4452.36530463, (12, 3): -98658.11656301}
IDLAB_B = {(7, 1): 0.28570229, (7, 3): 0.37455655, (8, 1): 0.29933678, (8, 3): 0.37560498,
           (9, 1): 0.32227064, (9, 3): 0.39694465, (10, 1): 0.33393115, (10, 3): 0.41164155,
           (11, 1): 0.34073142, (11, 3): 0.43318930, (12, 1): 0.33174696, (12, 3): 0.44852713}
IDLAB_CUTOFF = {(7, 1): -12.2833, (7, 3): -12.6982, (8, 1): -14.8485, (8, 3): -15.3588, (9, 1): -17.3749,
                (9, 3): -17.9260, (10, 1): -20.0254, (10, 3): -20.5581, (11, 1): -22.7568, (11, 3): -23.1791,
                (12, 1): -25.6243, (12, 3): -25.8602}
IDLAB_SNR_MIN = {7: -20, 8: -20, 9: -20, 10: -20, 11: -23, 12: -26}
IDLAB_NOISE_DBM = 10 * math.log10(1.3803e-23 * 290.0 * 125e3) + 30          # -123.007 dBm


def _bw_ok(bw_hz):
    return abs(bw_hz - 125e3) < 1


def lorasim(P, sf, bw_hz=125e3, **_):
    if not _bw_ok(bw_hz):
        return None
    P = np.asarray(P, float)
    return {"p_dec": (P >= LORASIM_SENS[sf]).astype(float), "rssi": P, "snr": None}


def ns3(P, sf, bw_hz=125e3, **_):
    if not _bw_ok(bw_hz):
        return None
    P = np.asarray(P, float)
    return {"p_dec": (P >= NS3_ED_SENS[sf]).astype(float), "rssi": P,
            "snr": P + 174 - 10 * np.log10(125e3) - NS3_NF_DB}


def flora(P, sf, bw_hz=125e3, **_):
    if not _bw_ok(bw_hz):
        return None
    P = np.asarray(P, float)
    return {"p_dec": (P >= FLORA_SENS[sf]).astype(float), "rssi": P, "snr": P - FLORA_SENS[sf]}


def idlab(P, sf, bw_hz=125e3, cr=5, payload_bytes=16, **_):
    """cr given as the denominator (5 = 4/5). IDLab supports CR 4/5 (index 1) and 4/7 (index 3) only."""
    cri = {5: 1, 7: 3}.get(int(cr))
    if not _bw_ok(bw_hz) or cri is None:
        return None
    P = np.asarray(P, float)
    snr = P - IDLAB_NOISE_DBM
    x = np.clip(snr, IDLAB_SNR_MIN[sf], 0.0)
    ber = np.minimum(10 ** (IDLAB_A[(sf, cri)] * np.exp(IDLAB_B[(sf, cri)] * x)), 1.0)
    toa_ms = 1e3 * theory.time_on_air(sf, bw_hz, payload_bytes, cr - 4)[1]
    nbits = math.ceil(toa_ms * (sf * bw_hz / 2 ** sf) / 1000)
    p = np.where(snr > IDLAB_CUTOFF[(sf, cri)], (1 - ber) ** nbits, 0.0)
    return {"p_dec": p, "rssi": None, "snr": None}


EMULATORS = {"LoRaSim": lorasim, "ns-3 (Padova)": ns3, "FLoRa": flora, "ns-3 (IDLab)": idlab}


# ----------------------------------------------------------------------------- verification
def verify_against_source(root):
    """Re-read every copied constant from cloned sources under root; return list of (item, ok, detail)."""
    root = Path(root)
    out = []
    src = (root / "lorasim_adwaitnd_lorasim" / "loraDir.py").read_text()
    for sf in range(7, 13):
        m = re.search(rf"sf{sf} = np\.array\(\[{sf},([-\d.]+),", src)
        out.append((f"LoRaSim sens SF{sf}", m and float(m.group(1)) == LORASIM_SENS[sf], m.group(1) if m else "missing"))
    rule = "if node.packet.rssi < sensitivity:" in src
    out.append(("LoRaSim rule rssi < sensitivity -> lost", rule, ""))
    s = (root / "lorawan" / "model" / "end-device-lora-phy.cc").read_text()
    m = re.search(r"EndDeviceLoraPhy::SENSITIVITY\[6\] = \{([^}]*)\}", s)
    vals = [float(v) for v in m.group(1).split(",")]
    out.append(("ns-3 end-device sensitivity", vals == [NS3_ED_SENS[k] for k in range(7, 13)], str(vals)))
    a = (root / "lorawan" / "model" / "adr-component.cc").read_text()
    h = (root / "lorawan" / "model" / "adr-component.h").read_text()
    out.append(("ns-3 SNR = P + 174 - 10log10(B) - NF", "transmissionPower + 174 - 10 * log10(B) - NF" in a
                and "NF = 6" in h and "B = 125000" in h, ""))
    f = (root / "flora" / "src" / "LoRaPhy" / "LoRaReceiver.cc").read_text()
    body = f[f.index("LoRaReceiver::getSensitivity"):]
    for sf in range(7, 13):
        m = re.search(rf"getLoRaSF\(\) == {sf}\)\s*\{{\s*if\(reception->getLoRaBW\(\) == Hz\(125000\)\) "
                      rf"sensitivity = W\(math::dBmW2mW\(([-\d.]+)\)", body)
        out.append((f"FLoRa sens SF{sf}", m and float(m.group(1)) == FLORA_SENS[sf], m.group(1) if m else "missing"))
    e = (root / "idlab" / "src" / "lorawan" / "model" / "lorawan-error-model.cc").read_text()
    a_src = [float(v) for v in re.findall(r"m_aCoefficients\[\d+\] =\s*([-\d.]+);", e)]
    b_src = [float(v) for v in re.findall(r"m_bCoefficients\[\d+\] =\s*([-\d.]+);", e)]
    keys = [(sf, c) for sf in range(7, 13) for c in (1, 3)]
    out.append(("IDLab a coefficients", a_src == [IDLAB_A[k] for k in keys], f"{len(a_src)} values"))
    out.append(("IDLab b coefficients", b_src == [IDLAB_B[k] for k in keys], f"{len(b_src)} values"))
    cut = [float(v) for v in re.findall(r"return (-\d+\.\d+);", e[e.index("getSNRCutoffForRX"):])]
    out.append(("IDLab SNR cutoffs", cut == [IDLAB_CUTOFF[k] for k in keys], f"{len(cut)} values"))
    return out
