"""
Parameter registry with provenance.

Every number the simulator uses lives here, with a tag that says where it came
from. A reviewer can trace any output back to its source.

Tags
----
DOC       Vendor datasheet or library source code.
MEAS      Directly measured value (v15 bench, v17 Stage B, v17 Nsukka).
FIT_cond  Fitted on the conducted Bucharest bench (v15).
FIT_ota   Fitted on Nsukka over-the-air data (v17).
INTERP    Interpolated between measured anchors.
LIT       Taken from a published model or paper. Replace when calibrated.
ASSUMED   Engineering assumption. Replace when data exist.

v15 = "Receiver Calibration and Censored Estimation for LoRa Path-Loss
       Modelling Near Sensitivity" (TIM submission).
v17 = SX1276 chain characterization (Stage B, Nsukka campaigns).
"""

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class P:
    value: object
    unit: str
    tag: str
    source: str
    note: str = ""


# =============================================================================
# SX1276 receiver chain
# =============================================================================
SX1276 = {
    # ---- port offsets --------------------------------------------------------
    "C_PORT_HF": P(-157, "dB", "DOC", "SX1276 datasheet Sec. 5.5.5", "HF port (>= 525 MHz in arduino-LoRa)"),
    "C_PORT_LF": P(-164, "dB", "DOC", "SX1276 datasheet Sec. 5.5.5", "LF port"),

    # ---- packet-RSSI measurement model: R = c + g*10log10(S + k*N) ----------
    "RSSI_C": P(-8.49, "dB", "FIT_cond", "v15 Sec. V-B", "g fixed at 1; SF7/125 kHz level sweep"),
    "RSSI_G": P(1.0, "-", "FIT_cond", "v15 Sec. V-B", "retained for P_in <= -88 dBm"),
    "RSSI_K": P(1.954, "-", "FIT_cond", "v15 Sec. V-B", "effective noise weight; bootstrap SE 0.069"),
    "STRONG_KNEE_DBM": P(-88.0, "dBm", "FIT_cond", "v15 Sec. V-A/V-B", "above this, strong-signal slope applies"),
    "STRONG_SLOPE": P(0.923, "dB/dB", "MEAS", "v15 Sec. V-A", "raw R slope for inputs >= -90.3 dBm"),
    "RSSI_PKT_SD": P(0.45, "dB", "MEAS", "v15 Sec. V-B, Table II note", "packet scatter before quantization"),

    # ---- receiver noise -------------------------------------------------------
    "NOISE_FLOOR_125K": P(-116.0, "dBm", "MEAS", "v15 Sec. V-C",
                          "packet-time receiver floor at 125 kHz, Oct 2026 sweeps. In runs E1 (Nov) and SNR_CONST "
                          "(Dec) the packet-time floor was -110 to -111 dBm while the idle floor stayed at -116.4 dBm; "
                          "calibrate per session (profiles/RFM95_A_SNR_CONST_Dec2026.json)"),
    "NOISE_SHIFT_SF7": P(0.0, "dB", "MEAS", "v15 Sec. V-C", "SF7 agrees with Eq. (4)"),
    "NOISE_SHIFT_SF12": P(-1.89, "dB", "MEAS", "v15 Sec. V-C", "registers respond as if noise 1.89 dB lower at SF12"),
    "IDLE_RSSI_OFFSET": P(-2.0, "dB", "MEAS", "v15 Sec. IV-B", "RegRssiValue read -118 dBm vs -116 dBm floor"),

    # ---- reported SNR ----------------------------------------------------------
    # Piecewise-linear map from true in-channel SNR to reported SNR mean.
    "SNR_MAP_X": P((-40.0, 0.0, 3.0, 15.0, 40.0), "dB", "FIT_cond", "v15 Sec. V-C, Fig. 4",
                   "unit slope <= 0 dB; -0.9 dB short at +3; -6.0 dB short at +15"),
    "SNR_MAP_Y": P((-40.0, 0.0, 2.1, 9.0, 9.75), "dB", "FIT_cond", "v15 Sec. V-C, Fig. 4", ""),
    "SNR_SAT": P(9.75, "dB", "MEAS", "v15 Sec. V-C", "upper plateau of reported SNR at SF7"),
    "SNR_PKT_SD": P(0.30, "dB", "MEAS", "v15 Sec. V-C", "packet SD 0.14-0.44 dB"),

    # ---- reception (packet fate) ----------------------------------------------
    # gamma_th is the 50 % valid-decode point on effective in-channel SNR.
    "GAMMA_TH_SF7": P(-8.1, "dB", "MEAS", "v15 Sec. V-C", "P_th = -124.1 dBm minus -116.0 dBm floor"),
    "GAMMA_TH_SF12": P(-19.7, "dB", "MEAS", "v15 Sec. V-C", "P_th = -137.6 dBm minus (-116.0 - 1.89) dBm"),
    # Bandwidth correction to gamma_th at SF7 (relative to 125 kHz), from v15 bench thresholds:
    # 62.5 kHz P_th -126.5 dBm -> gamma_th -7.49 dB; 500 kHz P_th -117.3 dBm -> -7.32 dB.
    "GAMMA_TH_BW_CORR": P({62.5e3: 0.61, 125e3: 0.0, 250e3: 0.39, 500e3: 0.78}, "dB", "MEAS",
                          "v15 Sec. V-C", "62.5 and 500 kHz measured at SF7; 250 kHz interpolated (INTERP); "
                          "applied at every SF (ASSUMED)"),
    "RSSI_K_BY_CONFIG": P({(7, 500e3): 1.53, (12, 125e3): 2.17}, "-", "FIT_cond", "v15 Sec. V-B",
                          "per-configuration k with g=1; default uses pooled k=1.954 (RMSE change <= 0.032 dB)"),
    "W_SF7": P(0.68, "dB", "MEAS", "v15 Sec. V-C", "probit width at SF7/125 kHz"),
    "W_SF12": P(0.46, "dB", "MEAS", "v15 Sec. V-C", "probit width at SF12/125 kHz"),
    "STAGE_OFFSET_A": P(-0.15, "dB", "ASSUMED", "-", "header detection threshold relative to gamma_th"),
    "STAGE_OFFSET_H": P(-0.08, "dB", "ASSUMED", "-", "packet completion threshold relative to gamma_th"),
    "STAGE_JITTER": P(0.15, "x w", "ASSUMED", "-", "independent per-stage jitter; set so CRC failures stay rare, as on the v15 SF7 noise sweep (6/420)"),
    "LAPSE_RATE": P(0.003, "-", "FIT_cond", "v15 Sec. IV-F", "isolated losses above the transition"),
    "RHO_SEL": P(0.5, "-", "ASSUMED", "-", "correlation of selection draw with RSSI/SNR residuals"),

    # ---- carrier frequency offset ---------------------------------------------
    "CFO_TH_LIN": P(0.0135, "dB/kHz", "FIT_cond", "v15 Sec. V-E", "threshold shift: +0.49 at -20 kHz, +1.03 at +20 kHz, SF12"),
    "CFO_TH_QUAD": P(0.0019, "dB/kHz^2", "FIT_cond", "v15 Sec. V-E", ""),
    "CFO_TH_SF_SCALING": P(True, "-", "ASSUMED", "-", "scale threshold shift by 2^(SF-12) below SF12"),
    "CFO_RSSI_TILT": P(0.019, "dB/kHz", "FIT_cond", "v15 Sec. V-E", "+0.76 dB over 40 kHz, low-SNR region"),
    "CFO_SNR_TILT": P(-0.020, "dB/kHz", "FIT_cond", "v15 Sec. V-E", "-0.80 dB over 40 kHz, low-SNR region"),
    "CRYSTAL_PPM_SD": P(10.0, "ppm", "ASSUMED", "-", "unit-to-unit crystal spread"),

    # ---- unit-to-unit -----------------------------------------------------------
    "UNIT_RSSI_SD": P(1.5, "dB", "ASSUMED", "bench Latin-square notes", "LILYGO_3 showed a probable 2-4 dB deficit"),

    # ---- driver-induced hardware state ------------------------------------------
    "LNA_BOOST_OFF_U": P(-5.103, "dB", "MEAS", "v17 Table I", "RadioHead sets RegLna=0x20; shift of raw U"),
    "LNA_BOOST_OFF_SNR": P(-1.060, "dB", "MEAS", "v17 Table I", "reported SNR reduction with boost off"),

    # ---- AGC gain state (reported only) -----------------------------------------
    "AGC_THRESHOLDS": P((-90.0, -80.0, -70.0, -60.0, -50.0), "dBm", "ASSUMED", "-",
                        "G1..G6 by total input power; G is reported only, R is gain-compensated"),

    # ---- trained per-configuration calibration (filled by calibrate.py) ------------
    "CAL_POINTS": P({}, "-", "FIT_user", "profile", "keys 'SF7_BW125000'; may hold c, k, gamma_th, w, snr_map_x/y, "
                    "noise_floor (packet-time), idle_floor and idle_offset (idle register, 1.1.0)"),

    # ---- coding rate: Hamming correction gain on the payload CRC stage -------------
    # CR 4/5, 4/6 detect only (t = 0); 4/7, 4/8 correct one bit per codeword (t = 1), and the
    # diagonal interleaver turns one wrong symbol into single-bit errors, so one bad symbol per
    # block is recoverable. Gain = reduction of the payload (D=3) threshold relative to CR 4/5.
    # Default from the imec/IDLab ns-3 BER fits (CR 4/5 vs 4/7, 125 kHz, 20-byte payload).
    # The explicit header is always CR 4/8, so the gain is applied to the payload stage only.
    "CR_GAIN_DB": P({1: {sf: 0.0 for sf in range(6, 13)}, 2: {sf: 0.0 for sf in range(6, 13)},
                     3: {6: 1.27, 7: 1.24, 8: 1.18, 9: 1.13, 10: 1.10, 11: 1.07, 12: 1.04},
                     4: {6: 1.27, 7: 1.24, 8: 1.18, 9: 1.13, 10: 1.10, 11: 1.07, 12: 1.04}},
                    "dB", "LIT", "imec/IDLab ns-3 lorawan BER model (Van den Abeele et al. 2017)",
                    "4/8 set equal to 4/7 (same t = 1); SF6 and SF12 extrapolated; calibrate with a CR 4/5 vs 4/8 threshold sweep"),

    # ---- payload length: packet-RSSI computation offset ------------------------------
    # Packet RSSI minus the 48/64-byte plateau, same frame family, Bucharest run E1 (RFM95_A, 125 kHz,
    # generator input fixed; mean over input levels). Short packets read low. The same offset appears
    # in packet RSSI minus in-packet RSSI, so it is in the chip's computation, not the input.
    "PAYLOAD_RSSI_OFFSET_DB": P({7: {10: -1.28, 16: -0.63, 20: -0.53, 24: -0.52, 32: -0.19, 48: -0.15, 64: 0.15,
                                     128: -0.39, 192: -0.02, 255: -0.27},
                                 9: {10: -3.39, 16: -2.00, 20: -1.46, 24: -0.87, 32: -0.22, 48: 0.07, 64: -0.07,
                                     128: -1.25},
                                 12: {10: -4.59, 16: -0.87, 20: -0.84, 24: -0.43, 32: -0.21, 48: 0.07, 64: -0.07,
                                      128: 0.16}},
                                "dB", "MEAS", "Bucharest run E1, packet_events (16 Nov 2026)",
                                "log-payload interpolation; held at the end values outside 10-255 B; SF interpolated; "
                                "125 kHz only measured, applied at all BW (ASSUMED)"),

    # ---- energy -----------------------------------------------------------------------
    "TX_CURRENT_MA": P({-4: 20.0, 7: 20.0, 13: 29.0, 17: 87.0, 20: 120.0}, "mA", "DOC",
                       "SX1276 data sheet IDDT (+7, +13 RFO; +17, +20 PA_BOOST); -4 dBm from 66 mW at 3.3 V "
                       "(Cattani, Boano, Roemer, JSAN 2017, RFM95)",
                       "linear interpolation in dBm; the RFO/PA_BOOST switch is board-dependent"),
    "SUPPLY_V": P(3.3, "V", "ASSUMED", "-", ""),
    "RX_CURRENT_MA": P(11.5, "mA", "DOC", "SX1276 data sheet IDDR, LnaBoost on, 125 kHz", "listening time per packet = time on air"),

    # ---- temperature hooks (off by default) ---------------------------------------
    "T_REF": P(25.0, "degC", "ASSUMED", "-", ""),
    "NF_TEMP_COEF": P(0.0, "dB/degC", "ASSUMED", "Boano et al. 2013/2018 motivate a non-zero value", "set >0 to enable"),
    "XTAL_TEMP_COEF": P(0.0, "ppm/degC^2", "ASSUMED", "-", "parabolic crystal drift; set e.g. -0.035 to enable"),
}

# Datasheet sensitivity at 125 kHz (for the conventional baseline)
SENSITIVITY_SX1276_125K = {7: -123.0, 8: -126.0, 9: -129.0, 10: -132.0, 11: -134.5, 12: -137.0}  # DOC
# ns-3 LoRaWAN end-device table (SX1272 datasheet) and gateway table (SX1301)
SENSITIVITY_NS3_ED = {7: -124.0, 8: -127.0, 9: -130.0, 10: -133.0, 11: -135.0, 12: -137.0}       # DOC (code)
SENSITIVITY_NS3_GW = {7: -130.0, 8: -132.5, 9: -135.0, 10: -137.5, 11: -140.0, 12: -142.5}      # DOC (code)

# =============================================================================
# SX1262 relative to SX1276 (co-located, v17 Table II; one input level only)
# =============================================================================
SX1262_TOTAL_OFFSET = {7: 8.50, 8: 8.38, 9: 8.53, 10: 8.57, 11: 9.01, 12: 9.25}   # MEAS, dB
SX1262_PKT_MINUS_SIG = {7: 1.75, 8: 1.81, 9: 1.88, 10: 1.76, 11: 2.34, 12: 2.56}  # MEAS, dB
SX1262_NOTE = ("Offsets measured over the air at one input level (SX1276 U-157 near -115 dBm). "
               "Valid near that level only. SX1262 reports RssiPkt=-P/2, SignalRssiPkt=-W/2 (0.5 dB steps).")


# =============================================================================
# helpers
# =============================================================================
def value(name, table=SX1276):
    return table[name].value


def interp_sf(sf, v7, v12):
    """Linear interpolation between SF7 and SF12 anchors (tag: INTERP)."""
    return v7 + (sf - 7) * (v12 - v7) / 5.0


def cal_key(sf, bw_hz):
    return f"SF{int(sf)}_BW{int(round(bw_hz))}"


def provenance_table(table=SX1276):
    """List of rows for export: name, value, unit, tag, source, note."""
    return [(k, p.value, p.unit, p.tag, p.source, p.note) for k, p in table.items()]


def override(**kwargs):
    """Return a copy of the SX1276 table with selected values replaced (tag becomes USER)."""
    t = dict(SX1276)
    for k, v in kwargs.items():
        if k not in t:
            raise KeyError(f"unknown parameter {k}")
        t[k] = replace(t[k], value=v, tag="USER", note=f"overridden (was {t[k].value})")
    return t
