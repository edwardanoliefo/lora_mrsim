"""
Driver (host library) reporting laws: raw registers (U, V) -> reported (RSSI, SNR).

U = RegPktRssiValue (0..255), V = RegPktSnrValue as signed int8 (quarter dB).
Each law is written to match the library source. Verify each against your
v17 Stage-B bit-exact replay before publication.

Also holds the hardware side effects a driver imposes (LNA boost, LDRO).
"""

from dataclasses import dataclass, field

import numpy as np

from .params import SX1276


def _port_offset(freq_hz, threshold_hz):
    return -157 if freq_hz >= threshold_hz else -164


def _trunc_div(a, b):
    """C integer division (truncates toward zero)."""
    return np.trunc(np.asarray(a, float) / b)


def law_raw(U, V, freq_hz):
    """RAW firmware: register value referred to dBm, no correction."""
    return U + _port_offset(freq_hz, 525e6), V / 4.0


def law_datasheet(U, V, freq_hz):
    """SX1276 datasheet Sec. 5.5.5 packet strength."""
    off = _port_offset(freq_hz, 525e6)
    snr = V / 4.0
    rssi = np.where(snr < 0, off + U + snr, off + U * 16.0 / 15.0)
    return rssi, snr


def law_arduino_lora(U, V, freq_hz):
    """sandeepmistry/arduino-LoRa LoRa.cpp: packetRssi() = U - 157 (HF, f >= 525 MHz);
    packetSnr() = int8 * 0.25. No SNR correction, integer RSSI."""
    return (U + _port_offset(freq_hz, 525e6)).astype(float), V * 0.25


def law_radiolib(U, V, freq_hz):
    """jgromes/RadioLib SX127x::getRSSICommon: offset + U, plus SNR if SNR < 0.
    NOTE: SX1278/SX1276 class passes -157 only if f >= 868 MHz, else -164.
    At 867.1-867.9 MHz this gives a 7 dB lower RSSI. Check on hardware."""
    off = _port_offset(freq_hz, 868e6)
    snr = V * 0.25
    rssi = off + U + np.where(snr < 0, snr, 0.0)
    return rssi, snr


def law_radiohead_126(U, V, freq_hz):
    """RadioHead RH_RF95 (v1.26 as used in Funchal):
         _lastSNR  = (int8_t)V / 4            (integer division)
         if _lastSNR < 0: rssi = U + _lastSNR
         else:            rssi = (int)U * 16 / 15   (integer)
         rssi -= 157 (HF port)
    VERIFY against your Stage-B replay: the integer SNR division is from the source as read."""
    off = _port_offset(freq_hz, 525e6)
    snr_i = _trunc_div(V, 4)
    rssi = np.where(snr_i < 0, U + snr_i, np.trunc(U * 16.0 / 15.0)) + off
    return rssi, snr_i


@dataclass(frozen=True)
class DriverProfile:
    name: str
    law: object
    lna_boost: bool = True
    ldro_fail_sf: tuple = ()          # SF values at 125 kHz that fail completely
    note: str = ""


DRIVERS = {
    "RAW": DriverProfile("RAW", law_raw, note="raw-register firmware (reference)"),
    "DATASHEET": DriverProfile("DATASHEET", law_datasheet, note="SX1276 datasheet packet strength"),
    "ARDUINO_LORA": DriverProfile("ARDUINO_LORA", law_arduino_lora, ldro_fail_sf=(11,),
                                  note="v17 Table I: 0/100 at SF11 (LDRO mismatch)"),
    "RADIOLIB": DriverProfile("RADIOLIB", law_radiolib, note="SNR<0 compensation; 868 MHz port threshold"),
    "RADIOHEAD": DriverProfile("RADIOHEAD", law_radiohead_126, lna_boost=False,
                               note="v17 Table I: RegLna=0x20 (boost off), U -5.10 dB, SNR -1.06 dB"),
}


# =============================================================================
# SX1262 reporting (different silicon)
# =============================================================================
def sx1262_registers(rssi_total_dbm, rssi_signal_dbm, snr_db):
    """SX1262 GetPacketStatus: P = -2*RssiPkt, W = -2*SignalRssiPkt, Q = int8(4*SNR)."""
    P = np.clip(np.round(-2 * rssi_total_dbm), 0, 255)
    W = np.clip(np.round(-2 * rssi_signal_dbm), 0, 255)
    Q = np.clip(np.round(4 * snr_db), -128, 127)
    return P, W, Q


def law_sx1262_radiolib(P, W, Q):
    """RadioLib SX126x exports SignalRssiPkt = -W/2 (v17: 0.000 dB error)."""
    return -W / 2.0, Q / 4.0


def law_sx1262_raw_total(P, W, Q):
    return -P / 2.0, Q / 4.0
