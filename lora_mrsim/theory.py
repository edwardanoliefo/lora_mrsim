"""
Closed forms from the theoretical model (see theoretical_model.tex).
"""

import math

import numpy as np
from scipy.stats import norm

from .drivers import DRIVERS


def time_on_air(sf, bw_hz, payload_bytes, cr=1, n_preamble=8, crc=True, implicit_header=False, ldro=None):
    """Semtech time on air. cr: 1..4 for 4/5..4/8. Returns (T_symbol_s, ToA_s, payload_symbols, ldro)."""
    ts = 2 ** sf / bw_hz
    de = (1 if ts > 16e-3 else 0) if ldro is None else int(ldro)
    num = 8 * payload_bytes - 4 * sf + 28 + 16 * int(crc) - 20 * int(implicit_header)
    n_pay = 8 + max(math.ceil(num / (4 * (sf - 2 * de))) * (cr + 4), 0)
    return ts, (n_preamble + 4.25 + n_pay) * ts, n_pay, de


def p_threshold(rx, sf, bw_hz, driver="RAW", n_ext=None, cr=1):
    """50 % valid-decode input power (dBm)."""
    n_eff = rx.noise_floor(sf, bw_hz)
    if n_ext is not None:
        n_eff = 10 * np.log10(10 ** (n_eff / 10) + 10 ** (n_ext / 10))
    snr_shift = 0.0 if DRIVERS[driver].lna_boost else rx.v("LNA_BOOST_OFF_SNR")
    gain = rx.cr_gain(sf, cr) if hasattr(rx, "cr_gain") else 0.0
    return n_eff - snr_shift + rx.gamma_th(sf, bw_hz) - gain, n_eff


def blind_band(rx, sf, bw_hz):
    """Width (dB) of the input band where packets decode but dR/dP < 0.5."""
    k = rx.cal(sf, bw_hz).get("k", rx.v("RSSI_K"))
    return 10 * np.log10(k) - rx.gamma_th(sf, bw_hz)


def rssi_floor(rx, sf, bw_hz, n_eff=None):
    n_eff = rx.noise_floor(sf, bw_hz) if n_eff is None else n_eff
    return float(rx.rssi_mean(np.array([-250.0]), n_eff, sf, bw_hz)[0])


def p_delivery(mu, sigma, rx, sf, bw_hz, driver="RAW", n_ext=None):
    """Probit-normal delivery with Gaussian spread sigma (dB) about mean input mu."""
    pth, _ = p_threshold(rx, sf, bw_hz, driver, n_ext)
    w = rx.width(sf, bw_hz)
    a = (np.asarray(mu, float) - pth) / np.hypot(sigma, w)
    return (1 - rx.v("LAPSE_RATE")) * norm.cdf(a)


def survivor_rssi(mu, sigma, rx, sf, bw_hz, driver="RAW", n_ext=None):
    """Mean raw packet RSSI (dBm) of decoded packets, by quadrature (Eq. er)."""
    pth, n_eff = p_threshold(rx, sf, bw_hz, driver, n_ext)
    w = rx.width(sf, bw_hz)
    u_shift = 0.0 if DRIVERS[driver].lna_boost else rx.v("LNA_BOOST_OFF_U")
    out = []
    for m in np.atleast_1d(mu):
        s = np.linspace(m - 6 * max(sigma, 0.5), m + 6 * max(sigma, 0.5), 1201)
        wt = norm.pdf(s, m, max(sigma, 1e-6)) * norm.cdf((s - pth) / w)
        h = rx.rssi_mean(s, n_eff, sf, bw_hz) + u_shift
        out.append((h * wt).sum() / wt.sum() if wt.sum() > 0 else np.nan)
    return np.array(out)


def tx_current_ma(rx, tx_power_dbm):
    tab = {float(k): v for k, v in rx.v("TX_CURRENT_MA").items()}; ks = sorted(tab)
    return float(np.interp(tx_power_dbm, ks, [tab[k] for k in ks]))


def link_summary(rx, *, sf, bw_hz, payload_bytes, cr=1, tx_power_dbm=14.0, gains_db=0.0, driver="RAW", n_ext=None):
    ts, toa, npay, de = time_on_air(sf, bw_hz, payload_bytes, cr)
    pth, n_eff = p_threshold(rx, sf, bw_hz, driver, n_ext, cr)
    i_tx = tx_current_ma(rx, tx_power_dbm)
    e_tx = i_tx * 1e-3 * rx.v("SUPPLY_V") * toa * 1e3          # mJ per transmitted packet
    e_rx = rx.v("RX_CURRENT_MA") * 1e-3 * rx.v("SUPPLY_V") * toa * 1e3
    k = rx.cal(sf, bw_hz).get("k", rx.v("RSSI_K"))
    slope = 1 / (1 + k * 10 ** (-(pth - n_eff) / 10))
    return {
        "SF": sf, "BW (kHz)": bw_hz / 1e3, "symbol time (ms)": ts * 1e3, "time on air (ms)": toa * 1e3,
        "LDRO": de, "noise floor (dBm)": n_eff, "50% threshold (dBm)": pth,
        "max path loss (dB)": tx_power_dbm + gains_db - pth,
        "RSSI floor (dBm)": rssi_floor(rx, sf, bw_hz, n_eff),
        "RSSI slope at threshold (dB/dB)": slope,
        "RSSI-blind band (dB)": blind_band(rx, sf, bw_hz),
        "coding-rate gain (dB)": rx.cr_gain(sf, cr) if hasattr(rx, "cr_gain") else 0.0,
        "payload RSSI offset (dB)": rx.payload_rssi_offset(sf, payload_bytes) if hasattr(rx, "payload_rssi_offset") else 0.0,
        "TX current (mA)": i_tx,
        "TX energy per packet (mJ)": e_tx,
        "RX energy per packet (mJ)": e_rx,
        "TX energy per payload kbit at full delivery (mJ)": e_tx / (payload_bytes * 8 / 1000),
    }
