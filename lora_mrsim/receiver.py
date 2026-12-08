"""
SX1276 receiver observation model M_RX.

    (P_in, N_ext, q, u) -> (U, V, D, G) -> driver -> (RSSI_reported, SNR_reported)

Stages, in order:
  1. Effective noise: receiver floor (bandwidth, SF shift, temperature) + external.
  2. Driver hardware state: LNA boost on/off.
  3. Joint residual draw (RSSI, SNR, selection share packet-level variation).
  4. Nested reception: header (A), completion (H), CRC (C) -> D in {0,1,2,3}.
  5. Packet-RSSI estimator: signal-plus-noise law with noise weight k, strong-signal slope,
     unit offset, CFO tilt -> 8-bit register U.
  6. Packet-SNR estimator: compression, saturation, CFO tilt -> signed quarter-dB register V.
  7. AGC gain state G (reported only).
  8. Driver reporting law.
Registers exist only where D >= 2 (completed packets); elsewhere they are NaN.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from . import params as prm
from .drivers import DRIVERS, sx1262_registers, law_sx1262_radiolib, law_sx1262_raw_total


@dataclass
class Unit:
    """One physical receiver board."""
    name: str = "UNIT_0"
    rssi_offset_db: float = 0.0       # board offset on packet RSSI
    crystal_ppm: float = 0.0          # crystal error (receiver side)

    @staticmethod
    def random(name, rng, table=prm.SX1276):
        return Unit(name,
                    rng.normal(0, table["UNIT_RSSI_SD"].value),
                    rng.normal(0, table["CRYSTAL_PPM_SD"].value))


# Measured unit fingerprints (bench notes). Add yours here.
KNOWN_UNITS = {
    "BENCH_RFM95": Unit("BENCH_RFM95", 0.0, 0.0),                   # v15 reference board
    "LILYGO_2": Unit("LILYGO_2", 0.0, -10560 / 868.1),              # MEAS crystal offset, -12.2 ppm
}


def db_sum(*levels_dbm):
    """Power sum in dB of arrays that may contain -inf."""
    tot = np.zeros(np.broadcast(*levels_dbm).shape)
    for lv in levels_dbm:
        tot = tot + np.power(10.0, np.asarray(lv, float) / 10.0)
    return 10 * np.log10(np.maximum(tot, 1e-30))


class SX1276Receiver:
    def __init__(self, unit=None, table=prm.SX1276):
        self.t = table
        self.unit = unit or Unit()

    # ------------------------------------------------------------------ pieces
    def v(self, k):
        return self.t[k].value

    def cal(self, sf, bw_hz):
        """Per-configuration calibration from a trained profile, or {} if none."""
        pts = self.t["CAL_POINTS"].value if "CAL_POINTS" in self.t else {}
        if sf is None or bw_hz is None:
            return {}
        exact = pts.get(prm.cal_key(sf, bw_hz)) or {}
        # Between two calibrated SFs at the same bandwidth, interpolate scalar fields linearly in SF
        # (the INTERP convention of the defaults). No extrapolation; SNR maps are not interpolated.
        same_bw = {}
        for key, v in pts.items():
            s_, b_ = key.split("_BW")
            if int(b_) == int(round(bw_hz)):
                same_bw[int(s_[2:])] = v
        lo = [s for s in same_bw if s < sf]
        hi = [s for s in same_bw if s > sf]
        if not lo or not hi:
            return exact
        s0, s1 = max(lo), min(hi)
        a, b = same_bw[s0], same_bw[s1]
        f = (sf - s0) / (s1 - s0)
        out = {k: a[k] + f * (b[k] - a[k]) for k in a
               if k in b and isinstance(a[k], (int, float)) and isinstance(b[k], (int, float))}
        out.update(exact)                     # values fitted at this SF take precedence
        return out

    def idle_mean(self, N_ext, sf, bw_hz, temp_c=None):
        """Mean idle-register reading (dBm) between packets.
        With a profile that holds idle_floor and idle_offset (1.1.0), the idle register has its own floor,
        which can lie below the packet-time floor (run SNR_CONST: -116.4 against about -110.5 dBm).
        Without them, the 1.0.0 behaviour: packet-time floor plus IDLE_RSSI_OFFSET."""
        c = self.cal(sf, bw_hz)
        n_ext = np.asarray(-np.inf if N_ext is None else N_ext, float)
        if "idle_floor" in c and "idle_offset" in c:
            n_idle = c["idle_floor"]
            if temp_c is not None:
                n_idle = n_idle + self.v("NF_TEMP_COEF") * (np.asarray(temp_c, float) - self.v("T_REF"))
            return db_sum(np.broadcast_to(n_idle, n_ext.shape), n_ext) + c["idle_offset"]
        return db_sum(np.broadcast_to(self.noise_floor(sf, bw_hz, temp_c), n_ext.shape), n_ext) \
            + self.v("IDLE_RSSI_OFFSET")

    def noise_floor(self, sf, bw_hz, temp_c=None):
        """Effective receiver in-channel noise during a packet (dBm): the floor that packet RSSI, packet SNR
        and decoding see. The idle register between packets has its own floor (idle_mean)."""
        c = self.cal(sf, bw_hz)
        if "noise_floor" in c:
            n = c["noise_floor"]
        else:
            shift = prm.interp_sf(sf, self.v("NOISE_SHIFT_SF7"), self.v("NOISE_SHIFT_SF12"))
            n = self.v("NOISE_FLOOR_125K") + 10 * np.log10(bw_hz / 125e3) + shift
        if temp_c is not None:
            n = n + self.v("NF_TEMP_COEF") * (np.asarray(temp_c, float) - self.v("T_REF"))
        return n

    def gamma_th(self, sf, bw_hz=125e3):
        """50 % valid-decode point on effective in-channel SNR (dB)."""
        cal = self.cal(sf, bw_hz)
        if "gamma_th" in cal:
            return cal["gamma_th"]
        corr = self.v("GAMMA_TH_BW_CORR")
        bws = np.array(sorted(corr))
        c = np.interp(np.log2(bw_hz), np.log2(bws), [corr[b] for b in bws])
        return prm.interp_sf(sf, self.v("GAMMA_TH_SF7"), self.v("GAMMA_TH_SF12")) + c

    def width(self, sf, bw_hz=125e3):
        cal = self.cal(sf, bw_hz)
        if "w" in cal:
            return cal["w"]
        return prm.interp_sf(sf, self.v("W_SF7"), self.v("W_SF12"))

    def cfo_threshold_shift(self, cfo_khz, sf):
        s = self.v("CFO_TH_LIN") * cfo_khz + self.v("CFO_TH_QUAD") * cfo_khz ** 2
        if self.v("CFO_TH_SF_SCALING"):
            s = s * 2.0 ** (sf - 12)
        return s

    def snr_mean(self, gamma_true, sf=None, bw_hz=None):
        cal = self.cal(sf, bw_hz)
        if "snr_map_x" in cal:
            return np.interp(gamma_true, cal["snr_map_x"], cal["snr_map_y"])
        return np.interp(gamma_true, self.v("SNR_MAP_X"), self.v("SNR_MAP_Y"))

    def rssi_mean(self, s_dbm, n_dbm, sf=None, bw_hz=None):
        """Mean packet RSSI (dBm, before quantization): R = c + g*10log10(S + kN), strong-signal slope above knee."""
        cal = self.cal(sf, bw_hz)
        c, g, k = cal.get("c", self.v("RSSI_C")), self.v("RSSI_G"), cal.get("k", self.v("RSSI_K"))
        knee, slope = self.v("STRONG_KNEE_DBM"), self.v("STRONG_SLOPE")
        s_c = np.minimum(s_dbm, knee)
        r = c + g * db_sum(s_c, n_dbm + 10 * np.log10(k))
        return r + np.where(s_dbm > knee, slope * (s_dbm - knee), 0.0)

    def agc_state(self, total_dbm):
        th = np.asarray(self.v("AGC_THRESHOLDS"))
        return 1 + np.searchsorted(th, total_dbm)

    # ------------------------------------------------------------------ main
    # ------------------------------------------------------------------ coding rate and payload
    def cr_gain(self, sf, cr):
        """Payload-stage threshold reduction (dB) for coding-rate index cr (1 = 4/5 ... 4 = 4/8)."""
        tab = _intkeys(self.v("CR_GAIN_DB")) if "CR_GAIN_DB" in self.t else {}
        row = _intkeys(tab.get(int(cr), {}))
        if not row:
            return 0.0
        ks = sorted(row)
        return float(np.interp(sf, ks, [row[k] for k in ks]))

    def payload_rssi_offset(self, sf, payload_bytes):
        """Packet-RSSI offset (dB) for a payload length, relative to the 48/64-byte plateau."""
        if payload_bytes is None or "PAYLOAD_RSSI_OFFSET_DB" not in self.t:
            return 0.0
        tab = {k: _intkeys(v) for k, v in _intkeys(self.v("PAYLOAD_RSSI_OFFSET_DB")).items()}
        lp = np.log(max(float(payload_bytes), 1.0))
        def at(s_):
            row = tab[s_]; ks = sorted(row)
            return float(np.interp(lp, np.log(ks), [row[k] for k in ks]))
        sfs = sorted(tab)
        return float(np.interp(sf, sfs, [at(s_) for s_ in sfs]))

    def process(self, P_in, N_ext=None, *, sf=7, bw_hz=125e3, freq_hz=868.1e6, driver="RAW",
                tx_crystal_ppm=0.0, temp_c=None, rng=None, cr=1, payload_bytes=None):
        rng = rng or np.random.default_rng()
        P_in = np.asarray(P_in, float)
        n = P_in.size
        N_ext = np.full(n, -np.inf) if N_ext is None else np.broadcast_to(np.asarray(N_ext, float), (n,))
        drv = DRIVERS[driver]

        # 1. effective noise and true SNR
        n_rx = self.noise_floor(sf, bw_hz, temp_c)
        n_eff = db_sum(np.full(n, n_rx), N_ext)
        gamma = P_in - n_eff

        # 2. driver hardware state
        u_shift = 0.0 if drv.lna_boost else self.v("LNA_BOOST_OFF_U")
        snr_shift = 0.0 if drv.lna_boost else self.v("LNA_BOOST_OFF_SNR")
        gamma_eff = gamma + snr_shift                       # boost off costs demodulation margin

        # carrier frequency offset (kHz): transmitter minus receiver crystal error
        xtal_rx = self.unit.crystal_ppm
        if temp_c is not None and self.v("XTAL_TEMP_COEF") != 0:
            xtal_rx = xtal_rx + self.v("XTAL_TEMP_COEF") * (np.asarray(temp_c, float) - self.v("T_REF")) ** 2
        cfo_khz = (tx_crystal_ppm - xtal_rx) * freq_hz / 1e9
        cfo_khz = np.broadcast_to(np.asarray(cfo_khz, float), (n,))

        # 3. joint residuals (e_U, e_V, e_sel)
        rho = self.v("RHO_SEL")
        cov = np.array([[1, 0, rho], [0, 1, rho], [rho, rho, 1.0]])
        z = rng.multivariate_normal(np.zeros(3), cov, n)
        e_u = z[:, 0] * self.v("RSSI_PKT_SD")
        e_v = z[:, 1] * self.v("SNR_PKT_SD")
        e_sel = z[:, 2]

        # 4. nested reception
        w = self.width(sf, bw_hz)
        th = self.gamma_th(sf, bw_hz) + self.cfo_threshold_shift(cfo_khz, sf)
        jit = self.v("STAGE_JITTER") * w
        margin = gamma_eff + w * e_sel
        A = margin + jit * rng.standard_normal(n) > th + self.v("STAGE_OFFSET_A")
        H = A & (margin + jit * rng.standard_normal(n) > th + self.v("STAGE_OFFSET_H"))
        C = H & (margin > th - self.cr_gain(sf, cr))       # Hamming correction acts on the payload only
        lapse = rng.random(n) < self.v("LAPSE_RATE")
        C = C & ~lapse
        if bw_hz == 125e3 and sf in drv.ldro_fail_sf:
            A[:] = False; H[:] = False; C[:] = False
        D = np.where(~A, 0, np.where(~H, 1, np.where(~C, 2, 3))).astype(int)

        # 5. packet RSSI register
        r = self.rssi_mean(P_in, n_eff, sf, bw_hz) + self.unit.rssi_offset_db \
            + self.v("CFO_RSSI_TILT") * cfo_khz + u_shift + e_u + self.payload_rssi_offset(sf, payload_bytes)
        U = np.clip(np.round(r - self.v("C_PORT_HF")), 0, 255)

        # 6. packet SNR register
        g_rep = self.snr_mean(gamma_eff, sf, bw_hz) + self.v("CFO_SNR_TILT") * cfo_khz + e_v
        V = np.clip(np.round(4 * g_rep), -128, 127)

        # 7. AGC state and idle noise register
        G = self.agc_state(db_sum(P_in, n_eff))
        idle_dbm = np.round(self.idle_mean(N_ext, sf, bw_hz, temp_c) + (u_shift if not drv.lna_boost else 0.0))

        # registers only exist for completed packets
        has = D >= 2
        U = np.where(has, U, np.nan)
        V = np.where(has, V, np.nan)
        G = np.where(D >= 1, G, np.nan)

        # 8. driver law
        rssi_rep, snr_rep = drv.law(np.nan_to_num(U), np.nan_to_num(V), freq_hz)
        rssi_rep = np.where(has, rssi_rep, np.nan)
        snr_rep = np.where(has, snr_rep, np.nan)

        return {
            "P_in": P_in, "N_eff": n_eff, "gamma_true": gamma, "cfo_khz": cfo_khz,
            "D": D, "U": U, "V": V, "G": G, "idle_rssi": idle_dbm,
            "rssi": rssi_rep, "snr": snr_rep, "driver": driver, "sf": sf, "bw_hz": bw_hz,
            "unit": self.unit.name, "silicon": "SX1276",
        }

    # ------------------------------------------------------------------ analytic helpers
    def p_decode(self, P_in, N_ext=None, *, sf=7, bw_hz=125e3, driver="RAW", cfo_khz=0.0, cr=1):
        """Probability of a valid decode (D=3), without fading."""
        n_eff = db_sum(self.noise_floor(sf, bw_hz), -np.inf if N_ext is None else N_ext)
        drv = DRIVERS[driver]
        g = np.asarray(P_in, float) - n_eff + (0.0 if drv.lna_boost else self.v("LNA_BOOST_OFF_SNR"))
        th = self.gamma_th(sf, bw_hz) + self.cfo_threshold_shift(cfo_khz, sf) - self.cr_gain(sf, cr)
        p = norm.cdf((g - th) / self.width(sf, bw_hz)) * (1 - self.v("LAPSE_RATE"))
        if bw_hz == 125e3 and sf in drv.ldro_fail_sf:
            p = np.zeros_like(p)
        return p


def _intkeys(d):
    """JSON profiles store dict keys as strings; tables here use int keys."""
    return {int(k): v for k, v in (d or {}).items()}


class SX1262Receiver(SX1276Receiver):
    """SX1262 expressed relative to SX1276 using v17 co-located offsets.
    Reception thresholds and SNR map are taken from SX1276 (ASSUMED)."""

    def process(self, P_in, N_ext=None, *, sf=7, bw_hz=125e3, freq_hz=868.1e6, driver="RADIOLIB",
                tx_crystal_ppm=0.0, temp_c=None, rng=None, cr=1, payload_bytes=None):
        base = super().process(P_in, N_ext, sf=sf, bw_hz=bw_hz, freq_hz=freq_hz, driver="RAW",
                               tx_crystal_ppm=tx_crystal_ppm, temp_c=temp_c, rng=rng, cr=cr,
                               payload_bytes=payload_bytes)
        has = base["D"] >= 2
        r1276 = np.nan_to_num(base["U"]) + self.v("C_PORT_HF")
        total = r1276 + prm.SX1262_TOTAL_OFFSET[sf]
        signal = total - prm.SX1262_PKT_MINUS_SIG[sf]
        Pq, Wq, Qq = sx1262_registers(total, signal, np.nan_to_num(base["V"]) / 4.0)
        law = law_sx1262_radiolib if driver == "RADIOLIB" else law_sx1262_raw_total
        rssi, snr = law(Pq, Wq, Qq)
        base.update({
            "U": np.where(has, Pq, np.nan), "W": np.where(has, Wq, np.nan), "V": np.where(has, Qq, np.nan),
            "rssi": np.where(has, rssi, np.nan), "snr": np.where(has, snr, np.nan),
            "driver": driver, "silicon": "SX1262",
        })
        return base


class IdealReportingReceiver(SX1276Receiver):
    """
    Ablation comparator: the same noise floor and soft reception model as SX1276Receiver, but an ideal
    reporting chain. Reported RSSI equals input power and reported SNR equals true SNR (no compression,
    no offset, no saturation). Used to isolate what the RSSI and SNR mechanisms contribute.
    """

    def rssi_mean(self, s_dbm, n_dbm, sf=None, bw_hz=None):
        return np.asarray(s_dbm, float)

    def snr_mean(self, gamma_true, sf=None, bw_hz=None):
        return np.asarray(gamma_true, float)
