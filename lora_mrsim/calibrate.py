"""
Training from real data.

1. Bench calibration (conducted sweeps, known input power):
   fits, per (SF, BW), the RSSI law constants c and k, the reception threshold
   gamma_th and width w, the reported-SNR map, and packet scatter. Output is a
   profile (see profiles.py) that the simulator loads.

   Input CSV, one row per attempt:
     P_in       set input power at the antenna port (dBm)            required
     decoded    1/0, or D (0-3) with use_D=True                       required
     U          raw packet-RSSI register (or rssi_raw = U - 157)      required for RSSI fit
     V          raw packet-SNR register, int8 quarter-dB (or snr_raw) optional
     N_ext      added in-band noise at the port (dBm), if a noise sweep optional
     sf, bw_hz  configuration                                         required (or given)

   Identifiability: a level sweep alone fixes c and the product k*N, not k and N
   separately. N comes from the profile default unless a noise sweep is present.

2. Field training: receiver-aware fit of propagation (P0, n, shadowing, fading)
   with the receiver held at the bench calibration. See inference.py / scoring.py.
"""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from scipy.stats import norm

from . import params as prm
from .receiver import SX1276Receiver, db_sum


def _probit_fit(x, dec, lapse):
    def nll(t):
        p = np.clip(norm.cdf((x - t[0]) / np.exp(t[1])) * (1 - lapse), 1e-9, 1 - 1e-9)
        return -(dec * np.log(p) + (~dec) * np.log(1 - p)).sum()
    trans = x[np.argmin(np.abs(pd.Series(dec.astype(float)).groupby(x).transform("mean") - 0.5))]
    r = minimize(nll, [trans, 0.0], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-6})
    # numerical SE
    h = 1e-3
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            e_i, e_j = np.eye(2)[i] * h, np.eye(2)[j] * h
            H[i, j] = (nll(r.x + e_i + e_j) - nll(r.x + e_i - e_j) - nll(r.x - e_i + e_j) + nll(r.x - e_i - e_j)) / (4 * h * h)
    try:
        cov = np.linalg.inv(H)
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se = [np.nan, np.nan]
    return r.x[0], np.exp(r.x[1]), se[0], np.exp(r.x[1]) * se[1]


def normalise_columns(df, use_D=False):
    d = df.copy()
    if "U" not in d and "rssi_raw" in d:
        d["U"] = d["rssi_raw"] - prm.SX1276["C_PORT_HF"].value
    if "V" not in d and "snr_raw" in d:
        d["V"] = np.round(4 * d["snr_raw"])
    if use_D or ("decoded" not in d and "D" in d):
        d["decoded"] = d["D"].astype(int) == 3
    d["decoded"] = d["decoded"].astype(bool)
    if "N_ext" not in d:
        d["N_ext"] = -np.inf
    d["N_ext"] = d["N_ext"].fillna(-np.inf)
    return d


def calibrate_bench(df, *, sf=None, bw_hz=None, use_D=False, fit_noise="auto", rx=None,
                    name="bench calibration", source="bench CSV", known_thresholds=None):
    """Returns (profile dict, report DataFrame)."""
    from .provenance import verify_raw_registers, ProvenanceError
    rx = rx or SX1276Receiver()
    d = normalise_columns(df, use_D)
    cert = verify_raw_registers(d, "U", "V" if "V" in d else None)
    if not cert.trainable:
        raise ProvenanceError("Bench calibration refused: " + " ".join(cert.messages)
                              + " Bench calibration needs raw registers logged by your own firmware.")
    if sf is not None:
        d["sf"] = sf
    if bw_hz is not None:
        d["bw_hz"] = bw_hz
    cport = rx.v("C_PORT_HF")
    knee = rx.v("STRONG_KNEE_DBM")
    lapse = rx.v("LAPSE_RATE")
    cal_points, rows = {}, []

    for (s, b), g in d.groupby(["sf", "bw_hz"]):
        s, b = int(s), float(b)
        cp = {}
        n_default = rx.noise_floor(s, b)
        noise_sweep = np.isfinite(g["N_ext"]).sum() > 0 and g.loc[np.isfinite(g["N_ext"]), "N_ext"].nunique() > 2
        do_noise = noise_sweep if fit_noise == "auto" else bool(fit_noise)
        # Without a noise sweep, anchor the receiver noise floor on the SNR register: below about
        # -2 dB reported SNR tracks true in-channel SNR with unit slope, so N = P_in - SNR.
        if not do_noise and "V" in g and fit_noise in ("auto", "snr"):
            q = g[g["decoded"] & g["V"].notna() & ~np.isfinite(g["N_ext"])]
            snr = q["V"].to_numpy(float) / 4.0
            sel = (snr <= 1.0) & (snr >= -22.0)
            if sel.sum() >= 30:
                xs, ys = np.asarray(rx.v("SNR_MAP_X"), float), np.asarray(rx.v("SNR_MAP_Y"), float)
                g_true = np.interp(snr[sel], ys[:-1], xs[:-1])      # undo the (small) compression near 0 dB
                est = q["P_in"].to_numpy(float)[sel] - g_true
                n_default = float(np.median(est))
                cp["noise_floor"] = n_default
                rows.append({"config": prm.cal_key(s, b), "parameter": "noise floor, SNR anchor (dBm)",
                             "estimate": n_default, "se": float(1.2533 * est.std(ddof=1) / np.sqrt(sel.sum())),
                             "n": int(sel.sum())})

        # ---- RSSI law -----------------------------------------------------------
        dec = g[g["decoded"] & g["U"].notna() & (g["P_in"] <= knee)]
        if len(dec) >= 20 and dec["P_in"].nunique() >= 3:
            P = dec["P_in"].to_numpy(float)
            Next = dec["N_ext"].to_numpy(float)
            R = dec["U"].to_numpy(float) + cport

            def resid(t):
                c, logk = t[0], t[1]
                n_rx = t[2] if do_noise else n_default
                neff = db_sum(np.full(len(P), n_rx), Next)
                return c + db_sum(P, neff + logk) - R
            x0 = [rx.v("RSSI_C"), 10 * np.log10(rx.v("RSSI_K"))] + ([n_default] if do_noise else [])
            fit = least_squares(resid, x0)
            J = fit.jac
            dof = max(len(R) - len(x0), 1)
            s2 = (fit.fun ** 2).sum() / dof
            try:
                cov = np.linalg.inv(J.T @ J) * s2
                se = np.sqrt(np.diag(cov))
            except np.linalg.LinAlgError:
                se = np.full(len(x0), np.nan)
            c_hat, k_hat = fit.x[0], 10 ** (fit.x[1] / 10)
            cp.update(c=float(c_hat), k=float(k_hat))
            if do_noise:
                cp["noise_floor"] = float(fit.x[2])
            within = dec.assign(R=R).groupby("P_in")["R"].std(ddof=1).dropna()
            pkt_sd = float(np.sqrt(max((within ** 2).mean() - 1 / 12, 0.0))) if len(within) else np.nan
            rows += [
                {"config": prm.cal_key(s, b), "parameter": "c (dB)", "estimate": c_hat, "se": se[0], "n": len(R)},
                {"config": prm.cal_key(s, b), "parameter": "k", "estimate": k_hat, "se": k_hat * np.log(10) / 10 * se[1], "n": len(R)},
                {"config": prm.cal_key(s, b), "parameter": "RSSI rms residual (dB)", "estimate": float(np.sqrt(s2)), "se": np.nan, "n": len(R)},
                {"config": prm.cal_key(s, b), "parameter": "RSSI packet SD (dB)", "estimate": pkt_sd, "se": np.nan, "n": len(R)},
            ]
            if do_noise:
                rows.append({"config": prm.cal_key(s, b), "parameter": "noise floor (dBm)", "estimate": fit.x[2],
                             "se": se[2], "n": len(R)})
            elif "noise_floor" not in cp:
                rows.append({"config": prm.cal_key(s, b), "parameter": "noise floor (dBm, fixed at default)",
                             "estimate": n_default, "se": np.nan, "n": 0})
        n_rx = cp.get("noise_floor", n_default)

        # ---- reception threshold --------------------------------------------------
        quiet = g[~np.isfinite(g["N_ext"])]
        frac = quiet.groupby("P_in")["decoded"].mean()
        in_transition = int(((frac > 0.05) & (frac < 0.95)).sum())
        if in_transition < 2 and known_thresholds and s in known_thresholds:
            pth = float(known_thresholds[s])
            cp["gamma_th"] = float(pth - n_rx)
            rows.append({"config": prm.cal_key(s, b), "parameter": "gamma_th from declared P_th, not fitted (dB)",
                         "estimate": pth - n_rx, "se": np.nan, "n": 0})
        elif in_transition < 2:
            rows.append({"config": prm.cal_key(s, b), "parameter": "threshold NOT fitted",
                         "estimate": np.nan, "se": np.nan, "n": int(in_transition),
                         })
        elif len(quiet) >= 50 and 0 < quiet["decoded"].mean() < 1:
            pth, w, se_p, se_w = _probit_fit(quiet["P_in"].to_numpy(float), quiet["decoded"].to_numpy(bool), lapse)
            cp.update(gamma_th=float(pth - n_rx), w=float(w))
            rows += [
                {"config": prm.cal_key(s, b), "parameter": "P_th (dBm)", "estimate": pth, "se": se_p, "n": len(quiet)},
                {"config": prm.cal_key(s, b), "parameter": "w (dB)", "estimate": w, "se": se_w, "n": len(quiet)},
                {"config": prm.cal_key(s, b), "parameter": "gamma_th (dB)", "estimate": pth - n_rx, "se": se_p, "n": len(quiet)},
            ]

        # ---- reported-SNR map --------------------------------------------------------
        if "V" in g and g["V"].notna().sum() >= 30:
            dv = g[g["decoded"] & g["V"].notna()]
            neff = db_sum(np.full(len(dv), n_rx), dv["N_ext"].to_numpy(float))
            gt = dv["P_in"].to_numpy(float) - neff
            gb = np.round(gt)
            m = pd.DataFrame({"x": gb, "y": dv["V"].to_numpy(float) / 4}).groupby("x")["y"].agg(["mean", "size"])
            m = m[m["size"] >= 5]
            if len(m) >= 3:
                xs = list(m.index.astype(float)); ys = list(m["mean"].astype(float))
                xs = [xs[0] - 30.0] + xs + [xs[-1] + 30.0]
                ys = [ys[0] - 30.0] + ys + [ys[-1]]
                cp.update(snr_map_x=xs, snr_map_y=ys)
                rows.append({"config": prm.cal_key(s, b), "parameter": "SNR map bins", "estimate": len(m),
                             "se": np.nan, "n": int(m["size"].sum())})
        if cp:
            cal_points[prm.cal_key(s, b)] = cp

    profile = {"name": name, "source": source, "tag": "FIT_user", "cal_points": cal_points, "overrides": {},
               "provenance": cert.to_dict()}
    return profile, pd.DataFrame(rows)
