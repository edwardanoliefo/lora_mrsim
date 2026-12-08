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

   Two noise floors (1.1.0). The floor fitted here is the packet-time floor: the noise that
   packet RSSI, packet SNR and decoding see. The idle register (RegRssiValue between packets)
   can see a lower floor. In run SNR_CONST (Dec 2026) the packet-time floor was about -110.5 dBm
   and the idle floor -116.4 dBm. When idle-noise samples are given (idle_noise=), their floor and
   offset are fitted separately and stored as idle_floor and idle_offset.

   Reception from noise runs (1.1.0). When the noise-free levels do not reach the sensitivity
   slope, the threshold is fitted on effective SNR, P_in - (packet-time floor + added noise),
   over all attempts, so constant-C/N and noise-step runs train reception, failures included.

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


def fit_idle_floor(idle, c_port=-157.0):
    """Fit idle-register readings: reading = offset + 10log10(10^(N_idle/10) + 10^(N_ext/10)).
    idle: DataFrame with reading_dbm (or noise_mean_code) and N_ext (-inf where RF off).
    Returns (N_idle dBm, offset dB, rms dB, n) or None when the noise levels cannot separate them."""
    d = idle.copy()
    if "reading_dbm" not in d:
        d["reading_dbm"] = pd.to_numeric(d["noise_mean_code"], errors="coerce") + c_port
    d["N_ext"] = pd.to_numeric(d["N_ext"], errors="coerce").fillna(-np.inf)
    d = d[d["reading_dbm"].notna()]
    fin = np.isfinite(d["N_ext"])
    if d.loc[fin, "N_ext"].round(1).nunique() < 3:
        return None
    y = d["reading_dbm"].to_numpy(float)
    x = d["N_ext"].to_numpy(float)

    def resid(t):
        return t[0] + db_sum(np.full(len(x), t[1]), x) - y
    fit = least_squares(resid, [-3.0, -116.0])
    return float(fit.x[1]), float(fit.x[0]), float(np.sqrt(np.mean(fit.fun ** 2))), int(len(y))


def calibrate_bench(df, *, sf=None, bw_hz=None, use_D=False, fit_noise="auto", rx=None,
                    name="bench calibration", source="bench CSV", known_thresholds=None, idle_noise=None):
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
        # noise runs: effective SNR at the packet-time floor, over every attempt (losses and CRC failures too)
        gam_all = g["P_in"].to_numpy(float) - db_sum(np.full(len(g), n_rx), g["N_ext"].to_numpy(float))
        frac_n = pd.Series(g["decoded"].to_numpy(bool)).groupby(np.round(gam_all, 1)).mean()
        in_tr_noise = int(((frac_n > 0.05) & (frac_n < 0.95)).sum())
        if in_transition < 2 and in_tr_noise >= 2 and np.isfinite(g["N_ext"]).any():
            gth, w, se_g, se_w = _probit_fit(np.round(gam_all, 1), g["decoded"].to_numpy(bool), lapse)
            cp.update(gamma_th=float(gth), w=float(w))
            rows += [
                {"config": prm.cal_key(s, b), "parameter": "gamma_th, from added-noise attempts (dB)",
                 "estimate": gth, "se": se_g, "n": len(g)},
                {"config": prm.cal_key(s, b), "parameter": "w (dB)", "estimate": w, "se": se_w, "n": len(g)},
                {"config": prm.cal_key(s, b), "parameter": "CRC failures (D=2) among attempts",
                 "estimate": float((g["D"] == 2).sum()) if "D" in g else np.nan, "se": np.nan, "n": len(g)},
            ]
        elif in_transition < 2 and known_thresholds and s in known_thresholds:
            pth = float(known_thresholds[s])
            cp["gamma_th"] = float(pth - n_rx)
            rows.append({"config": prm.cal_key(s, b), "parameter": "gamma_th from declared P_th, not fitted (dB)",
                         "estimate": pth - n_rx, "se": np.nan, "n": 0})
        elif in_transition < 2 and np.isfinite(g["N_ext"]).any() and in_tr_noise == 1:
            # one level on the slope: fit the threshold with the width held at its default
            w0 = rx.width(s, b)
            xg, dg = np.round(gam_all, 1), g["decoded"].to_numpy(bool)

            def nll1(t):
                p = np.clip(norm.cdf((xg - t) / w0) * (1 - lapse), 1e-9, 1 - 1e-9)
                return -(dg * np.log(p) + (~dg) * np.log(1 - p)).sum()
            gth = float(minimize(lambda t: nll1(t[0]), [rx.gamma_th(s, b)], method="Nelder-Mead").x[0])
            cp["gamma_th"] = gth
            rows.append({"config": prm.cal_key(s, b), "parameter": "gamma_th, one level on the slope, w fixed (dB)",
                         "estimate": gth, "se": np.nan, "n": len(g)})
        elif in_transition < 2 and np.isfinite(g["N_ext"]).any() and in_tr_noise == 0 and (frac_n >= 0.95).any():
            # no level on the slope: the default threshold must not contradict the levels that decoded
            w0 = rx.width(s, b)
            bound = float(frac_n[frac_n >= 0.95].index.min() - 1.645 * w0)
            if rx.gamma_th(s, b) > bound:
                cp["gamma_th"] = bound
                rows.append({"config": prm.cal_key(s, b),
                             "parameter": "gamma_th set to upper bound, no level on the slope (dB)",
                             "estimate": bound, "se": np.nan, "n": len(g)})
            else:
                rows.append({"config": prm.cal_key(s, b), "parameter": "threshold NOT fitted; default consistent "
                             "with the decoded levels (dB)", "estimate": rx.gamma_th(s, b), "se": np.nan, "n": len(g)})
        elif in_transition < 2 and "gamma_th" not in cp:
            rows.append({"config": prm.cal_key(s, b), "parameter": "threshold NOT fitted",
                         "estimate": np.nan, "se": np.nan, "n": int(in_transition),
                         })
        elif in_transition >= 2 and len(quiet) >= 50 and 0 < quiet["decoded"].mean() < 1:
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
                # beyond the fitted range, continue with the default map's shape joined at the last bin (1.1.0);
                # 1.0.0 held the last value, which is wrong when the run stops short of the SNR plateau
                tx, ty = np.asarray(rx.v("SNR_MAP_X"), float), np.asarray(rx.v("SNR_MAP_Y"), float)
                t_end = float(np.interp(xs[-1], tx, ty))
                above = [x for x in tx if x > xs[-1] + 0.5]
                ext_x = above if above else [xs[-1] + 30.0]
                ext_y = [ys[-1] + float(np.interp(x, tx, ty)) - t_end for x in ext_x]
                xs = [xs[0] - 30.0] + xs + list(map(float, ext_x))
                ys = [ys[0] - 30.0] + ys + ext_y
                cp.update(snr_map_x=xs, snr_map_y=ys)
                rows.append({"config": prm.cal_key(s, b), "parameter": "SNR map bins", "estimate": len(m),
                             "se": np.nan, "n": int(m["size"].sum())})
        if cp:
            cal_points[prm.cal_key(s, b)] = cp

    # ---- idle register floor (RegRssiValue between packets), one fit per bandwidth ------------------
    if idle_noise is not None and len(idle_noise):
        idn = idle_noise.copy()
        if "bw_hz" not in idn:
            idn["bw_hz"] = bw_hz if bw_hz is not None else 125e3
        for b_, gi in idn.groupby(pd.to_numeric(idn["bw_hz"], errors="coerce")):
            res = fit_idle_floor(gi, cport)
            if res is None:
                rows.append({"config": f"BW{int(b_)}", "parameter": "idle floor NOT fitted (fewer than 3 noise levels)",
                             "estimate": np.nan, "se": np.nan, "n": len(gi)})
                continue
            n_idle, off, rms, n_ = res
            rows += [{"config": f"BW{int(b_)}", "parameter": "idle floor (dBm)", "estimate": n_idle, "se": np.nan, "n": n_},
                     {"config": f"BW{int(b_)}", "parameter": "idle register offset (dB)", "estimate": off, "se": np.nan, "n": n_},
                     {"config": f"BW{int(b_)}", "parameter": "idle fit rms (dB)", "estimate": rms, "se": np.nan, "n": n_}]
            for key_, cp_ in cal_points.items():
                if int(key_.split("_BW")[1]) == int(round(b_)):
                    cp_.update(idle_floor=n_idle, idle_offset=off)
                    if "noise_floor" in cp_:
                        rows.append({"config": key_, "parameter": "packet-time floor minus idle floor (dB)",
                                     "estimate": cp_["noise_floor"] - n_idle, "se": np.nan, "n": n_})

    profile = {"name": name, "source": source, "tag": "FIT_user", "cal_points": cal_points, "overrides": {},
               "provenance": cert.to_dict()}
    return profile, pd.DataFrame(rows)
