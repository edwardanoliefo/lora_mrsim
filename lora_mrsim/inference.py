"""
Inference: fit propagation parameters THROUGH the receiver model.

Data: one row per attempt with location_id, distance_m, decoded flag, and for
decoded attempts the raw packet-RSSI register U (and optionally V).

Latent model
    S_ij = mu_i + u_i + z_ij,   mu_i = P0 - 10 n log10(d_i / d0)
    u_i ~ N(0, sigma_u^2)  location shadowing
    z_ij ~ N(0, sigma_z^2) packet fading (dB)

Observation model (receiver held fixed from the bench)
    decoded:  p_dec(S) * N(U - 157 ; R(S), sd_R^2)  [* N(V/4 ; gamma_rep(S), sd_V^2)]
    lost:     1 - p_dec(S)

The integral over z uses Gauss-Hermite nodes; the integral over u uses a grid.
The naive estimator (what simulators are calibrated with) is OLS of decoded
RSSI on log-distance.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm

from .receiver import SX1276Receiver


def _prep(df, d0_m):
    df = df.copy()
    df["loc"] = pd.factorize(df["location_id"])[0]
    df["x"] = -10 * np.log10(np.maximum(df["distance_m"].to_numpy(float), 1e-3) / d0_m)
    return df


def naive_fit(df, d0_m=1.0, rssi_col="rssi", decoded_col="decoded"):
    """OLS on decoded packets only: RSSI = P0 + n * x. Returns P0, n, residual SD."""
    d = _prep(df[df[decoded_col]], d0_m)
    X = np.column_stack([np.ones(len(d)), d["x"]])
    beta, *_ = np.linalg.lstsq(X, d[rssi_col].to_numpy(float), rcond=None)
    resid = d[rssi_col].to_numpy(float) - X @ beta
    # split residual into location and packet parts (one-way ANOVA moments)
    g = d.assign(r=resid).groupby("loc")["r"]
    within = g.var(ddof=1).mean()
    between = max(g.mean().var(ddof=1) - within / g.size().mean(), 0.0)
    return {"P0": beta[0], "n": beta[1], "sigma_u": np.sqrt(between), "sigma_z": np.sqrt(within),
            "sigma_total": resid.std(ddof=2), "method": "naive_ols_decoded"}


def fading_nodes(kind, scale, n_nodes):
    """Returns (nodes_db, log_weights)."""
    if kind == "gaussian":
        from numpy.polynomial.hermite_e import hermegauss
        x, w = hermegauss(n_nodes)
        return scale * x, np.log(w / w.sum())
    return _quantile_nodes(kind, scale, n_nodes), np.full(n_nodes, -np.log(n_nodes))


def _quantile_nodes(kind, scale, n_nodes):
    """Equal-weight quantile nodes (dB) for the packet-fading kernel.
    kind='gaussian': scale = sigma_z (dB).  kind='nakagami': scale = m (Rayleigh at m=1),
    unit mean linear power, so the dB mean is negative (-2.5 dB for Rayleigh)."""
    q = (np.arange(n_nodes) + 0.5) / n_nodes
    if kind == "gaussian":
        return scale * norm.ppf(q)
    if kind == "nakagami":
        from scipy.stats import gamma
        return 10 * np.log10(gamma.ppf(q, scale, scale=1.0 / scale))
    raise ValueError(kind)


def receiver_aware_fit(df, rx=None, *, sf=7, bw_hz=125e3, driver="RAW", d0_m=1.0,
                       use_snr=False, n_z=40, n_u=31, start=None, decoded_col="decoded",
                       fading="gaussian", fix=None, verbose=False):
    """Maximum likelihood of (P0, n, sigma_u, fading scale) through the SX1276 model.
    fading='gaussian' estimates sigma_z (dB); fading='nakagami' estimates m."""
    from .provenance import require
    rx = rx or SX1276Receiver()
    prov = require(df, "receiver-aware fit")
    d = _prep(df, d0_m)
    if "U_lo" not in d:
        d["U_lo"] = d["U"]; d["U_hi"] = d["U"]
    if "chain_consistent" in d:
        bad = d[decoded_col].astype(bool) & ~d["chain_consistent"].astype(bool)
        d = d[~bad]
        d["loc"] = pd.factorize(d["location_id"])[0]
    dec = d[decoded_col].to_numpy(bool)
    x_raw = d["x"].to_numpy(float)
    x_bar = x_raw.mean()
    x = x_raw - x_bar                      # centred: P_ref is power at the data's mean log-distance
    loc = d["loc"].to_numpy(int)
    L = loc.max() + 1
    C = rx.v("C_PORT_HF")
    R_lo = np.where(dec, d["U_lo"].to_numpy(float) - 0.5 + C, 0.0)     # register set -> RSSI interval
    R_hi = np.where(dec, d["U_hi"].to_numpy(float) + 0.5 + C, 0.0)
    R_obs = 0.5 * (R_lo + R_hi)
    V_obs = np.where(dec, d["V"].to_numpy(float) / 4.0, 0.0) if use_snr else None
    sd_R = rx.v("RSSI_PKT_SD")
    sd_V = np.sqrt(rx.v("SNR_PKT_SD") ** 2 + (0.25 ** 2) / 12)

    n_floor = rx.noise_floor(sf, bw_hz)
    th, w = rx.gamma_th(sf, bw_hz), rx.width(sf, bw_hz)
    lapse = rx.v("LAPSE_RATE")
    boost = 0.0 if driver in ("RAW", "DATASHEET", "ARDUINO_LORA", "RADIOLIB") else rx.v("LNA_BOOST_OFF_SNR")
    u_shift = 0.0 if boost == 0.0 else rx.v("LNA_BOOST_OFF_U")

    un = np.linspace(-4, 4, n_u)
    uw = norm.logpdf(un)
    uw = uw - logsumexp(uw)

    fixed = dict(fix or {})

    def unpack(theta):
        P_ref, n, lsu, lsz = theta
        key = "sigma_z" if fading == "gaussian" else "m"
        vals = {"P0": P_ref - n * x_bar, "P_ref": P_ref, "n": n, "sigma_u": np.exp(lsu),
                key: np.exp(lsz), "fading": fading}
        vals.update(fixed)
        return vals

    # Decoded attempts: integrate S on a local grid around the S implied by the observed RSSI.
    # The RSSI likelihood is sharp (sd ~0.5 dB), so global quadrature over fading is too coarse.
    S_tab = np.arange(-170.0, 10.0, 0.02)
    R_tab = rx.rssi_mean(S_tab, n_floor, sf, bw_hz) + u_shift
    slope_tab = np.gradient(R_tab, S_tab)
    S_star = np.interp(R_obs[dec], R_tab, S_tab)
    g_star = np.maximum(np.interp(S_star, S_tab, slope_tab), 0.05)
    half = (4.0 * sd_R + 0.5 * (R_hi[dec] - R_lo[dec])) / g_star + 0.5
    loc_grid = np.linspace(-1, 1, 41)
    S_dec = S_star[:, None] + half[:, None] * loc_grid[None, :]            # (Ad, K)
    dS = (2 * half / (len(loc_grid) - 1))[:, None]
    lw_trap = np.log(np.r_[0.5, np.ones(len(loc_grid) - 2), 0.5])[None, :]
    g_dec = S_dec - n_floor + boost
    mR = rx.rssi_mean(S_dec, n_floor, sf, bw_hz) + u_shift
    l_read = np.log(np.maximum(norm.cdf((R_hi[dec][:, None] - mR) / sd_R) - norm.cdf((R_lo[dec][:, None] - mR) / sd_R), 1e-300))
    if use_snr:
        l_read = l_read + norm.logpdf(V_obs[dec][:, None], rx.snr_mean(g_dec, sf, bw_hz), sd_V)
    l_dec_fixed = np.log(np.maximum(norm.cdf((g_dec - th) / w) * (1 - lapse), 1e-300)) + l_read \
        + np.log(dS) + lw_trap                                                # (Ad, K)
    x_dec, loc_dec = x_raw[dec], loc[dec]
    x_lost, loc_lost = x_raw[~dec], loc[~dec]

    def fading_logpdf(z, p):
        if fading == "gaussian":
            return norm.logpdf(z, 0.0, p["sigma_z"])
        from scipy.stats import gamma
        G = np.power(10.0, z / 10.0)
        return gamma.logpdf(G, p["m"], scale=1.0 / p["m"]) + np.log(G * np.log(10) / 10)

    def negll(theta):
        p = unpack(theta)
        su = p["sigma_u"]
        per_loc = np.zeros((L, n_u))
        # decoded: (Ad, Ku, K)
        mu_d = p["P0"] + p["n"] * x_dec
        zd = S_dec[:, None, :] - mu_d[:, None, None] - su * un[None, :, None]
        ld = logsumexp(l_dec_fixed[:, None, :] + fading_logpdf(zd, p), axis=2)
        np.add.at(per_loc, loc_dec, ld)
        # lost: quadrature over fading nodes
        if (~dec).any():
            zn, zw = fading_nodes(fading, p["sigma_z"] if fading == "gaussian" else p["m"], n_z)
            S = (p["P0"] + p["n"] * x_lost)[:, None, None] + su * un[None, :, None] + zn[None, None, :]
            pd_ = norm.cdf((S - n_floor + boost - th) / w) * (1 - lapse)
            ll = logsumexp(np.log(np.maximum(1 - pd_, 1e-300)) + zw[None, None, :], axis=2)
            np.add.at(per_loc, loc_lost, ll)
        return -logsumexp(per_loc + uw[None, :], axis=1).sum()

    if start is None:
        nf = naive_fit(d.assign(rssi=R_obs), d0_m, decoded_col=decoded_col) if dec.any() else None
        n_s = max(nf["n"], 1.5) if nf else 3.0
        P_ref_s = (nf["P0"] + nf["n"] * x_bar - rx.v("RSSI_C")) if nf else -110.0
        start = [P_ref_s, n_s, np.log(4.0),
                 np.log(3.0) if fading == "gaussian" else 0.0]
    else:
        start = [start[0] + start[1] * x_bar] + list(start[1:])      # user gives P0 at d0
    res = minimize(negll, start, method="L-BFGS-B",
                   bounds=[(-200, 50), (0.5, 8.0), (np.log(0.05), np.log(30)), (np.log(0.05), np.log(30))])
    res2 = minimize(negll, res.x, method="Nelder-Mead",
                    options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-5, "disp": verbose})
    res = res2 if res2.fun <= res.fun else res
    est = unpack(res.x)
    est.update({"negll": res.fun, "converged": bool(res.success), "method": "receiver_aware_ml",
                "reporting_chain": prov.get("chain"), "chain_status": prov.get("status"),
                "offset_status": prov.get("offset_status")})
    return est


def bootstrap(fit_fn, df, n_boot=100, rng=None, **kw):
    """Location-cluster bootstrap of any fit function. Returns DataFrame of estimates."""
    rng = rng or np.random.default_rng()
    locs = df["location_id"].unique()
    out = []
    for b in range(n_boot):
        pick = rng.choice(locs, len(locs), replace=True)
        parts = [df[df["location_id"] == l].assign(location_id=f"{l}_{i}") for i, l in enumerate(pick)]
        out.append(fit_fn(pd.concat(parts), **kw))
    return pd.DataFrame(out)
