"""
Predictive validation: metrology-aware pipeline vs conventional-simulator pipeline.

Both pipelines are calibrated on the same training locations and predict the
same held-out locations. Scores are computed on what the receiver reported.
"""

import numpy as np
import pandas as pd

from .baseline import TABLES
from .inference import naive_fit, receiver_aware_fit
from .receiver import SX1276Receiver


def crps_sample(samples, y):
    """CRPS of observation(s) y against an ensemble (energy form)."""
    s = np.sort(np.asarray(samples, float))
    s = s[np.isfinite(s)]
    if s.size == 0:
        return np.nan
    m = s.size
    term2 = (2 * np.arange(1, m + 1) - m - 1) @ s / (m * m)       # 0.5 E|X-X'|
    y = np.atleast_1d(np.asarray(y, float))
    term1 = np.abs(s[None, :] - y[:, None]).mean(axis=1)
    return float(np.mean(term1 - term2))


def _binom_logpmf(k, m, p):
    from scipy.stats import binom
    return binom.logpmf(k, m, np.clip(p, 1e-6, 1 - 1e-6))


def _draw_fading(est, n, rng):
    if est.get("fading", "gaussian") == "nakagami":
        m = est["m"]
        return 10 * np.log10(np.maximum(rng.gamma(m, 1.0 / m, n), 1e-12))
    return rng.normal(0, est["sigma_z"], n)


def _simulate(est, distances, attempts, rng, *, rx, sf, bw_hz, driver, freq_hz, d0_m, n_rep, to_archive, offsets):
    """Per location: dict with delivery-fraction samples, archived RSSI and SNR samples, fate probabilities."""
    out = []
    for d, m, off in zip(distances, attempts, offsets):
        mu = est["P0"] - 10 * est["n"] * np.log10(max(d, 1e-3) / d0_m)
        u = rng.normal(0, est["sigma_u"], n_rep)
        S = mu + np.repeat(u, m) + _draw_fading(est, n_rep * m, rng)
        o = rx.process(S, None, sf=sf, bw_hz=bw_hz, freq_hz=freq_hz, driver=driver, rng=rng)
        ok = o["D"] == 3
        if to_archive is not None:
            r, g = to_archive(o["U"][ok], o["V"][ok], off)
        else:
            r, g = o["rssi"][ok], o["snr"][ok]
        out.append({"frac": ok.reshape(n_rep, m).mean(axis=1), "rssi": r, "snr": g,
                    "p_fate": np.array([np.mean(o["D"] == k) for k in range(4)])})
    return out


def predict_metrology(est, distances, attempts, rng, *, sf, bw_hz, driver, freq_hz, d0_m, n_rep=200, rx=None,
                      to_archive=None, offsets=None):
    """Mechanism-resolved receiver; outputs mapped to the archive's reporting stage when to_archive is given."""
    rx = rx or SX1276Receiver()
    offsets = offsets if offsets is not None else [None] * len(distances)
    return _simulate(est, distances, attempts, rng, rx=rx, sf=sf, bw_hz=bw_hz, driver=driver, freq_hz=freq_hz,
                     d0_m=d0_m, n_rep=n_rep, to_archive=to_archive, offsets=offsets)


def predict_conventional(est, distances, attempts, rng, *, sf, bw_hz, d0_m, table, n_rep=200, nf_db=6.0):
    """Conventional simulator: path loss fitted on reported RSSI, RSSI = input power, hard sensitivity threshold,
    SNR from a thermal noise floor."""
    sens = TABLES[table][sf] + 10 * np.log10(bw_hz / 125e3)
    n_th = -174 + 10 * np.log10(bw_hz) + nf_db
    out = []
    for d, m in zip(distances, attempts):
        mu = est["P0"] - 10 * est["n"] * np.log10(max(d, 1e-3) / d0_m)
        u = rng.normal(0, est["sigma_u"], n_rep)
        S = mu + np.repeat(u, m) + rng.normal(0, est["sigma_z"], n_rep * m)
        dec = S >= sens
        out.append({"frac": dec.reshape(n_rep, m).mean(axis=1), "rssi": S[dec], "snr": S[dec] - n_th,
                    "p_fate": np.array([1 - dec.mean(), 0.0, 0.0, dec.mean()])})
    return out


def _interval_scores(samples, y):
    if not (y.size and samples.size):
        return np.nan, np.nan, np.nan
    lo, hi = np.percentile(samples, [5, 95])
    return crps_sample(samples, y), float(y.mean() - samples.mean()), float(np.mean((y >= lo) & (y <= hi)))


def validate(df, *, split="distance", train_fraction=0.5, sf=7, bw_hz=125e3, driver="RAW",
             freq_hz=868.1e6, d0_m=1.0, table="SX1276_DATASHEET", n_rep=200, rng=None,
             rssi_col="rssi", snr_col=None, fate_col=None, decoded_col="decoded", rx=None, use_snr=False,
             fading="gaussian"):
    """
    Fit three pipelines on training locations and score held-out locations.

    metrology_aware   mechanism-resolved receiver; predictions replayed through the certified reporting chain
                      (including any downstream affine stage and rounding), so they are scored against the
                      archive at the stage where the archive stores them.
    ideal_reporting   ablation: same input-power model and same soft reception as the receiver, but reported
                      RSSI = input power and reported SNR = true SNR. Isolates the RSSI/SNR mechanisms.
    conventional      path loss fitted on decoded RSSI, RSSI = input power, hard sensitivity threshold.

    Scores: delivery (Brier, binomial log score), RSSI and SNR (CRPS, bias, 90 % interval coverage), and,
    if fate_col holds D in {0,1,2,3} for every attempt, the multi-category Brier score of packet fate.
    split = "distance": nearest train_fraction of locations train, the rest test; "random": random split.
    Returns (summary DataFrame, per-location DataFrame, fitted estimates dict).
    """
    from .provenance import require, forward_archive
    from .receiver import IdealReportingReceiver
    prov = require(df, "validation")
    rng = rng or np.random.default_rng(0)
    rx = rx or SX1276Receiver()
    rx_ideal = IdealReportingReceiver(table=rx.t, unit=rx.unit) if hasattr(rx, "unit") else IdealReportingReceiver()
    to_arch = lambda U, V, off: forward_archive(prov, U, V, off)

    locs = df.groupby("location_id")["distance_m"].first().sort_values()
    n_tr = int(round(train_fraction * len(locs)))
    train_ids = set(locs.index[:n_tr]) if split == "distance" else set(rng.choice(locs.index, n_tr, replace=False))
    tr = df[df["location_id"].isin(train_ids)]
    te = df[~df["location_id"].isin(train_ids)]

    est_m = receiver_aware_fit(tr, rx, sf=sf, bw_hz=bw_hz, driver=driver, d0_m=d0_m,
                               decoded_col=decoded_col, use_snr=use_snr, fading=fading)
    tr_i = tr.copy()
    tr_i["U_lo"] = tr_i["U_hi"] = tr_i[rssi_col] + 157.0         # ideal reporting: archive value is input power
    tr_i["n_U"] = 1.0
    est_i = receiver_aware_fit(tr_i, rx_ideal, sf=sf, bw_hz=bw_hz, driver="RAW", d0_m=d0_m,
                               decoded_col=decoded_col, use_snr=False, fading=fading)
    est_c = naive_fit(tr, d0_m, rssi_col=rssi_col, decoded_col=decoded_col)

    g = te.groupby("location_id")
    dist = g["distance_m"].first().to_numpy()
    att = g.size().to_numpy()
    k_obs = g[decoded_col].sum().to_numpy()
    offs = [float(np.nanmedian(x)) if np.isfinite(x).any() else None
            for x in (g["offset_a"].apply(lambda v: v.to_numpy(float)) if "offset_a" in te else [np.array([np.nan])] * len(att))]
    common = dict(sf=sf, bw_hz=bw_hz, freq_hz=freq_hz, d0_m=d0_m, n_rep=n_rep)
    preds = {
        "metrology_aware": predict_metrology(est_m, dist, att, rng, driver=driver, rx=rx, to_archive=to_arch,
                                             offsets=offs, **common),
        "ideal_reporting": _simulate(est_i, dist, att, rng, rx=rx_ideal, driver="RAW", to_archive=None,
                                     offsets=offs, **common),
        "conventional": predict_conventional(est_c, dist, att, rng, sf=sf, bw_hz=bw_hz, d0_m=d0_m, table=table,
                                             n_rep=n_rep),
    }
    have_fate = fate_col is not None and fate_col in te and te[fate_col].notna().all()

    rows = []
    for i, (lid, grp) in enumerate(g):
        dec = grp[decoded_col].astype(bool)
        y_r = grp.loc[dec, rssi_col].to_numpy(float)
        y_s = grp.loc[dec, snr_col].to_numpy(float) if (snr_col and snr_col in grp) else np.array([])
        y_s = y_s[np.isfinite(y_s)]
        frac = k_obs[i] / att[i]
        for name, plist in preds.items():
            pr = plist[i]
            p_hat = pr["frac"].mean()
            r_crps, r_bias, r_cov = _interval_scores(np.asarray(pr["rssi"], float), y_r)
            s_crps, s_bias, s_cov = _interval_scores(np.asarray(pr["snr"], float), y_s)
            row = {"location_id": lid, "distance_m": dist[i], "attempts": att[i], "decoded": k_obs[i],
                   "pipeline": name, "p_pred": p_hat, "p_obs": frac, "brier": (p_hat - frac) ** 2,
                   "delivery_logscore": float(np.log(np.mean(np.exp(_binom_logpmf(k_obs[i], att[i], pr["frac"]))) + 1e-300)),
                   "rssi_crps": r_crps, "rssi_bias": r_bias, "rssi_pi90": r_cov,
                   "snr_crps": s_crps, "snr_bias": s_bias, "snr_pi90": s_cov}
            if have_fate:
                obs = np.eye(4)[grp[fate_col].astype(int).clip(0, 3).to_numpy()]
                row["fate_brier"] = float(np.mean(((obs - pr["p_fate"][None, :]) ** 2).sum(axis=1)))
            rows.append(row)
    per = pd.DataFrame(rows)
    agg = {c: (c, "mean") for c in ["brier", "delivery_logscore", "rssi_crps", "rssi_bias", "rssi_pi90",
                                    "snr_crps", "snr_bias", "snr_pi90"] + (["fate_brier"] if have_fate else [])}
    summ = per.groupby("pipeline").agg(locations=("location_id", "nunique"), **agg).reset_index()
    summ.attrs["scored_at"] = f"archive stage of chain {prov.get('chain')} (a={prov.get('affine_a')}, b={prov.get('affine_b')})"
    return summ, per, {"metrology_aware": est_m, "ideal_reporting": est_i, "conventional": est_c}


def _fit_clipped(x, y):
    """y = clip(a + b x, lo, hi): log-distance with the receiver's reporting floor and ceiling fitted."""
    from scipy.optimize import minimize
    b0, a0 = np.polyfit(x, y, 1)
    lo0, hi0 = float(np.min(y)), float(np.max(y))

    def loss(p):
        return float(np.mean((np.clip(p[0] + p[1] * x, min(p[2], p[3]), max(p[2], p[3])) - y) ** 2))
    best = None
    for start in ([a0, b0, lo0, hi0], [a0, b0, lo0 - 5, hi0 + 5], [a0, 2 * b0, lo0, hi0]):
        r = minimize(loss, start, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-6})
        if best is None or r.fun < best.fun:
            best = r
    a, b, lo, hi = best.x
    return float(a), float(b), float(min(lo, hi)), float(max(lo, hi))


def split_locations(df, *, train_fraction=0.5, split="distance", seed=7):
    """Training locations: the nearest share of locations (by median distance) or a random share; all slots of a
    location stay on one side. At least two training locations and one held out."""
    locs = df.groupby("location_id").distance_m.median().sort_values()
    order = locs.index.to_numpy()
    if len(order) < 3:
        raise ValueError(f"{len(order)} locations; at least 3 are needed (2 to train, 1 to test).")
    if split == "random":
        order = np.random.default_rng(seed).permutation(order)
    count = min(len(order) - 1, max(2, int(np.ceil(len(order) * train_fraction))))
    while count < len(order) - 1 and df[df.location_id.isin(order[:count])].distance_m.nunique() < 2:
        count += 1
    return set(order[:count])


def validate_completion(df, *, train_fraction=0.5, split="distance", seed=7, train_locations=None):
    """
    Exchange completion for request-reply files: every scheduled slot counts, zero-reply locations included.
    Fits P(complete) = 1 / (1 + exp(-(a + b log10 d))) on the training locations and scores held-out slots
    against the training mean. Returns (summary, per-location table).
    """
    from scipy.optimize import minimize
    d = df[["location_id", "distance_m", "decoded"]].copy()
    d["y"] = d["decoded"].astype(bool).astype(float)
    d = d[np.isfinite(pd.to_numeric(d.distance_m, errors="coerce")) & (d.distance_m > 0)]
    tr_locs = train_locations if train_locations is not None else split_locations(
        d, train_fraction=train_fraction, split=split, seed=seed)
    tr, te = d[d.location_id.isin(tr_locs)], d[~d.location_id.isin(tr_locs)].copy()
    if te.empty or tr.y.nunique() < 2 and tr.y.mean() in (0.0, 1.0) and len(tr) < 5:
        raise ValueError("Not enough slots to fit and test completion.")
    x_tr, x_te = np.log10(tr.distance_m.to_numpy()), np.log10(te.distance_m.to_numpy())

    def nll(p):
        z = np.clip(p[0] + p[1] * x_tr, -30, 30)
        return float(np.sum(np.logaddexp(0, -z) * tr.y + np.logaddexp(0, z) * (1 - tr.y)))
    res = minimize(nll, [3.0, -1.0], method="Nelder-Mead", options={"maxiter": 4000})
    a, b = res.x
    te["p_distance"] = 1 / (1 + np.exp(-np.clip(a + b * x_te, -30, 30)))
    te["p_mean"] = float(np.clip(tr.y.mean(), 1e-3, 1 - 1e-3))
    rows = []
    for m in ("mean", "distance"):
        pp = np.clip(te[f"p_{m}"].to_numpy(), 1e-3, 1 - 1e-3)
        y = te.y.to_numpy()
        rows.append({"model": m, "train_slots": len(tr), "train_locations": tr.location_id.nunique(),
                     "test_slots": len(te), "test_locations": te.location_id.nunique(),
                     "test_locations_with_no_completion": int((te.groupby("location_id").y.sum() == 0).sum()),
                     "Brier": float(np.mean((pp - y) ** 2)),
                     "log score (mean log-likelihood)": float(np.mean(y * np.log(pp) + (1 - y) * np.log(1 - pp))),
                     "observed completion (test)": float(y.mean()), "predicted completion (test)": float(pp.mean())})
    summ = pd.DataFrame(rows)
    summ.attrs["fit"] = {"a": float(a), "b_per_decade": float(b)}
    per = te.groupby("location_id").agg(distance_m=("distance_m", "median"), slots=("y", "size"),
                                        observed=("y", "mean"), predicted=("p_distance", "mean")).reset_index()
    return summ, per


def validate_reported_values(df, *, train_fraction=0.5, split="distance", seed=7, min_packets_identical=5,
                             train_locations=None):
    """
    Describe archived RSSI and SNR of received packets: how well distance predicts them at held-out locations.

    Nothing here is a receiver model and nothing is trained in the simulator. Three predictors are fitted on
    the training locations of each radio configuration and scored on the held-out locations:
      mean          the training mean
      distance      log-distance line, a + b log10(d)
      floor_aware   the same line clipped at a fitted lower and upper reporting limit (the receiver floor
                    and SNR saturation). Where it beats 'distance' at held-out range, the archive is limited
                    by the receiver, not by propagation.
    Locations are split by location_id only. Configurations (sf, bw_hz, freq_hz columns when present) are
    fitted separately.
    """
    values = [col for col in ("rssi", "snr") if col in df]
    if not values or not 0 < train_fraction < 1 or split not in ("distance", "random"):
        raise ValueError("Select a reported value, a valid split, and a training fraction between zero and one.")
    cfg_cols = [c for c in ("sf", "bw_hz", "freq_hz") if c in df]
    keep_cols = ["location_id", "distance_m", *values, *cfg_cols, *[c for c in ("order",) if c in df]]
    d = df[keep_cols].copy()
    d[["distance_m", *values]] = d[["distance_m", *values]].apply(pd.to_numeric, errors="coerce")
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["location_id", "distance_m"])
    d = d[(d.distance_m > 0) & d[values].notna().any(axis=1)]
    notes = []
    if "order" in d:
        n0 = len(d)
        d = d.drop_duplicates(subset=["location_id", "order", *values])
        if len(d) < n0:
            notes.append(f"{n0 - len(d)} duplicate records (same location, order and values) removed")
    # identical ordered records at different locations: report, never merge
    seqs = {}
    for loc, rows in d.groupby("location_id", sort=False):
        if len(rows) >= min_packets_identical:
            seqs.setdefault(tuple(rows[values].round(3).itertuples(index=False, name=None)), []).append(loc)
    same = [locs for locs in seqs.values() if len(locs) > 1]
    if same:
        notes.append(f"{sum(map(len, same))} locations in {len(same)} sets carry identical ordered records "
                     f"(>= {min_packets_identical} packets each); check for duplicated files. They are not merged.")
    summary, tests = [], []
    groups_by = cfg_cols if cfg_cols else None
    parts = d.groupby(cfg_cols) if groups_by else [((), d)]
    for key, part in parts:
        key = key if isinstance(key, tuple) else (key,)
        cfg = dict(zip(cfg_cols, key))
        label = (f"SF{int(cfg['sf'])} " if "sf" in cfg else "") + (f"{cfg['bw_hz'] / 1e3:g} kHz" if "bw_hz" in cfg else "")
        label = label.strip() or "all rows"
        if train_locations is not None:
            tl = set(train_locations)
        else:
            try:
                tl = split_locations(part, train_fraction=train_fraction, split=split, seed=seed)
            except ValueError as e:
                notes.append(f"{label}: {e} Skipped.")
                continue
        train = part[part.location_id.isin(tl)]
        test = part[~part.location_id.isin(tl)].copy()
        if test.empty or train.empty:
            notes.append(f"{label}: no locations on one side of the split. Skipped.")
            continue
        if train.distance_m.nunique() < 2:
            notes.append(f"{label}: the training locations hold fewer than two distinct distances. Skipped.")
            continue
        test["config"] = label
        for value in values:
            obs = train.dropna(subset=[value])
            y_test = test[value].notna()
            if obs.distance_m.nunique() < 2 or not y_test.any():
                continue
            x_tr, x_te = np.log10(obs.distance_m.to_numpy()), np.log10(test.distance_m.to_numpy())
            b, a = np.polyfit(x_tr, obs[value], 1)
            models = ["mean", "distance"]
            test[f"{value}_distance_prediction"] = a + b * x_te
            test[f"{value}_mean_prediction"] = obs[value].mean()
            at_floor, lo = 0.0, np.nan
            if obs.distance_m.nunique() >= 4:
                ca, cb, lo, hi = _fit_clipped(x_tr, obs[value].to_numpy(float))
                test[f"{value}_floor_aware_prediction"] = np.clip(ca + cb * x_te, lo, hi)
                at_floor = float(np.mean((ca + cb * x_te[y_test.to_numpy()]) <= lo))
                models.append("floor_aware")
            else:
                notes.append(f"{label} {value.upper()}: fewer than four training distances; floor_aware not fitted.")
            for model in models:
                err = test.loc[y_test, f"{value}_{model}_prediction"] - test.loc[y_test, value]
                row = {"config": label, "value": value.upper(), "model": model, "train_rows": len(obs),
                       "train_locations": obs.location_id.nunique(), "test_rows": len(err),
                       "test_locations": test.loc[y_test, "location_id"].nunique(),
                       "MAE (dB)": err.abs().mean(), "RMSE (dB)": np.sqrt(err.pow(2).mean()),
                       "bias (prediction minus observation, dB)": err.mean()}
                if model == "floor_aware":
                    row["fitted floor (dB/dBm)"] = lo
                    row["held-out rows at floor"] = at_floor
                summary.append(row)
            if at_floor >= 0.2:
                notes.append(f"{label} {value.upper()}: {at_floor:.0%} of held-out packets are predicted at the fitted "
                             f"floor ({lo:.1f}). Reported values flatten with distance: a receiver limit, not propagation.")
        tests.append(test)
    if not summary:
        raise ValueError("No configuration has three locations with two training distances and held-out values. "
                         + " ".join(notes))
    out = pd.DataFrame(summary)
    out.attrs["notes"] = notes
    return out, pd.concat(tests, ignore_index=True)
