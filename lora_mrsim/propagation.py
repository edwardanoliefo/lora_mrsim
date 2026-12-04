"""
Propagation front end.

Produces desired-signal power at the receiver antenna port, P_in (dBm), and
external in-band noise-plus-interference, N_ext (dBm), for every attempt.
Any propagation model can be plugged in: pass a callable path_loss(d_m) -> dB.

Nothing here knows about the receiver. That separation is the point.
"""

import numpy as np


# ----------------------------------------------------------------------------- path loss
def log_distance(p0_db=None, d0_m=1.0, n=2.7, pl0_db=None):
    """Return path_loss(d) for a log-distance model.
    Give either pl0_db (loss at d0) or p0_db is ignored here (use tx power instead)."""
    pl0 = 40.0 if pl0_db is None else pl0_db

    def path_loss(d):
        d = np.maximum(np.asarray(d, float), d0_m)
        return pl0 + 10.0 * n * np.log10(d / d0_m)
    path_loss.description = f"log-distance (PL0={pl0} dB at d0={d0_m} m, n={n})"
    return path_loss


def free_space(f_hz=868e6):
    def path_loss(d):
        d = np.maximum(np.asarray(d, float), 1.0)
        return 20 * np.log10(d) + 20 * np.log10(f_hz) - 147.55
    path_loss.description = f"free space ({f_hz/1e6:.1f} MHz)"
    return path_loss


def okumura_hata(f_hz=868e6, hb_m=30.0, hm_m=1.5, environment="urban_small"):
    """Okumura-Hata for 150-1500 MHz, d in km domain 1-20 km (extrapolated outside)."""
    f = f_hz / 1e6
    if environment == "urban_large":
        a_hm = 3.2 * (np.log10(11.75 * hm_m)) ** 2 - 4.97
    else:
        a_hm = (1.1 * np.log10(f) - 0.7) * hm_m - (1.56 * np.log10(f) - 0.8)

    def path_loss(d):
        dk = np.maximum(np.asarray(d, float), 1.0) / 1000.0
        dk = np.maximum(dk, 0.02)
        pl = 69.55 + 26.16 * np.log10(f) - 13.82 * np.log10(hb_m) - a_hm + \
            (44.9 - 6.55 * np.log10(hb_m)) * np.log10(dk)
        if environment == "suburban":
            pl = pl - 2 * (np.log10(f / 28)) ** 2 - 5.4
        elif environment == "rural":
            pl = pl - 4.78 * (np.log10(f)) ** 2 + 18.33 * np.log10(f) - 40.94
        return pl
    path_loss.description = f"Okumura-Hata {environment} ({f:.0f} MHz, hb={hb_m} m, hm={hm_m} m)"
    return path_loss


# ----------------------------------------------------------------------------- shadowing
def correlated_shadowing(xy, sigma_db, corr_dist_m, rng):
    """Gudmundson exponential correlation. xy: (N,2) metres. Returns (N,) dB."""
    xy = np.asarray(xy, float)
    n = len(xy)
    if sigma_db <= 0 or n == 0:
        return np.zeros(n)
    if corr_dist_m <= 0 or n > 4000:
        return rng.normal(0, sigma_db, n)
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    c = np.exp(-d / corr_dist_m) + 1e-9 * np.eye(n)
    L = np.linalg.cholesky(c)
    return sigma_db * (L @ rng.standard_normal(n))


# ----------------------------------------------------------------------------- fading
def small_scale_fading(n, kind, rng, m=1.0, k_factor_db=6.0):
    """Per-attempt power fading in dB, normalised to unit mean linear power."""
    if kind in (None, "none"):
        return np.zeros(n)
    if kind == "rayleigh":
        g = rng.exponential(1.0, n)
    elif kind == "nakagami":
        g = rng.gamma(m, 1.0 / m, n)
    elif kind == "rician":
        K = 10 ** (k_factor_db / 10)
        s = np.sqrt(K / (K + 1))
        sig = np.sqrt(1 / (2 * (K + 1)))
        x = s + sig * rng.standard_normal(n)
        y = sig * rng.standard_normal(n)
        g = x ** 2 + y ** 2
    elif kind == "lognormal":
        return rng.normal(0, m, n)          # m used as sigma in dB here
    else:
        raise ValueError(f"unknown fading kind {kind}")
    return 10 * np.log10(np.maximum(g, 1e-12))


# ----------------------------------------------------------------------------- link budget
def link_budget(distance_m, path_loss, tx_power_dbm, rng, *, xy=None,
                shadow_sigma_db=0.0, shadow_corr_m=0.0, location_index=None,
                fading="none", fading_m=1.0, rician_k_db=6.0,
                tx_gain_db=0.0, rx_gain_db=0.0, cable_loss_db=0.0, extra_loss_db=0.0,
                pa_error_sd_db=0.2):
    """
    Desired-signal power at the antenna port for each attempt.

    distance_m      (N,) per attempt
    location_index  (N,) integer location id per attempt (shadowing shared per location)
    xy              (L,2) coordinates per location for correlated shadowing
    Returns dict with P_in, mean_P (no fading), shadow, fade per attempt.
    """
    d = np.asarray(distance_m, float)
    n = len(d)
    if location_index is None:
        location_index = np.arange(n)
    location_index = np.asarray(location_index, int)
    n_loc = location_index.max() + 1
    if xy is None:
        xy = np.column_stack([np.zeros(n_loc), np.zeros(n_loc)])
        corr = 0.0
    else:
        corr = shadow_corr_m
    shadow_loc = correlated_shadowing(xy, shadow_sigma_db, corr, rng) if corr > 0 \
        else rng.normal(0, shadow_sigma_db, n_loc) if shadow_sigma_db > 0 else np.zeros(n_loc)
    shadow = shadow_loc[location_index]
    fade = small_scale_fading(n, fading, rng, m=fading_m, k_factor_db=rician_k_db)
    pa = rng.normal(0, pa_error_sd_db, n) if pa_error_sd_db > 0 else 0.0
    mean_p = tx_power_dbm + tx_gain_db + rx_gain_db - cable_loss_db - extra_loss_db - path_loss(d)
    p_in = mean_p + shadow + fade + pa
    return {"P_in": p_in, "mean_P": mean_p, "shadow": shadow, "fade": fade, "shadow_loc": shadow_loc}


def ambient_noise(n, level_dbm=None, rng=None, sd_db=0.0):
    """External in-band noise/interference at the antenna port, per attempt (dBm).
    None means only receiver thermal noise is present."""
    if level_dbm is None:
        return np.full(n, -np.inf)
    lv = np.broadcast_to(np.asarray(level_dbm, float), (n,)).copy()
    if sd_db > 0 and rng is not None:
        lv += rng.normal(0, sd_db, n)
    return lv
