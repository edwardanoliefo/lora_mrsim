"""
Reporting-chain gate (method of the companion archive paper, v16).

No training runs on archived RSSI until this module has established what the
archived numbers are. For every candidate reporting chain it asks one question:
can each archived (RSSI, SNR) pair be produced by that chain from some valid
pair of raw registers (U in 0..255, V in -128..127)? A chain that reproduces
the archive is identified; its inverse gives each record's raw register, or the
set of registers it could have come from.

Candidate chains (forward laws in drivers.py)
    OFFSET_ONLY   R = U - 157, SNR = V/4          (RAW firmware, Arduino-LoRa)
    DATASHEET     R = -157 + U + SNR (SNR<0), -157 + 16/15 U (SNR>=0)
    RADIOLIB_157  R = -157 + U + min(SNR,0)        (RadioLib, f >= 868 MHz)
    RADIOLIB_164  R = -164 + U + min(SNR,0)        (RadioLib, f <  868 MHz)
    RADIOHEAD     s = trunc(V/4); R = -157 + U + s (s<0), -157 + floor(16U/15) (s>=0)
Each may be followed by an affine stage  archived = a + b * R  (a calibration
applied downstream, e.g. a gateway or dataset correction). The offset a may
change during a campaign; such breaks are located per group (e.g. gateway).

Outcome (Certificate.status)
    IDENTIFIED                 one chain reproduces >= 99 % of records, others clearly worse
    IDENTIFIED_WITH_BREAKS     as above, but the affine offset changes along the record order
    AMBIGUOUS                  two or more chains fit equally; nothing in the data separates them
    INSUFFICIENT_RESOLUTION    archive rounding too coarse to tell chains apart
    UNIDENTIFIED               no candidate reproduces the archive
    DECLARED                   user declared the chain with written evidence and the data do not contradict it
Training is allowed only for IDENTIFIED, DECLARED, and IDENTIFIED_WITH_BREAKS
after the per-segment correction has been acknowledged.
"""

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

U_ALL = np.arange(256, dtype=float)


class ProvenanceError(RuntimeError):
    """Raised when training is attempted on data whose reporting chain is not established."""


# ----------------------------------------------------------------------------- chains
def _v_from_snr_quarter(s):
    v = 4.0 * s
    ok = np.isfinite(s) & (np.abs(v - np.round(v)) < 1e-6) & (v >= -128) & (v <= 127)
    return [np.where(ok, np.round(v), np.nan)]


def _v_from_snr_trunc(s):
    """RadioHead: s = trunc(V/4). Returns the up-to-7 V values that give s."""
    out = []
    for d in range(-3, 4):
        v = 4.0 * s + d
        ok = np.isfinite(s) & (np.trunc(v / 4.0) == s) & (v >= -128) & (v <= 127) & (np.abs(s - np.round(s)) < 1e-9)
        out.append(np.where(ok, v, np.nan))
    return out


def _f_offset(U, V, port=-157):
    return port + U


def _f_datasheet(U, V):
    g = V / 4.0
    return np.where(g < 0, -157 + U + g, -157 + U * 16.0 / 15.0)


def _f_radiolib(port):
    return lambda U, V: port + U + np.minimum(V / 4.0, 0.0)


def _f_datasheet_lf(U, V):
    """Data-sheet law on the low-frequency port (433-525 MHz band): constant -164."""
    g = V / 4.0
    return np.where(g < 0, -164 + U + g, -164 + U * 16.0 / 15.0)


def _f_libelium_sx1272(U, V, bw_hz=125e3, nf_db=6.0):
    """
    Libelium SX1272 library: below 0 dB SNR the 'RSSI' is computed from SNR, -174 + 10log10(BW) + NF + SNR,
    stored as an integer (C truncation toward zero); at SNR >= 0 it reads the register, -139 + U. SNR is the
    magnitude of V/4 truncated.
    """
    s = np.trunc(V / 4.0)
    synth = np.trunc(-174.0 + 10 * np.log10(bw_hz) + nf_db + s)
    return np.where(s < 0, synth, -139.0 + U)


def _f_radiohead(U, V):
    s = np.trunc(V / 4.0)
    return np.where(s < 0, -157 + U + s, -157 + np.trunc(U * 16.0 / 15.0))


CHAINS = {
    "OFFSET_ONLY": {"f": _f_offset, "v": _v_from_snr_quarter, "needs_snr": False,
                    "label": "U - 157 (raw firmware, Arduino-LoRa)", "driver": "RAW"},
    "DATASHEET": {"f": _f_datasheet, "v": _v_from_snr_quarter, "needs_snr": True,
                  "label": "SX1276 datasheet packet strength", "driver": "DATASHEET"},
    "DATASHEET_164": {"f": _f_datasheet_lf, "v": _v_from_snr_quarter, "needs_snr": True,
                      "label": "SX1276 datasheet packet strength, LF port (-164)", "driver": "DATASHEET"},
    "LIBELIUM_SX1272": {"f": _f_libelium_sx1272, "v": _v_from_snr_trunc, "needs_snr": True,
                        "label": "Libelium SX1272 library (SNR-derived value below 0 dB SNR)", "driver": "LIBELIUM"},
    "RADIOLIB_157": {"f": _f_radiolib(-157), "v": _v_from_snr_quarter, "needs_snr": True,
                     "label": "RadioLib, f >= 868 MHz", "driver": "RADIOLIB"},
    "RADIOLIB_164": {"f": _f_radiolib(-164), "v": _v_from_snr_quarter, "needs_snr": True,
                     "label": "RadioLib, f < 868 MHz (-164 offset)", "driver": "RADIOLIB"},
    "RADIOHEAD": {"f": _f_radiohead, "v": _v_from_snr_trunc, "needs_snr": True,
                  "label": "RadioHead RH_RF95 (LNA boost off)", "driver": "RADIOHEAD"},
}


def _snr_quarter(V):
    return V / 4.0


def _snr_trunc(V):
    return np.trunc(V / 4.0)


def esp_from(r, s):
    """Estimated signal power from reported packet RSSI r and reported SNR s (dB): r + s - 10log10(1 + 10^(s/10))."""
    s = np.asarray(s, float)
    return np.asarray(r, float) + s - 10 * np.log10(1 + 10 ** (s / 10))


def _f_esp(base, snr_fn):
    return lambda U, V: esp_from(base(U, V), snr_fn(V))


# ESP (estimated signal power) computed by the archive's authors from the chain's RSSI and SNR, then possibly
# calibrated as a + b * ESP. Declared only: ESP is a post-processing choice that identification cannot see.
for _name, _base, _snr in (("OFFSET_ONLY", _f_offset, _snr_quarter), ("DATASHEET", _f_datasheet, _snr_quarter),
                           ("RADIOLIB_157", _f_radiolib(-157), _snr_quarter),
                           ("RADIOLIB_164", _f_radiolib(-164), _snr_quarter),
                           ("RADIOHEAD", _f_radiohead, _snr_trunc)):
    CHAINS[_name + "_ESP"] = {"f": _f_esp(_base, _snr), "v": CHAINS[_name]["v"], "needs_snr": True,
                              "label": "ESP from " + CHAINS[_name]["label"], "driver": CHAINS[_name]["driver"],
                              "esp": True, "declare_only": True}


# ----------------------------------------------------------------------------- authors' processing steps
STEP_HELP = """One step per line, applied in the order the archive's authors applied them, starting from the chain's
reported RSSI R and SNR S (dB):
  esp                       x = x + S - 10log10(1 + 10^(S/10))     (signal power from RSSI)
  esp_to_rssi               x = x - S + 10log10(1 + 10^(S/10))     (back to an RSSI-like value)
  linear a=28.5 b=0.83      x = a + b * x
  inverse a=28.5 b=0.83     x = (x - a) / b
  offset c=-2               x = x + c
  round q=1                 x rounded to a multiple of q"""


def parse_steps(text):
    """Text (one step per line) -> list of step dicts. Raises ValueError with the faulty line."""
    steps = []
    for ln in (text or "").splitlines():
        ln = ln.split("#")[0].strip()
        if not ln:
            continue
        parts = ln.split()
        op = parts[0].lower()
        kv = {}
        for p_ in parts[1:]:
            if "=" not in p_:
                raise ValueError(f"'{ln}': parameters are written as name=value")
            k, v = p_.split("=", 1)
            try:
                kv[k.strip().lower()] = float(v)
            except ValueError:
                raise ValueError(f"'{ln}': {v} is not a number")
        need = {"esp": (), "esp_to_rssi": (), "linear": ("a", "b"), "inverse": ("a", "b"), "offset": ("c",),
                "round": ("q",)}
        if op not in need:
            raise ValueError(f"'{ln}': unknown step '{op}'. Steps: " + ", ".join(need))
        miss = [k for k in need[op] if k not in kv]
        if miss:
            raise ValueError(f"'{ln}': missing " + ", ".join(miss))
        if op in ("linear", "inverse") and kv["b"] == 0:
            raise ValueError(f"'{ln}': b must not be 0")
        if op == "round" and kv["q"] <= 0:
            raise ValueError(f"'{ln}': q must be positive")
        steps.append({"op": op, **kv})
    return steps


def steps_text(steps):
    return "; ".join(st["op"] + "".join(f" {k}={v:g}" for k, v in st.items() if k != "op") for st in steps)


def _apply_steps(x, s, steps):
    for st in steps:
        op = st["op"]
        if op == "esp":
            x = x + s - 10 * np.log10(1 + 10 ** (s / 10))
        elif op == "esp_to_rssi":
            x = x - s + 10 * np.log10(1 + 10 ** (s / 10))
        elif op == "linear":
            x = st["a"] + st["b"] * x
        elif op == "inverse":
            x = (x - st["a"]) / st["b"]
        elif op == "offset":
            x = x + st["c"]
        elif op == "round":
            x = np.round(x / st["q"]) * st["q"]
    return x


def _invert_steps(x, s, steps):
    for st in reversed(steps):
        op = st["op"]
        if op == "esp":
            x = x - s + 10 * np.log10(1 + 10 ** (s / 10))
        elif op == "esp_to_rssi":
            x = x + s - 10 * np.log10(1 + 10 ** (s / 10))
        elif op == "linear":
            x = (x - st["a"]) / st["b"]
        elif op == "inverse":
            x = st["a"] + st["b"] * x
        elif op == "offset":
            x = x - st["c"]
        # rounding cannot be undone; its half-step is absorbed by the archive tolerance
    return x


def custom_chain(base, steps):
    """Register 'base chain followed by the authors' steps' as a declare-only chain; returns its name."""
    if base not in CHAINS or CHAINS[base].get("declare_only"):
        raise ValueError("Choose a base chain (the firmware's own RSSI and SNR), not an ESP or custom form.")
    import hashlib as _h
    name = f"CUSTOM_{base}_{_h.sha1(repr(steps).encode()).hexdigest()[:8]}"
    snr_fn = _snr_trunc if base in ("RADIOHEAD", "LIBELIUM_SX1272") else _snr_quarter
    f0 = CHAINS[base]["f"]
    CHAINS[name] = {"f": (lambda U, V, f0=f0, snr_fn=snr_fn, steps=steps: _apply_steps(f0(U, V), snr_fn(V), steps)),
                    "v": CHAINS[base]["v"], "needs_snr": True, "declare_only": True, "custom": steps, "base": base,
                    "label": f"{CHAINS[base]['label']}, then the authors' steps: {steps_text(steps)}",
                    "driver": CHAINS[base]["driver"]}
    return name


def preview_steps(base, steps, rssi=(-120, -100, -80, -60), snr=(-10, 0, 8)):
    """What the authors' steps turn a chain output into, for a plausibility look before declaring."""
    rows = []
    for r in rssi:
        for g in snr:
            s_ = np.trunc(g) if base in ("RADIOHEAD", "LIBELIUM_SX1272") else g
            rows.append({"chain RSSI (dBm)": r, "SNR (dB)": g,
                         "archived value": float(_apply_steps(np.array(float(r)), np.array(float(s_)), steps))})
    return pd.DataFrame(rows)


def floor_shift_db(chain):
    """Shift of the register-scale noise floor that a chain's driver causes (RadioHead turns the LNA boost off)."""
    base_ = CHAINS.get(chain, {}).get("base", chain) if chain else chain
    if base_ and base_.replace("_ESP", "") == "RADIOHEAD":
        from .receiver import SX1276Receiver
        return float(SX1276Receiver().v("LNA_BOOST_OFF_U")), "RadioHead turns the LNA boost off (v17 Table I)"
    return 0.0, ""


def packet_rssi_from_archive(values, snr, chain=None, a=0.0, b=1.0):
    """
    Return the archive to packet RSSI on the register scale, R = port + U = 10log10(S + N), which the conformance
    check's noise-floor and compression-law tests need. Steps: undo the calibration, x = (value - a) / b; for an
    ESP form, return from ESP to the chain's reported RSSI; then undo the chain's low-SNR and high-SNR corrections.
    """
    x = (np.asarray(values, float) - float(a or 0.0)) / float(b or 1.0)
    if not chain or chain not in CHAINS:
        return x
    base = CHAINS[chain].get("base") or (chain[:-4] if chain.endswith("_ESP") else chain)
    s = np.asarray(snr, float) if snr is not None else np.full(x.shape, np.nan)
    if base in ("RADIOHEAD", "LIBELIUM_SX1272"):
        s = np.trunc(s)
    if CHAINS[chain].get("custom") is not None:
        x = _invert_steps(x, s, CHAINS[chain]["custom"])     # back to the chain's reported RSSI
    elif chain.endswith("_ESP"):
        x = x - s + 10 * np.log10(1 + 10 ** (s / 10))       # ESP -> the chain's reported RSSI
    neg = np.isfinite(s) & (s < 0)
    if base == "OFFSET_ONLY":
        return x
    if base in ("DATASHEET", "RADIOHEAD"):
        # reported = port + U + s (s < 0) or port + (16/15) U (s >= 0); port -157
        return np.where(neg, x - s, -157.0 + (x + 157.0) * 15.0 / 16.0)
    if base == "DATASHEET_164":
        return np.where(neg, x - s, -164.0 + (x + 164.0) * 15.0 / 16.0)
    if base.startswith("RADIOLIB"):
        return np.where(neg, x - s, x)
    if base == "LIBELIUM_SX1272":
        # below 0 dB SNR the record is SNR on a dBm scale: no RSSI information
        return np.where(neg, np.nan, x)
    return x


# ----------------------------------------------------------------------------- helpers
def archive_resolution(x):
    """Smallest decimal step that the stored values respect (1, 0.1, 0.01, ...)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    for k in range(0, 5):
        if np.all(np.abs(x * 10 ** k - np.round(x * 10 ** k)) < 1e-6 * 10 ** k + 1e-9):
            return 10.0 ** (-k)
    return 1e-5


def _image(chain, s):
    """For unique SNR values s (n,), return forward values F (n, nV, 256) and V (n, nV)."""
    vs = np.stack(chain["v"](s), axis=1) if chain["needs_snr"] or np.isfinite(s).any() else None
    if vs is None:
        vs = np.full((len(s), 1), 0.0)
    F = chain["f"](U_ALL[None, None, :], vs[:, :, None])
    F = np.where(np.isfinite(vs)[:, :, None], F, np.nan)
    return F, vs


def _match(chain, r, s, a, b, tol, snr_available):
    """Per pair: consistent flag, U_lo, U_hi, number of U, V_lo, V_hi."""
    t = (r - a) / b
    tol_t = tol / abs(b)
    if snr_available:
        F, vs = _image(chain, s)
    else:
        if chain["needs_snr"]:
            return np.zeros(len(r), bool), *(np.full(len(r), np.nan) for _ in range(5))
        F = chain["f"](U_ALL[None, None, :], np.zeros((len(r), 1, 1)))
        vs = np.full((len(r), 1), np.nan)
    hit = np.abs(F - t[:, None, None]) <= tol_t + 1e-9
    anyU = hit.any(axis=1)                      # (n, 256)
    ok = anyU.any(axis=1)
    U_idx = np.where(anyU, U_ALL[None, :], np.nan)
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u_lo = np.nanmin(U_idx, axis=1); u_hi = np.nanmax(U_idx, axis=1)
        n_u = anyU.sum(axis=1).astype(float)
        V_hit = np.where(hit.any(axis=2), vs, np.nan)
        v_lo = np.nanmin(V_hit, axis=1); v_hi = np.nanmax(V_hit, axis=1)
    return ok, u_lo, u_hi, n_u, v_lo, v_hi


def _vote_offset(chain, r, s, b, tol, snr_available, a_range=(-80.0, 80.0), max_pairs=400, rng=None):
    """Best affine offset a for slope b: each record votes for every a that would make it consistent."""
    rng = rng or np.random.default_rng(0)
    idx = np.arange(len(r))
    if len(idx) > max_pairs:
        idx = rng.choice(idx, max_pairs, replace=False)
    r_, s_ = r[idx], s[idx]
    if snr_available:
        F, _ = _image(chain, s_)
    else:
        if chain["needs_snr"]:
            return 0.0, 0.0
        F = chain["f"](U_ALL[None, None, :], np.zeros((len(r_), 1, 1)))
    cand = r_[:, None, None] - b * F                            # offsets that make record consistent
    step = max(tol, 1e-3)
    bins = np.round(cand / step)
    lo, hi = a_range[0] / step, a_range[1] / step
    votes = {}
    for i in range(len(r_)):
        u = np.unique(bins[i][np.isfinite(bins[i]) & (bins[i] >= lo) & (bins[i] <= hi)])
        for x in u:
            votes[x] = votes.get(x, 0) + 1
    if not votes:
        return 0.0, 0.0
    best = max(votes.items(), key=lambda kv: (kv[1], -abs(kv[0])))
    return best[0] * step, best[1] / len(r_)


def _slope_candidates(r, s):
    """Affine slope guesses from the archive's value lattice at non-negative SNR."""
    cands = {1.0}
    x = np.unique(np.round(r[(~np.isfinite(s)) | (s >= 0)], 6))
    if x.size > 5:
        d = np.diff(np.sort(x))
        d = d[d > 1e-6]
        if d.size:
            step = np.median(d[d <= np.percentile(d, 25) + 1e-9])
            for base in (1.0, 16.0 / 15.0):
                bb = step / base
                if 0.5 < bb < 2.0:
                    cands.add(round(float(bb), 4))
    return sorted(cands)


# ----------------------------------------------------------------------------- certificate
@dataclass
class Certificate:
    status: str                       # form decision
    chain: str = None
    chain_label: str = None
    driver: str = None
    affine_a: float = 0.0             # total additive offset applied before inversion
    affine_b: float = 1.0
    lattice_offset: float = 0.0       # fractional offset seen in the value grid
    physics_offset: float = None      # whole-dB offset implied by the SNR anchor
    physics_offset_sd: float = None
    offset_status: str = "UNRESOLVED" # NOMINAL, ANCHORED, DECLARED, UNRESOLVED
    consistency: float = 0.0
    single_valued_fraction: float = 0.0
    resolution_rssi: float = None
    resolution_snr: float = None
    snr_available: bool = False
    sf: int = None
    bw_hz: float = None
    candidates: list = field(default_factory=list)
    segments: list = field(default_factory=list)
    evidence: str = ""
    acknowledged_offset: bool = False
    acknowledged_segments: bool = False
    messages: list = field(default_factory=list)

    @property
    def form_ok(self):
        return self.status in ("IDENTIFIED", "DECLARED", "RAW_REGISTERS_VERIFIED")

    @property
    def offset_ok(self):
        return self.offset_status in ("NOMINAL", "DECLARED") or \
            (self.offset_status == "ANCHORED" and self.acknowledged_offset)

    @property
    def segments_ok(self):
        return len(self.segments) <= 1 or self.acknowledged_segments

    @property
    def trainable(self):
        return self.form_ok and self.offset_ok and self.segments_ok

    def blockers(self):
        b = []
        if not self.form_ok:
            b.append(f"reporting chain not established ({self.status})")
        if not self.offset_ok:
            b.append(f"additive offset {self.offset_status.lower()}"
                     + (f": SNR anchor says {self.physics_offset:+.1f} dB; acknowledge to apply it"
                        if self.offset_status == "ANCHORED" else ""))
        if not self.segments_ok:
            b.append(f"{len(self.segments)} offset segments found; acknowledge the per-segment correction")
        return b

    def to_dict(self):
        d = asdict(self)
        d["trainable"] = self.trainable
        d["blockers"] = self.blockers()
        return d


def _res_tol(x):
    res = archive_resolution(x)
    return res, (0.5 * res if res < 1 else 1e-6)


def _density(chain, r, s, a, b, tol_r, res_r, res_s, snr_available, window=6.0):
    """Reportable values per dB near each record, for RSSI and SNR. Lower = tighter chain."""
    if snr_available:
        F, vs = _image(chain, s)
    else:
        F = chain["f"](U_ALL[None, None, :], np.zeros((len(r), 1, 1))); vs = None
    img = a + b * F                                     # (n, nV, 256)
    near = np.abs(img - r[:, None, None]) <= window
    q = np.where(near, np.round(img / max(res_r, 1e-3)), np.nan)
    dens_r = np.array([np.unique(row[np.isfinite(row)]).size for row in q.reshape(len(r), -1)]) / (2 * window)
    if snr_available:
        # reportable SNR values per dB for this chain's SNR law
        dens_s = 1.0 if chain["v"] is _v_from_snr_trunc else 4.0
        dens_s = min(dens_s, 1.0 / max(res_s, 1e-3))
    else:
        dens_s = 1.0
    return np.maximum(dens_r, 1e-3), dens_s


def _physics_residual(rx, ch, r, s, a, b, tol, snr_available, sf, bw_hz):
    """Inverted raw RSSI minus the RSSI the model expects from the reported SNR (dB), per record."""
    if not snr_available:
        return np.full(len(r), np.nan)
    ok, ulo, uhi, nu, vlo, vhi = _match(ch, r, s, a, b, tol, True)
    u = 0.5 * (ulo + uhi); v = 0.5 * (vlo + vhi)
    g_rep = v / 4.0
    n_eff = rx.noise_floor(sf, bw_hz)
    xs, ys = np.asarray(rx.v("SNR_MAP_X"), float), np.asarray(rx.v("SNR_MAP_Y"), float)
    g_true = np.interp(g_rep, ys[:-1], xs[:-1])          # invert the monotone SNR map below the plateau
    expect = rx.rssi_mean(n_eff + g_true, n_eff, sf, bw_hz)
    shift = 0.0 if ch["driver"] != "RADIOHEAD" else rx.v("LNA_BOOST_OFF_U")
    snr_shift = 0.0 if ch["driver"] != "RADIOHEAD" else rx.v("LNA_BOOST_OFF_SNR")
    expect = rx.rssi_mean(n_eff + g_true - snr_shift, n_eff, sf, bw_hz) + shift
    res = (u + rx.v("C_PORT_HF")) - expect
    res[(~ok) | (g_rep > 5) | (g_rep < -15)] = np.nan   # anchor only where SNR is informative
    return res


def _change_points(order, x, min_n=150, step_db=1.5):
    """Binary segmentation on a residual series (median-based). Returns list of cut positions (indices)."""
    o = np.argsort(order, kind="stable")
    y = x[o]
    good = np.isfinite(y)
    idx = np.where(good)[0]
    yy = y[good]
    cuts = []

    def split(lo, hi):
        if hi - lo < 2 * min_n:
            return
        best, bk = 0.0, None
        cs = np.arange(lo + min_n, hi - min_n, max(1, (hi - lo) // 200))
        for k in cs:
            d = abs(np.median(yy[lo:k]) - np.median(yy[k:hi]))
            if d > best:
                best, bk = d, k
        if bk is not None and best >= step_db:
            cuts.append(bk); split(lo, bk); split(bk, hi)
    split(0, len(yy))
    return sorted(o[idx[c]] for c in cuts)


def _segments(ch, r, s, order, b, a_global, tol, snr_available, rng, block=None):
    """Fractional-offset breaks along the record order. Returns list of dicts (from_order, to_order, n, offset_a)."""
    n = len(r)
    o = np.argsort(order, kind="stable")
    block = block or max(60, n // 30)
    offs = []
    for i in range(0, n, block):
        j = o[i:i + block]
        a, frac = _vote_offset(ch, r[j], s[j], b, tol, snr_available, a_range=(-20.0, 20.0), rng=rng)
        offs.append((i, min(i + block, n), a, frac))
    segs = []
    for i0, i1, a, frac in offs:
        if segs:
            j = o[i0:i1]
            ok_prev, *_ = _match(ch, r[j], s[j], segs[-1][2], b, tol, snr_available)
            if abs(a - segs[-1][2]) <= max(tol, 0.05) or ok_prev.mean() >= 0.98:
                segs[-1][1] = i1
                continue
        segs.append([i0, i1, a])
    for k in range(1, len(segs)):
        i0 = max(segs[k][0] - block, segs[k - 1][0])
        j = o[i0:segs[k][0] + block]
        ok_old, *_ = _match(ch, r[j], s[j], segs[k - 1][2], b, tol, snr_available)
        ok_new, *_ = _match(ch, r[j], s[j], segs[k][2], b, tol, snr_available)
        first = np.where(ok_new & ~ok_old)[0]
        if first.size:
            cut = i0 + first[0]
            segs[k - 1][1] = cut
            segs[k][0] = cut
    return [{"from_order": float(order[o[s0]]), "to_order": float(order[o[s1 - 1]]), "n": int(s1 - s0),
             "offset_a": float(a)} for s0, s1, a in segs if s1 > s0]


def identify(df, rssi_col="rssi", snr_col=None, order_col=None, group_col=None, sf=7, bw_hz=125e3,
             freq_hz=None, rx=None, rng=None, nominal_tolerance_db=1.0):
    """
    Establish the reporting chain of an archive.
    Returns (Certificate, per-record DataFrame with U_lo, U_hi, n_U, V_lo, V_hi, consistent, segment, offset_a).
    """
    from .receiver import SX1276Receiver
    rx = rx or SX1276Receiver()
    rng = rng or np.random.default_rng(0)
    r_all = df[rssi_col].to_numpy(float)
    snr_available = snr_col is not None and snr_col in df and df[snr_col].notna().mean() > 0.95
    s_all = df[snr_col].to_numpy(float) if snr_available else np.full(len(df), np.nan)
    res_r, tol_r = _res_tol(r_all)
    res_s = archive_resolution(s_all[np.isfinite(s_all)]) if snr_available else None
    tol = tol_r
    order = df[order_col].to_numpy(float) if order_col else np.arange(len(df), dtype=float)
    groups = df[group_col].astype(str).to_numpy() if group_col else np.full(len(df), "all")
    cert = Certificate(status="UNIDENTIFIED", resolution_rssi=res_r, resolution_snr=res_s,
                       snr_available=bool(snr_available), sf=int(sf), bw_hz=float(bw_hz))

    # ---- 1. form: consistency at the best fractional offset, then likelihood score ------------
    pairs = pd.DataFrame({"r": np.round(r_all, 6), "s": np.round(s_all, 6) if snr_available else 0.0})
    up = pairs.drop_duplicates().reset_index(drop=True)
    w = pairs.value_counts().reindex(pd.MultiIndex.from_frame(up)).to_numpy().astype(float)
    ru = up["r"].to_numpy(float)
    su = up["s"].to_numpy(float) if snr_available else np.full(len(up), np.nan)
    rows = []
    for name, ch in CHAINS.items():
        if ch.get("declare_only"):
            continue
        if freq_hz is not None and ((name == "RADIOLIB_164" and freq_hz >= 868e6) or
                                    (name == "RADIOLIB_157" and freq_hz < 868e6)):
            continue                                   # RadioLib's port offset is fixed by the carrier
        if ch["needs_snr"] and not snr_available:
            rows.append({"chain": name, "a": np.nan, "b": np.nan, "consistency": np.nan, "score": np.nan,
                         "note": "untestable without SNR"})
            continue
        best = None
        for b in _slope_candidates(ru, su):
            a_f, _ = _vote_offset(ch, ru, su, b, tol, snr_available, a_range=(-20.0, 20.0), rng=rng)
            for a in sorted({0.0, a_f}):
                ok, *_ = _match(ch, ru, su, a, b, tol, snr_available)
                frac = float((ok * w).sum() / w.sum())
                if best is None or frac > best["consistency"] + 1e-9:
                    best = {"chain": name, "a": a, "b": b, "consistency": frac, "ok": ok}
        dr, ds = _density(ch, ru, su, best["a"], best["b"], tol, res_r, res_s or 1.0, snr_available)
        okm = best.pop("ok")
        score = float(-(w[okm] * (np.log(dr[okm]) + np.log(ds))).sum()) if okm.any() else -np.inf
        best.update(score=score, note="")
        rows.append(best)
    fin = [c for c in rows if np.isfinite(c["consistency"])]
    cons_ok = [c for c in fin if c["consistency"] >= 0.99]
    if not cons_ok and len(df) > 200:
        # offsets may break mid-record: score each chain with per-segment fractional offsets
        for c in fin:
            ch = CHAINS[c["chain"]]
            segs = _segments(ch, r_all, s_all, order, c["b"], c["a"], tol, snr_available, rng)
            ok_all = np.zeros(len(df), bool); dens_sum = 0.0
            for sg in segs:
                sel = (order >= sg["from_order"]) & (order <= sg["to_order"])
                ok, *_ = _match(ch, r_all[sel], s_all[sel], sg["offset_a"], c["b"], tol, snr_available)
                ok_all[sel] = ok
                if ok.any():
                    dr, ds = _density(ch, r_all[sel][ok], s_all[sel][ok], sg["offset_a"], c["b"], tol, res_r,
                                      res_s or 1.0, snr_available)
                    dens_sum += float(-(np.log(dr) + np.log(ds)).sum())
            c["segmented_consistency"] = float(ok_all.mean())
            c["n_segments"] = len(segs)
            if c["segmented_consistency"] >= 0.99:
                c["consistency"] = c["segmented_consistency"]
                c["score"] = dens_sum
                c["note"] = f"fits with {len(segs)} offset segments"
        cons_ok = [c for c in fin if c["consistency"] >= 0.99]
    cert.candidates = sorted(rows, key=lambda c: (-(c["consistency"] if np.isfinite(c["consistency"]) else -1),
                                                    -(c["score"] if np.isfinite(c["score"]) else -1e18)))
    if not cons_ok:
        lead = max(fin, key=lambda c: c["consistency"]) if fin else None
        cert.chain = lead["chain"] if lead else None
        cert.consistency = lead["consistency"] if lead else 0.0
        cert.messages.append("No chain reproduces at least 99 % of records with one affine stage."
                             + (f" Best: {lead['chain']} at {lead['consistency']:.1%}." if lead else ""))
        # breaks in a non-integer offset also produce this; check fraction-offset segments below
    else:
        cons_ok.sort(key=lambda c: -c["score"])
        lead = cons_ok[0]
        # chains whose images differ only by a whole-dB shift are the same form; the offset is decided below
        same_form = {("RADIOLIB_157", "RADIOLIB_164"), ("RADIOLIB_164", "RADIOLIB_157")}
        rivals = [c for c in cons_ok[1:] if (lead["chain"], c["chain"]) not in same_form
                  and lead["score"] - c["score"] < 10.0]
        cert.chain = lead["chain"]
        cert.consistency = lead["consistency"]
        if rivals and snr_available:
            # separate lattice-equivalent chains with the SNR anchor: under the right chain the
            # anchor residual does not trend with reported SNR; under a wrong one it drifts ~1 dB/dB
            trend, level = {}, {}
            oo = np.argsort(order, kind="stable")
            for c in [lead] + rivals:
                chx = CHAINS[c["chain"]]
                ph = _physics_residual(rx, chx, r_all, s_all, c["a"], c["b"], tol, True, sf, bw_hz)
                okp = np.isfinite(ph)
                if okp.sum() >= 30 and np.ptp(s_all[okp]) >= 3:
                    # remove slow level changes along the record order (offset breaks) before the trend test
                    ser = pd.Series(ph[oo]).where(np.isfinite(ph[oo]))
                    base = ser.rolling(101, center=True, min_periods=15).median().to_numpy()
                    detr = np.full(len(ph), np.nan); detr[oo] = ser.to_numpy() - base
                    m2 = np.isfinite(detr)
                    lo, hi = np.percentile(detr[m2], [5, 95])
                    keep = m2 & (detr >= lo) & (detr <= hi)
                    trend[c["chain"]] = float(np.polyfit(s_all[keep], detr[keep], 1)[0])
                    level[c["chain"]] = float(np.nanmedian(ph))
            for c in [lead] + rivals:
                c["snr_trend_db_per_db"] = trend.get(c["chain"])
                c["anchor_level_db"] = level.get(c["chain"])
            flat = sorted([k for k, v in trend.items() if abs(v) < 0.3], key=lambda k: abs(level[k]))
            chosen = None
            if len(flat) == 1:
                chosen = flat[0]
            elif len(flat) > 1 and abs(level[flat[1]]) - abs(level[flat[0]]) > 2.5:
                chosen = flat[0]
            if chosen:
                cert.messages.append("Value grids could not separate " + ", ".join([lead["chain"]] + [c["chain"] for c in rivals])
                                     + f"; the SNR anchor did. {chosen} leaves no trend with SNR and the smallest level offset ("
                                     + "; ".join(f"{k}: {trend[k]:+.2f} dB/dB, {level[k]:+.1f} dB" for k in trend) + ").")
                lead = next(c for c in [lead] + rivals if c["chain"] == chosen)
                rivals = []
                cert.chain = lead["chain"]
                cert.consistency = lead["consistency"]
        if rivals:
            cert.status = "INSUFFICIENT_RESOLUTION" if res_r >= 1 and (res_s or 1) >= 1 else "AMBIGUOUS"
            cert.messages.append("Equally good chains: " + ", ".join([lead["chain"]] + [c["chain"] for c in rivals])
                                 + f" (log-likelihood margin < 10). The records do not separate them.")
        else:
            cert.status = "IDENTIFIED"
            if len(cons_ok) > 1:
                cert.messages.append(f"{lead['chain']} beats {cons_ok[1]['chain']} by "
                                     f"{lead['score'] - cons_ok[1]['score']:.0f} log-likelihood units.")
    if not snr_available:
        cert.messages.append("No SNR column: SNR-dependent chains are untested and the absolute offset cannot be anchored.")
        if cert.status == "IDENTIFIED":
            cert.status = "AMBIGUOUS"

    if cert.chain is None:
        return cert, pd.DataFrame(index=df.index, columns=["U_lo", "U_hi", "n_U", "V_lo", "V_hi", "consistent",
                                                           "segment", "offset_a"], dtype=float)
    ch = CHAINS[cert.chain]
    lead = next(c for c in rows if c["chain"] == cert.chain)
    cert.chain_label, cert.driver = ch["label"], ch["driver"]
    cert.affine_b, cert.lattice_offset = float(lead["b"]), float(lead["a"])

    # ---- 2. segments: fractional-offset breaks (lattice) and whole-dB breaks (SNR anchor) ----------
    rec = pd.DataFrame(index=df.index, columns=["U_lo", "U_hi", "n_U", "V_lo", "V_hi", "consistent",
                                                "segment", "offset_a"], dtype=float)
    seg_id = 0
    phys_all = np.full(len(df), np.nan)
    for gname in pd.unique(groups):
        m = np.where(groups == gname)[0]
        r, s, og = r_all[m], s_all[m], order[m]
        # fractional breaks
        ok1, *_ = _match(ch, r, s, lead["a"], lead["b"], tol, snr_available)
        if ok1.mean() >= 0.99 or len(m) <= 200:
            fsegs = [{"from_order": float(og.min()), "to_order": float(og.max()), "n": len(m), "offset_a": lead["a"]}]
        else:
            fsegs = _segments(ch, r, s, og, lead["b"], lead["a"], tol, snr_available, rng)
        bounds = []
        for fs in fsegs:
            sel = np.where((og >= fs["from_order"]) & (og <= fs["to_order"]))[0]
            if len(sel) == 0:
                continue
            phys = _physics_residual(rx, ch, r[sel], s[sel], fs["offset_a"], lead["b"], tol, snr_available, sf, bw_hz)
            phys_all[m[sel]] = phys
            cuts = _change_points(og[sel], phys) if snr_available else []
            edges = [sel[0]] + [sel[c] for c in cuts] + [sel[-1] + 1]
            o_sel = sel[np.argsort(og[sel], kind="stable")]
            pos = {v: i for i, v in enumerate(o_sel)}
            cut_pos = [0] + sorted(pos[sel[c]] for c in cuts) + [len(o_sel)]
            for k in range(len(cut_pos) - 1):
                part = o_sel[cut_pos[k]:cut_pos[k + 1]]
                ph = np.nanmedian(phys_all[m[part]]) if snr_available and np.isfinite(phys_all[m[part]]).any() else np.nan
                bounds.append((part, fs["offset_a"], ph))
        for part, a_frac, ph in bounds:
            ii = m[part]
            a_tot, best_key = a_frac, None
            if np.isfinite(ph):
                for kk in range(int(np.round(ph)) - 3, int(np.round(ph)) + 4):
                    okk, *_ = _match(ch, r_all[ii], s_all[ii], a_frac + kk, lead["b"], tol, snr_available)
                    key = (round(float(okk.mean()), 3), -abs(kk - ph))
                    if best_key is None or key > best_key:
                        best_key, a_tot = key, a_frac + kk
            ok, ulo, uhi, nu, vlo, vhi = _match(ch, r_all[ii], s_all[ii], a_tot, lead["b"], tol, snr_available)
            rec.iloc[ii] = np.column_stack([ulo, uhi, nu, vlo, vhi, ok, np.full(len(ii), seg_id),
                                            np.full(len(ii), a_tot)])
            cert.segments.append({"group": str(gname), "segment": seg_id, "from_order": float(order[ii].min()),
                                  "to_order": float(order[ii].max()), "n": int(len(ii)),
                                  "lattice_offset": float(a_frac),
                                  "snr_anchor_residual_db": float(ph) if np.isfinite(ph) else None,
                                  "applied_offset": a_tot})
            seg_id += 1

    merged = []
    for sg in cert.segments:
        if merged and merged[-1]["group"] == sg["group"] and abs(merged[-1]["applied_offset"] - sg["applied_offset"]) < 0.05:
            prev = merged[-1]
            rec.loc[rec["segment"] == sg["segment"], "segment"] = prev["segment"]
            tot = prev["n"] + sg["n"]
            pr = [x for x in (prev["snr_anchor_residual_db"], sg["snr_anchor_residual_db"]) if x is not None]
            prev.update(to_order=sg["to_order"], n=tot,
                        snr_anchor_residual_db=float(np.mean(pr)) if pr else None)
        else:
            merged.append(dict(sg))
    for k, sg in enumerate(merged):
        rec.loc[rec["segment"] == sg["segment"], "segment"] = k
        sg["segment"] = k
    cert.segments = merged
    okv = rec["consistent"].astype(float).to_numpy() > 0.5
    cert.consistency = float(okv.mean())
    nU = rec["n_U"].to_numpy(float)
    cert.single_valued_fraction = float(np.mean(nU[okv] == 1)) if okv.any() else 0.0
    if cert.status == "UNIDENTIFIED" and cert.consistency >= 0.99 and len(cert.segments) > 1:
        cert.status = "IDENTIFIED"
        cert.messages.append("The chain fits once offset breaks are allowed.")
    elif cert.status == "IDENTIFIED" and cert.consistency < 0.99:
        # the chain chosen on the value grid does not reproduce the records once the absolute offset is fixed
        cert.status = "UNIDENTIFIED"
        cert.messages.append(f"After the absolute offset was fixed, the chain reproduces only {cert.consistency:.1%} "
                             "of records (99 % required). The archive was probably transformed by a step outside "
                             "the catalogue, for example a non-integer calibration rounded after the driver.")

    # ---- 3. absolute offset ------------------------------------------------------------------------
    if snr_available and np.isfinite(phys_all).sum() >= 30:
        seg_res = np.array([sg["snr_anchor_residual_db"] for sg in cert.segments if sg["snr_anchor_residual_db"] is not None])
        med = float(np.nanmedian(phys_all))
        cert.physics_offset = med
        cert.physics_offset_sd = float(np.sqrt(rx.v("UNIT_RSSI_SD") ** 2 + 0.5 ** 2))
        cert.affine_a = float(cert.segments[0]["applied_offset"]) if cert.segments else lead["a"]
        whole = [round(sg["applied_offset"] - sg["lattice_offset"]) for sg in cert.segments] if cert.segments else [0]
        ref = max(cert.segments, key=lambda x: x["n"]) if cert.segments else None
        ref_res = ref["snr_anchor_residual_db"] if ref and ref["snr_anchor_residual_db"] is not None else med
        if all(abs(x) < 1e-9 for x in whole) and abs(ref_res) <= nominal_tolerance_db and len(cert.segments) <= 1:
            cert.offset_status = "NOMINAL"
            for sg in cert.segments:            # keep the nominal (lattice-only) offset
                pass
            # re-invert with lattice offset only
            ii = np.arange(len(df))
            ok, ulo, uhi, nu, vlo, vhi = _match(ch, r_all, s_all, lead["a"], lead["b"], tol, snr_available)
            rec[["U_lo", "U_hi", "n_U", "V_lo", "V_hi"]] = np.column_stack([ulo, uhi, nu, vlo, vhi])
            rec["offset_a"] = lead["a"]
            if cert.segments:
                cert.segments[0]["applied_offset"] = lead["a"]
            cert.affine_a = lead["a"]
            cert.messages.append(f"SNR anchor agrees with the nominal chain ({med:+.1f} dB, within "
                                 f"{nominal_tolerance_db:.0f} dB unit tolerance).")
        elif all(abs(x) < 1e-9 for x in whole) and abs(ref_res) <= nominal_tolerance_db:
            cert.offset_status = "NOMINAL"
            cert.messages.append("Every segment offset was resolved from the value grid; the SNR anchor agrees "
                                 f"with the reference segment ({ref_res:+.1f} dB).")
        else:
            cert.offset_status = "ANCHORED"
            anchored = [(sg["segment"], round(sg["applied_offset"] - sg["lattice_offset"])) for sg in cert.segments
                        if round(sg["applied_offset"] - sg["lattice_offset"]) != 0]
            if anchored:
                cert.physics_offset = float(max((a for _, a in anchored), key=abs))
                cert.messages.append("Whole-dB offsets set by the SNR anchor, not by the value grid: "
                                     + ", ".join(f"segment #{k}: {a:+d} dB" for k, a in anchored) + ".")
            cert.messages.append(f"Archive RSSI sits {med:+.1f} dB from what the reported SNR implies "
                                 f"(board-to-board spread about ±{cert.physics_offset_sd:.1f} dB). The cause may be a "
                                 f"calibration applied to the archive or the receiver board itself; either way it is "
                                 f"not propagation, so the correction is removed before fitting. Acknowledge it, or "
                                 f"declare a documented value.")
            if cert.chain == "RADIOLIB_157" and abs(med + 7) < 1.5:
                cert.messages.append("The -7 dB matches RadioLib's -164 port offset, used below 868 MHz.")
    else:
        cert.offset_status = "UNRESOLVED"
        cert.messages.append("Absolute offset unresolved: the value grid cannot see whole-dB offsets and no SNR anchor is available.")

    if len(cert.segments) > 1:
        cert.messages.append(f"{len(cert.segments)} segments with different offsets: "
                             + "; ".join(f"{sg['group']} #{sg['segment']} from {sg['from_order']:.0f}: "
                                         f"{sg['applied_offset']:+.2f} dB" for sg in cert.segments))
    if abs(cert.lattice_offset) > 0.01 or abs(cert.affine_b - 1) > 1e-4:
        cert.messages.append(f"The value grid shows a downstream affine stage: archive = "
                             f"{cert.lattice_offset:+.2f} + {cert.affine_b:.4f} x chain output. It is removed before inversion.")
    rec["consistent"] = rec["consistent"].astype(float) > 0.5
    return cert, rec


def acknowledge(cert, offset=False, segments=False, note=""):
    """Record the user's acceptance of the anchored offset and/or the per-segment correction."""
    if offset:
        cert.acknowledged_offset = True
    if segments:
        cert.acknowledged_segments = True
    if note:
        cert.evidence = (cert.evidence + " | " if cert.evidence else "") + note.strip()
    return cert


def declare(df, chain, evidence, rssi_col="rssi", snr_col=None, affine_a=0.0, affine_b=1.0, sf=7, bw_hz=125e3):
    """User declares the chain and offset with written evidence (firmware source, documentation).
    The data must not contradict the form (>= 95 % consistency)."""
    if not evidence or len(evidence.strip()) < 20:
        raise ProvenanceError("A declaration needs written evidence (at least a sentence naming the source).")
    ch = CHAINS[chain]
    r = df[rssi_col].to_numpy(float)
    snr_available = snr_col is not None and snr_col in df and df[snr_col].notna().mean() > 0.95
    s = df[snr_col].to_numpy(float) if snr_available else np.full(len(df), np.nan)
    res_r, tol = _res_tol(r)
    if ch["needs_snr"] and not snr_available:
        raise ProvenanceError(f"{chain} needs the SNR column to invert; none was given.")
    ok, ulo, uhi, nu, vlo, vhi = _match(ch, r, s, affine_a, affine_b, tol, snr_available)
    cons = float(ok.mean())
    cert = Certificate(status="DECLARED" if cons >= 0.95 else "UNIDENTIFIED", chain=chain,
                       chain_label=ch["label"], driver=ch["driver"], affine_a=affine_a, affine_b=affine_b,
                       offset_status="DECLARED", consistency=cons, resolution_rssi=res_r,
                       snr_available=bool(snr_available), evidence=evidence.strip(), sf=sf, bw_hz=bw_hz)
    if cons < 0.95:
        cert.messages.append(f"Declared chain reproduces only {cons:.1%} of records: the data contradict it.")
    rec = pd.DataFrame({"U_lo": ulo, "U_hi": uhi, "n_U": nu, "V_lo": vlo, "V_hi": vhi, "consistent": ok,
                        "segment": 0.0, "offset_a": affine_a}, index=df.index)
    return cert, rec


def verify_raw_registers(df, u_col="U", v_col=None):
    """Bench data from own firmware: U must be integer 0..255 (and V int8)."""
    u = df[u_col].dropna().to_numpy(float)
    ok = u.size > 0 and np.all(np.abs(u - np.round(u)) < 1e-9) and u.min() >= 0 and u.max() <= 255
    msgs = []
    if v_col and v_col in df:
        v = df[v_col].dropna().to_numpy(float)
        okv = v.size == 0 or (np.all(np.abs(v - np.round(v)) < 1e-9) and v.min() >= -128 and v.max() <= 127)
        ok = ok and okv
        if not okv:
            msgs.append("V is not a signed 8-bit register (quarter-dB integer).")
    if not ok and not msgs:
        msgs.append("U is not an 8-bit register value. If this column is a driver output, run identify() instead.")
    return Certificate(status="RAW_REGISTERS_VERIFIED" if ok else "UNIDENTIFIED", chain="RAW_REGISTERS",
                       chain_label="raw registers logged by own firmware", driver="RAW",
                       offset_status="NOMINAL" if ok else "UNRESOLVED",
                       consistency=1.0 if ok else 0.0, messages=msgs)


def attach(df, cert, rec=None):
    """Return a copy of df carrying the certificate and, if given, recovered register bounds."""
    out = df.copy()
    if rec is not None:
        for c in ("U_lo", "U_hi", "n_U", "V_lo", "V_hi", "segment", "offset_a"):
            out[c] = rec[c].to_numpy()
        out["chain_consistent"] = rec["consistent"].astype(bool).to_numpy()
    out.attrs["provenance"] = cert.to_dict()
    return out


def require(df, purpose="training"):
    """Gate: raise unless df carries a trainable certificate."""
    p = df.attrs.get("provenance")
    if not p:
        raise ProvenanceError(
            f"{purpose} refused: the reporting chain of these RSSI values has not been established. "
            "Run provenance.identify() (archives), provenance.declare() (with evidence), or "
            "provenance.verify_raw_registers() (own firmware), then provenance.attach().")
    if not p.get("trainable"):
        raise ProvenanceError(f"{purpose} refused: " + "; ".join(p.get("blockers", [])) + ". "
                              + " ".join(p.get("messages", [])))
    return p


# ----------------------------------------------------------------------------- forward to archive
def forward_archive(prov, U, V, offset_a=None):
    """
    Map simulated registers (U, V) to the values the archive would store, through the certified chain:
    archived RSSI = a + b * f_chain(U, V), rounded to the archive's resolution; archived SNR = the chain's SNR
    (V/4, or trunc(V/4) for RadioHead). Predictions must be scored in this domain, not at the driver output.
    prov is the certificate dict (df.attrs['provenance']); offset_a overrides the certificate's offset
    for a segmented record.
    """
    U = np.asarray(U, float)
    V = np.asarray(V, float)
    chain = prov.get("chain")
    if chain == "RAW_REGISTERS" or chain not in CHAINS:
        r = -157.0 + U
        s = V / 4.0
    else:
        r = CHAINS[chain]["f"](U, V)
        if "snr" in CHAINS[chain]:
            s = CHAINS[chain]["snr"](V)
        else:
            s = np.trunc(V / 4.0) if chain in ("RADIOHEAD", "LIBELIUM_SX1272") else V / 4.0
    a = prov.get("affine_a", 0.0) if offset_a is None else offset_a
    r = (a or 0.0) + prov.get("affine_b", 1.0) * r
    res_r, res_s = prov.get("resolution_rssi"), prov.get("resolution_snr")
    if res_r:
        r = np.round(r / res_r) * res_r
    if res_s:
        s = np.round(s / res_s) * res_s
    return r, s
