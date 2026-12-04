"""
User-defined host libraries (reporting laws) and side-by-side library comparison.

A library is defined by two expressions in the raw registers:
    U     RegPktRssiValue, 0..255
    V     RegPktSnrValue as signed int8 (quarter dB)
    SNR   V / 4
    f     carrier frequency (Hz)
    PORT  -157 if f >= 525 MHz else -164 (HF / LF port offset)
Functions: trunc, floor, ceil, round, where, minimum, maximum, abs, idiv(a, b) (C integer division,
truncates toward zero), shr(a, n) (right shift of a non-negative integer).
Operators: + - * / // % ** and comparisons < <= > >= == !=, and & | for combining conditions.

A defined library is registered for simulation (drivers.DRIVERS) and for chain identification
(provenance.CHAINS), and saved to libraries/custom_libraries.json so the batch script and the
interface both see it.
"""

import ast
import json
from pathlib import Path

import numpy as np

from . import drivers as _drv
from . import provenance as _pv

STORE = Path(__file__).resolve().parent.parent / "libraries" / "custom_libraries.json"

_FUNCS = {
    "trunc": np.trunc, "floor": np.floor, "ceil": np.ceil, "round": np.round, "where": np.where,
    "minimum": np.minimum, "maximum": np.maximum, "abs": np.abs,
    "idiv": lambda a, b: np.trunc(np.asarray(a, float) / b),
    "shr": lambda a, n: np.floor(np.asarray(a, float) / (2 ** n)),
}
_NAMES = {"U", "V", "SNR", "f", "PORT"}
_OK_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.Name, ast.Load, ast.Constant,
             ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd,
             ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq, ast.BitAnd, ast.BitOr, ast.Invert)

# Templates offered in the interface. They are starting points: check each against the library source
# version you used, and against a raw-register replay, before relying on it.
TEMPLATES = {
    "LoRaMac-node (sx1276.c, older releases)": {
        "rssi": "where(SNR < 0, PORT + U + shr(U, 4) + idiv(V, 4), PORT + U + shr(U, 4))",
        "snr": "idiv(V, 4)",
        "lna_boost": True,
        "note": "RSSI_OFFSET_HF + rssi + (rssi >> 4) [+ snr if snr < 0]; snr from int8 >> 2 with sign. "
                "Newer releases round the SNR ((V + 2) >> 2). Verify against your source version.",
    },
    "Blank": {"rssi": "PORT + U", "snr": "V / 4", "lna_boost": True, "note": ""},
}


def _check(expr):
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _OK_NODES):
            raise ValueError(f"Not allowed in a library expression: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in _NAMES and node.id not in _FUNCS:
            raise ValueError(f"Unknown name '{node.id}'. Use U, V, SNR, f, PORT and the listed functions.")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in _FUNCS):
            raise ValueError("Only the listed functions may be called.")
    return compile(tree, "<library>", "eval")


def _evaluator(expr):
    code = _check(expr)

    def ev(U, V, freq_hz):
        U = np.asarray(U, float)
        V = np.asarray(V, float)
        port = -157.0 if np.all(np.asarray(freq_hz) >= 525e6) else -164.0
        env = {"U": U, "V": V, "SNR": V / 4.0, "f": freq_hz, "PORT": port, **_FUNCS}
        out = eval(code, {"__builtins__": {}}, env)          # names and nodes restricted by _check
        return np.broadcast_to(np.asarray(out, float), np.broadcast(U, V).shape).astype(float)
    return ev


def define_library(name, rssi_expr, snr_expr, *, lna_boost=True, ldro_fail_sf=(), note="",
                   chain_freq_hz=868.1e6, save=True):
    """Validate, register for simulation and chain identification, and optionally save."""
    key = name.strip().upper().replace(" ", "_").replace("-", "_")
    if not key or key in ("RAW", "DATASHEET", "ARDUINO_LORA", "RADIOLIB", "RADIOHEAD"):
        raise ValueError("Choose a new name; built-in libraries cannot be replaced.")
    f_r, f_s = _evaluator(rssi_expr), _evaluator(snr_expr)
    Ug, Vg = np.meshgrid(np.arange(256.0), np.arange(-128.0, 128.0))
    r, s = f_r(Ug, Vg, chain_freq_hz), f_s(Ug, Vg, chain_freq_hz)
    if not (np.isfinite(r).all() and np.isfinite(s).all()):
        raise ValueError("The expressions give non-finite values for some register values.")

    def law(U, V, freq_hz, _r=f_r, _s=f_s):
        return _r(U, V, freq_hz), _s(U, V, freq_hz)

    _drv.DRIVERS[key] = _drv.DriverProfile(key, law, lna_boost=bool(lna_boost),
                                           ldro_fail_sf=tuple(int(x) for x in ldro_fail_sf),
                                           note=(note or "user-defined library"))

    # chain for identification: forward f(U, V) at the stated carrier, and the SNR -> V inverse by table
    v_all = np.arange(-128.0, 128.0)
    s_tab = f_s(np.zeros_like(v_all), v_all, chain_freq_hz)
    mult = max(int(np.max(np.unique(s_tab, return_counts=True)[1])), 1)

    def v_inverse(snr, _tab=s_tab, _m=mult):
        snr = np.asarray(snr, float)
        out = []
        hit = np.abs(snr[:, None] - _tab[None, :]) < 1e-9 if snr.ndim == 1 else None
        for j in range(_m):
            col = np.full(snr.shape, np.nan)
            if hit is not None:
                for i in range(snr.size):
                    idx = np.flatnonzero(hit[i])
                    if j < idx.size:
                        col[i] = v_all[idx[j]]
            out.append(col)
        return out

    _pv.CHAINS[key] = {"f": lambda U, V, _r=f_r: _r(U, V, chain_freq_hz), "v": v_inverse,
                       "needs_snr": bool(np.ptp(r, axis=0).max() > 0 if r.ndim > 1 else False),
                       "label": f"{name} (user-defined)", "driver": key,
                       "snr": lambda V, _s=f_s: _s(np.zeros_like(np.asarray(V, float)), V, chain_freq_hz)}
    if save:
        lib = load_store()
        lib[key] = {"name": name, "rssi": rssi_expr, "snr": snr_expr, "lna_boost": bool(lna_boost),
                    "ldro_fail_sf": [int(x) for x in ldro_fail_sf], "note": note, "chain_freq_hz": chain_freq_hz}
        STORE.parent.mkdir(exist_ok=True)
        STORE.write_text(json.dumps(lib, indent=2))
    return key


def load_store():
    return json.loads(STORE.read_text()) if STORE.exists() else {}


def remove_library(key):
    lib = load_store()
    lib.pop(key, None)
    STORE.write_text(json.dumps(lib, indent=2))
    _drv.DRIVERS.pop(key, None)
    _pv.CHAINS.pop(key, None)


def load_saved():
    """Register every saved library. Returns the list of keys; bad entries are skipped with a message."""
    keys, errors = [], []
    for key, e in load_store().items():
        try:
            keys.append(define_library(e["name"], e["rssi"], e["snr"], lna_boost=e.get("lna_boost", True),
                                       ldro_fail_sf=e.get("ldro_fail_sf", ()), note=e.get("note", ""),
                                       chain_freq_hz=e.get("chain_freq_hz", 868.1e6), save=False))
        except Exception as exc:           # keep the app running; report the bad entry
            errors.append(f"{key}: {exc}")
    return keys, errors


def compare_libraries(rx, *, sf, bw_hz, freq_hz, levels, attempts=200, n_ext=None, rng=None, libraries=None):
    """Same input levels through every library. Returns (per-level table, summary table)."""
    import pandas as pd
    rng = rng or np.random.default_rng(0)
    libraries = libraries or list(_drv.DRIVERS)
    p = np.repeat(np.asarray(levels, float), attempts)
    rows = []
    for lib in libraries:
        o = rx.process(p, None if n_ext is None else np.full(p.size, n_ext), sf=sf, bw_hz=bw_hz,
                       freq_hz=freq_hz, driver=lib, rng=np.random.default_rng(rng.integers(1 << 31)))
        d = pd.DataFrame({"P_in": p, "dec": o["D"] == 3, "rssi": o["rssi"], "snr": o["snr"]})
        g = d.groupby("P_in").agg(delivery=("dec", "mean"), rssi=("rssi", "mean"), snr=("snr", "mean")).reset_index()
        g["library"] = lib
        rows.append(g)
    per = pd.concat(rows, ignore_index=True)
    ref = per[per.library == "RAW"].set_index("P_in")
    per["rssi_minus_raw"] = per["rssi"] - per["P_in"].map(ref["rssi"])
    per["rssi_minus_input"] = per["rssi"] - per["P_in"]
    summ = per.groupby("library").agg(delivery=("delivery", "mean"),
                                      mean_rssi_minus_input=("rssi_minus_input", "mean"),
                                      max_abs_diff_from_raw=("rssi_minus_raw", lambda x: np.nanmax(np.abs(x))),
                                      snr_at_top=("snr", "last")).reset_index()
    summ["note"] = summ["library"].map(lambda k: _drv.DRIVERS[k].note)
    return per, summ
