"""
Dataset conformance check against theory, run before any training.

The dataset is compared with theoretical calculation in three layers, after the
reporting chain has been established (provenance gate):

  Instrument         data-sheet register laws (RSSI = C_PORT + U, SNR = V / 4)
  Near sensitivity   thermal noise N = -174 + 10 log10(BW) + NF; reported power
                     R = 10 log10(S + N); decoding at the data-sheet SNR limits
  Propagation        free space, two-ray or log-distance (field data); unit slope
                     against a known input or transmit power (bench, fixed path)

Each metric has a departure from theory and two tolerances:
  |departure| <= inner           PASS   train as is
  inner < |departure| <= outer   LEARN  train; the model learns the departure as
                                        a calibrated term; flagged in the report
  |departure| > outer            OUT    larger than any mechanism in the model explains

Verdict (worst case over metrics):
  REFUSE        instrument metric OUT, missing chain, or propagation slope OUT
  SPLIT         drift between blocks OUT: train per stationary block
  ABOVE_FLOOR   near-sensitivity metric OUT: train on groups whose median reported
                SNR is above 0 dB only
  TRAIN_LEARN   at least one LEARN
  TRAIN         all PASS or not testable

Tolerances are fixed before a dataset is assessed and saved with the report.
Rejected datasets are reported with their reasons, never dropped silently.
Default tolerances were set so that three trusted datasets are not refused:
Bucharest run E1 (conducted bench), the KU Leuven seaside campaign (field, line
of sight over the sea) and the Nsukka wall campaign (fixed path, transmit-power steps).
"""

import html
import json
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

C_LIGHT = 299792458.0

# Data-sheet demodulator SNR limits (SX1276, Table 13)
SNR_LIMIT_DB = {6: -5.0, 7: -7.5, 8: -10.0, 9: -12.5, 10: -15.0, 11: -17.5, 12: -20.0}
NF_DATASHEET_DB = 6.0

# (inner, outer) tolerance on |departure|; units in METRIC_INFO
DEFAULT_LIMITS = {
    "I1_chain": None,                       # categorical: established or not
    "I2_consistency": (0.01, 0.01),         # 1 - fraction reproduced by the chain
    "I3_missing_indicators": (0.01, 0.10),  # fraction of decoded rows without RSSI or SNR
    "I4_strong_signal_offset": (2.0, 12.0), # dB, bench only: R - P_in at SNR >= 10 dB (a calibratable constant)
    "I5_clipped_floor": (0.01, 0.05),       # share of decoded packets at the lowest reported RSSI with SNR >= +3 dB
    "I6_duplicate_records": (0.0, 0.0),     # share of locations whose ordered records repeat another location's
    "I7_sf_snr_edge": (2.0, 3.5),           # dB, weakest decoded SNR (1st percentile) minus the declared SF limit
    "N1_noise_floor_excess": (3.0, 10.0),   # dB, estimated floor minus thermal theory
    "N2_compression_law": (1.5, 6.0),       # dB, MAE of R against N + 10log10(1 + 10^(SNR/10))
    "N3_below_limit_decodes": (0.05, 0.30), # fraction decoded below the data-sheet limit - 2.5 dB
    "N4_nonpropagation_loss": (0.05, 0.50), # loss rate where SNR is >= 6 dB above the limit
    "P1_slope": (0.15, 0.50),               # bench/fixed path: slope - 1; field: n - n_theory uses P1_exponent
    "P1_exponent": (0.75, 2.0),             # field: fitted exponent minus theoretical exponent
    "P2_residual_sd": (3.0, 12.0),          # dB, spread about the propagation fit
    "P3_block_drift": (2.0, 6.0),           # dB, range of block means of the residual
}

METRIC_INFO = {
    "I1_chain": ("Instrument", "Reporting chain established", "-"),
    "I2_consistency": ("Instrument", "Records not reproduced by the chain", "fraction"),
    "I3_missing_indicators": ("Instrument", "Decoded rows without RSSI or SNR", "fraction"),
    "I4_strong_signal_offset": ("Instrument", "Reported RSSI minus input power at SNR >= 10 dB", "dB"),
    "I5_clipped_floor": ("Instrument", "Decoded packets at the lowest reported RSSI with SNR >= +3 dB (RSSI floor "
                         "inconsistent with SNR: clipped log or floor offset)", "fraction"),
    "I6_duplicate_records": ("Instrument", "Locations whose ordered records repeat another location's", "fraction"),
    "I7_sf_snr_edge": ("Instrument", "Weakest decoded SNR (1st percentile) minus the declared SF limit", "dB"),
    "N1_noise_floor_excess": ("Near sensitivity", "Noise floor minus thermal theory (-174 + 10log10 BW + NF)", "dB"),
    "N2_compression_law": ("Near sensitivity", "RSSI departure from R = N + 10log10(1 + 10^(SNR/10))", "dB (MAE)"),
    "N3_below_limit_decodes": ("Near sensitivity", "Decodes more than 2.5 dB below the data-sheet SNR limit", "fraction"),
    "N4_nonpropagation_loss": ("Near sensitivity", "Losses where SNR is at least 6 dB above the limit", "fraction"),
    "P1_slope": ("Propagation", "Signal against known power: slope minus 1", "dB/dB"),
    "P1_exponent": ("Propagation", "Path-loss exponent minus theory", "-"),
    "P2_residual_sd": ("Propagation", "Spread of signal about the propagation fit", "dB"),
    "P3_block_drift": ("Propagation", "Range of block means of the residual (drift)", "dB"),
}

VERDICT_TEXT = {
    "TRAIN": "Within tolerance of theory. Train as is.",
    "TRAIN_LEARN": "Departures from theory within the outer tolerance. Train; the model learns them as calibrated terms.",
    "ABOVE_FLOOR": "Near-sensitivity behaviour departs beyond what the receiver model explains. Train on groups "
                   "whose median reported SNR is above 0 dB only.",
    "SPLIT": "The dataset drifts between blocks. Train per stationary block, not on the whole dataset.",
    "REFUSE": "Departure larger than any mechanism in the model explains. Training refused.",
}
_RANK = {"TRAIN": 0, "TRAIN_LEARN": 1, "ABOVE_FLOOR": 2, "SPLIT": 3, "REFUSE": 4}


@dataclass
class Metric:
    key: str
    value: float = None
    theory: float = None
    departure: float = None
    u: float = None                  # standard uncertainty of the departure
    n: int = 0
    inner: float = None
    outer: float = None
    status: str = "NA"               # PASS, LEARN, OUT, NA
    note: str = ""

    @property
    def layer(self):
        return METRIC_INFO[self.key][0]


@dataclass
class Report:
    name: str
    mode: str
    config: dict
    metrics: list = field(default_factory=list)
    verdict: str = "TRAIN"
    reasons: list = field(default_factory=list)
    keep_groups: list = None         # for ABOVE_FLOOR: group labels to train on
    all_groups: list = None          # every group label assessed
    limits: dict = field(default_factory=dict)
    sub_reports: list = field(default_factory=list)
    inputs: dict = None              # dataset intake: where each item came from (file, derived, user-supplied)

    def inputs_table(self):
        if not self.inputs:
            return pd.DataFrame()
        rows = [{"item": k, "column": v.get("column", ""), "source": v.get("source", ""),
                 "status": v.get("status", ""), "note": v.get("note", "")}
                for k, v in self.inputs.items() if isinstance(v, dict) and "source" in v]
        return pd.DataFrame(rows)

    @property
    def trainable(self):
        return self.verdict in ("TRAIN", "TRAIN_LEARN", "ABOVE_FLOOR")

    def table(self):
        rows = []
        for r in ([self] + self.sub_reports if self.sub_reports else [self]):
            if r.sub_reports:
                continue
            for m in r.metrics:
                rows.append({"config": r.config.get("label", ""), "layer": m.layer, "metric": m.key,
                             "description": METRIC_INFO[m.key][1], "unit": METRIC_INFO[m.key][2],
                             "value": m.value, "theory": m.theory, "departure": m.departure, "u": m.u, "n": m.n,
                             "inner": m.inner, "outer": m.outer, "status": m.status, "note": m.note})
        return pd.DataFrame(rows)

    def to_dict(self):
        return {"name": self.name, "mode": self.mode, "verdict": self.verdict,
                "verdict_text": VERDICT_TEXT[self.verdict], "reasons": self.reasons, "config": self.config,
                "keep_groups": self.keep_groups, "limits": self.limits, "inputs": self.inputs,
                "metrics": self.table().replace({np.nan: None}).to_dict("records")}

    def to_json(self, path=None):
        s = json.dumps(self.to_dict(), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        if path:
            open(path, "w", encoding="utf-8").write(s)
        return s

    def to_pdf(self, path=None, version=""):
        from .reports import item, report_pdf
        return report_pdf({"conformance": item(f"Conformance with theory: {self.name}", "conformance",
                                                   conformance=self)},
                          title=f"Conformance report: {self.name}", version=version, path=path)

    def _inputs_html(self):
        it = self.inputs_table()
        if it.empty:
            return ""
        sup = it[it.source == "user-supplied"]
        head = ("<p><b>Inputs typed by the user:</b> " + html.escape(", ".join(sup["item"])) + "</p>") if len(sup) else ""
        fd = it[it.source.astype(str).str.startswith("document")]
        head += ("<p><b>Inputs taken from the accompanying document:</b> " + html.escape(", ".join(fd["item"]))
                 + "</p>") if len(fd) else ""
        cf = it[it.status == "conflict"]
        head += ("<p style='color:#b22222'><b>Data and document disagree:</b> "
                 + html.escape(" | ".join(cf["note"])) + "</p>") if len(cf) else ""
        rows = "".join(f"<tr><td>{html.escape(str(r.item))}</td><td>{html.escape(str(r.column))}</td>"
                       f"<td>{html.escape(str(r.source))}</td><td>{html.escape(str(r.note))}</td></tr>"
                       for r in it.itertuples())
        return (f"<h3>Dataset inputs</h3>{head}<table><tr><th>Item</th><th>Column</th><th>Source</th><th>Note</th></tr>"
                f"{rows}</table><br>")

    def to_html(self, path=None):
        t = self.table()
        colour = {"PASS": "#1b7f3b", "LEARN": "#b8860b", "OUT": "#b22222", "NA": "#777"}
        vcol = {"TRAIN": "#1b7f3b", "TRAIN_LEARN": "#b8860b", "ABOVE_FLOOR": "#b8860b", "SPLIT": "#b22222",
                "REFUSE": "#b22222"}[self.verdict]

        def f(x, nd=3):
            if x is None or (isinstance(x, float) and not np.isfinite(x)):
                return "–"
            return f"{x:.{nd}g}" if isinstance(x, (float, np.floating)) else html.escape(str(x))
        rows = "".join(
            f"<tr><td>{html.escape(str(r.config))}</td><td>{r.layer}</td><td>{html.escape(r.description)}</td>"
            f"<td>{f(r.value)}</td><td>{f(r.theory)}</td><td>{f(r.departure)}</td><td>{f(r.u, 2)}</td>"
            f"<td>{r.n}</td><td>{f(r.inner)} / {f(r.outer)}</td>"
            f"<td style='color:{colour[r.status]};font-weight:600'>{r.status}</td><td>{html.escape(r.note)}</td></tr>"
            for r in t.itertuples())
        reasons = "".join(f"<li>{html.escape(x)}</li>" for x in self.reasons) or "<li>none</li>"
        doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Conformance report: {html.escape(self.name)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;color:#222}}table{{border-collapse:collapse;font-size:13px}}
td,th{{border:1px solid #ccc;padding:4px 8px;text-align:left;vertical-align:top}}th{{background:#f3f3f3}}</style></head><body>
<h2>Conformance report: {html.escape(self.name)}</h2>
<p>Mode: <b>{self.mode}</b>. Reference: theoretical calculation (data-sheet register laws, thermal noise with
NF = {self.config.get('nf_db', NF_DATASHEET_DB)} dB, data-sheet SNR limits, {html.escape(str(self.config.get('propagation_theory', '-')))} propagation).</p>
<p style="font-size:18px">Verdict: <b style="color:{vcol}">{self.verdict}</b> — {html.escape(VERDICT_TEXT[self.verdict])}</p>
<p>Reasons:</p><ul>{reasons}</ul>
{"<p>Groups kept for training: " + html.escape(", ".join(map(str, self.keep_groups))) + "</p>" if self.keep_groups else ""}
{self._inputs_html()}
<table><tr><th>Configuration</th><th>Layer</th><th>Metric</th><th>Value</th><th>Theory</th><th>Departure</th>
<th>u</th><th>n</th><th>Inner / outer</th><th>Status</th><th>Note</th></tr>{rows}</table>
<p style="font-size:12px;color:#555">PASS: |departure| within the inner tolerance. LEARN: within the outer tolerance; the
model learns the departure as a calibrated term. OUT: beyond the outer tolerance. NA: not testable with this dataset.
Tolerances were fixed before assessment and are listed in the JSON report.</p></body></html>"""
        if path:
            open(path, "w", encoding="utf-8").write(doc)
        return doc


# --------------------------------------------------------------------------- helpers
def thermal_noise_dbm(bw_hz, nf_db=NF_DATASHEET_DB):
    return -174.0 + 10 * np.log10(bw_hz) + nf_db


def _signal_from_reported(r, g):
    """Signal power implied by reported power R = 10log10(S + N) and SNR g = S/N (dB)."""
    return r - 10 * np.log10(1 + 10 ** (-np.asarray(g, float) / 10))


def _noise_from_reported(r, g):
    return r - 10 * np.log10(1 + 10 ** (np.asarray(g, float) / 10))


def _status(dep, lim):
    if dep is None or not np.isfinite(dep) or lim is None:
        return "NA"
    inner, outer = lim
    a = abs(dep)
    return "PASS" if a <= inner else "LEARN" if a <= outer else "OUT"


def _median_u(x):
    x = np.asarray(x, float)
    return 1.2533 * np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def _ols(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    A = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    s2 = res @ res / max(len(x) - 2, 1)
    cov = s2 * np.linalg.inv(A.T @ A)
    return coef, np.sqrt(np.diag(cov)), res


def two_ray_breakpoint_m(h_tx_m, h_rx_m, freq_hz):
    return 4 * h_tx_m * h_rx_m / (C_LIGHT / freq_hz)


PROPAGATION_THEORIES = {
    "free_space": "Free space (n = 2)",
    "two_ray": "Two-ray ground reflection (n = 2, then 4 beyond the breakpoint)",
    "log_distance": "Log-distance, exponent typed by the user",
    "dual_slope": "Dual slope: two exponents and a breakpoint typed by the user",
    "hata_urban": "Okumura-Hata, urban (150-1500 MHz, 1-20 km)",
    "hata_suburban": "Okumura-Hata, suburban",
    "hata_open": "Okumura-Hata, open area",
    "3gpp_uma_los": "3GPP TR 38.901 urban macro, line of sight",
    "3gpp_uma_nlos": "3GPP TR 38.901 urban macro, non line of sight",
    "3gpp_umi_los": "3GPP TR 38.901 urban micro street canyon, line of sight",
    "3gpp_umi_nlos": "3GPP TR 38.901 urban micro street canyon, non line of sight",
    "3gpp_rma_los": "3GPP TR 38.901 rural macro, line of sight",
    "3gpp_rma_nlos": "3GPP TR 38.901 rural macro, non line of sight",
}


def theory_path_loss_db(theory, d_m, *, freq_hz, h_tx_m=None, h_rx_m=None, n_theory=None, params=None):
    """
    Path loss (dB, up to a constant where the model has one) at 2D distances d_m. The base station is the higher
    antenna, the terminal the lower. Returns (PL array, note).
    """
    d = np.maximum(np.asarray(d_m, float), 1.0)
    p = dict(params or {})
    hb = max(h_tx_m or 1.5, h_rx_m or 1.5)
    hm = min(h_tx_m or 1.5, h_rx_m or 1.5)
    fg = freq_hz / 1e9
    d3 = np.sqrt(d ** 2 + (hb - hm) ** 2)
    if theory == "free_space":
        return 20 * np.log10(d), "free space"
    if theory == "two_ray":
        dc = two_ray_breakpoint_m(hm, hb, freq_hz)
        return np.where(d < dc, 20 * np.log10(d), 40 * np.log10(d) - 20 * np.log10(dc)), \
            f"two-ray, heights {hb:g} m and {hm:g} m, breakpoint {dc:.0f} m"
    if theory == "log_distance":
        n = float(n_theory if n_theory is not None else 2.0)
        return 10 * n * np.log10(d), f"log-distance, n_theory = {n:g}"
    if theory == "dual_slope":
        n1, n2, bp = float(p.get("n1", 2.0)), float(p.get("n2", 4.0)), float(p.get("d_bp_m", 100.0))
        return np.where(d < bp, 10 * n1 * np.log10(d), 10 * n2 * np.log10(d) - 10 * (n2 - n1) * np.log10(bp)), \
            f"dual slope, n = {n1:g} then {n2:g} beyond {bp:g} m"
    if theory.startswith("hata"):
        n = (44.9 - 6.55 * np.log10(hb)) / 10
        note = f"Okumura-Hata, base {hb:g} m: n = {n:.2f}"
        if not 30 <= hb <= 200:
            note += " (base height outside the model's 30-200 m)"
        if not 150e6 <= freq_hz <= 1500e6:
            note += " (carrier outside 150-1500 MHz)"
        return 10 * n * np.log10(d), note
    if theory.startswith("3gpp_uma") or theory.startswith("3gpp_umi"):
        uma = theory.startswith("3gpp_uma")
        dbp = 4 * max(hb - 1.0, 0.1) * max(hm - 1.0, 0.1) * freq_hz / C_LIGHT
        if uma:
            pl1 = 28.0 + 22 * np.log10(d3) + 20 * np.log10(fg)
            pl2 = 28.0 + 40 * np.log10(d3) + 20 * np.log10(fg) - 9 * np.log10(dbp ** 2 + (hb - hm) ** 2)
        else:
            pl1 = 32.4 + 21 * np.log10(d3) + 20 * np.log10(fg)
            pl2 = 32.4 + 40 * np.log10(d3) + 20 * np.log10(fg) - 9.5 * np.log10(dbp ** 2 + (hb - hm) ** 2)
        los = np.where(d < dbp, pl1, pl2)
        name = "UMa" if uma else "UMi street canyon"
        if theory.endswith("_los"):
            return los, f"3GPP {name} LOS, base {hb:g} m, terminal {hm:g} m, breakpoint {dbp:.0f} m"
        if uma:
            nl = 13.54 + 39.08 * np.log10(d3) + 20 * np.log10(fg) - 0.6 * (hm - 1.5)
        else:
            nl = 35.3 * np.log10(d3) + 22.4 + 21.3 * np.log10(fg) - 0.3 * (hm - 1.5)
        return np.maximum(los, nl), f"3GPP {name} NLOS, base {hb:g} m, terminal {hm:g} m"
    if theory.startswith("3gpp_rma"):
        h, w = float(p.get("building_h_m", 5.0)), float(p.get("street_w_m", 20.0))
        dbp = 2 * np.pi * hb * hm * freq_hz / C_LIGHT

        def pl1(x):
            return (20 * np.log10(40 * np.pi * x * fg / 3) + min(0.03 * h ** 1.72, 10) * np.log10(x)
                    - min(0.044 * h ** 1.72, 14.77) + 0.002 * np.log10(h) * x)
        los = np.where(d < dbp, pl1(d3), pl1(np.sqrt(dbp ** 2 + (hb - hm) ** 2)) + 40 * np.log10(d3 / dbp))
        if theory.endswith("_los"):
            return los, f"3GPP RMa LOS, base {hb:g} m, terminal {hm:g} m, breakpoint {dbp:.0f} m"
        nl = (161.04 - 7.1 * np.log10(w) + 7.5 * np.log10(h) - (24.37 - 3.7 * (h / hb) ** 2) * np.log10(hb)
              + (43.42 - 3.1 * np.log10(hb)) * (np.log10(d3) - 3) + 20 * np.log10(fg)
              - (3.2 * np.log10(11.75 * hm) ** 2 - 4.97))
        return np.maximum(los, nl), f"3GPP RMa NLOS, base {hb:g} m, terminal {hm:g} m"
    raise ValueError(f"unknown propagation theory {theory}")


# --------------------------------------------------------------------------- core
def assess(df, *, mode, sf, bw_hz, freq_hz=868.1e6, chain_status=None, chain_consistency=None, chain_note="",
           rssi_col="rssi", snr_col="snr", decoded_col="decoded", x_col=None, group_col=None, block_col=None,
           idle_noise_col=None, ext_noise_col=None, propagation_theory="free_space", n_theory=None, h_tx_m=None, h_rx_m=None,
           nf_db=NF_DATASHEET_DB, limits=None, name="dataset", label=None, theory_params=None,
           floor_shift_db=0.0, floor_shift_note=""):
    """
    Assess one radio configuration (one SF and bandwidth).

    mode        'bench'      x_col = receiver input power (dBm)
                'fixed_path' x_col = transmit power (dBm), path unchanged
                'field'      x_col = distance (m)
    df          one row per attempt; decoded rows carry reported RSSI (dBm) and SNR (dB)
    group_col   groups for loss and floor tests (levels, locations); defaults to x_col
    ext_noise_col  in-band noise added on purpose (dBm; NaN or -inf where none). Theory noise is then
                thermal plus added noise, row by row, and the compression law is fitted per noise level.
    block_col   time blocks or runs at fixed geometry for the drift test (optional). Do not use a column
                that changes with location (e.g. a file per position): drift would be confused with propagation.
    chain_*     from the provenance certificate (status, consistency)
    """
    lim = dict(DEFAULT_LIMITS)
    lim.update(limits or {})
    d = df.copy()
    dec = d[decoded_col].astype(bool).to_numpy()
    r_all = pd.to_numeric(d[rssi_col], errors="coerce").to_numpy(float) if rssi_col in d else np.full(len(d), np.nan)
    g_all = pd.to_numeric(d[snr_col], errors="coerce").to_numpy(float) if snr_col and snr_col in d else np.full(len(d), np.nan)
    grp = d[group_col or x_col].to_numpy() if (group_col or x_col) in d else np.zeros(len(d))
    limit = SNR_LIMIT_DB.get(int(sf), -7.5)
    cfg = {"label": label or f"SF{int(sf)} {bw_hz / 1e3:g} kHz", "sf": int(sf), "bw_hz": float(bw_hz),
           "freq_hz": float(freq_hz), "nf_db": nf_db, "snr_limit_db": limit,
           "propagation_theory": propagation_theory if mode == "field" else "unit slope against known power",
           "h_tx_m": h_tx_m, "h_rx_m": h_rx_m, "n_theory": n_theory, "theory_params": theory_params,
           "floor_shift_db": floor_shift_db}
    M = []

    # ---------------- instrument
    ok_chain = chain_status in ("IDENTIFIED", "DECLARED", "RAW_REGISTERS_VERIFIED")
    M.append(Metric("I1_chain", value=None, status="PASS" if ok_chain else "OUT",
                    note=str(chain_status or "no certificate") + (f"; {chain_note}" if chain_note else "")))
    if chain_consistency is not None:
        dep = 1 - float(chain_consistency)
        M.append(Metric("I2_consistency", value=float(chain_consistency), theory=1.0, departure=dep,
                        n=int(dec.sum()), inner=lim["I2_consistency"][0], outer=lim["I2_consistency"][1],
                        status="PASS" if dep <= lim["I2_consistency"][0] + 1e-12 else "OUT"))
    else:
        M.append(Metric("I2_consistency", note=chain_note or "no certificate value"))
    has_snr = bool(np.isfinite(g_all).any())
    if has_snr:
        miss = float(np.mean(~np.isfinite(r_all[dec]) | ~np.isfinite(g_all[dec]))) if dec.any() else np.nan
    else:
        miss = float(np.mean(~np.isfinite(r_all[dec]))) if dec.any() else np.nan
    M.append(Metric("I3_missing_indicators", value=miss, theory=0.0, departure=miss, n=int(dec.sum()),
                    inner=lim["I3_missing_indicators"][0], outer=lim["I3_missing_indicators"][1],
                    status=_status(miss, lim["I3_missing_indicators"]),
                    note="" if has_snr else "no SNR in the file: RSSI only; SNR-based tests are NA"))
    ok = dec & np.isfinite(r_all) & np.isfinite(g_all)
    r, g = r_all[ok], g_all[ok]
    x_ok = pd.to_numeric(d[x_col], errors="coerce").to_numpy(float)[ok] if x_col in d else None
    if mode == "bench" and x_ok is not None:
        s = g >= 10
        if s.sum() >= 10:
            dv = r[s] - x_ok[s]
            dep = float(np.median(dv))
            M.append(Metric("I4_strong_signal_offset", value=dep, theory=0.0, departure=dep, u=_median_u(dv),
                            n=int(s.sum()), inner=lim["I4_strong_signal_offset"][0],
                            outer=lim["I4_strong_signal_offset"][1], status=_status(dep, lim["I4_strong_signal_offset"])))
        else:
            M.append(Metric("I4_strong_signal_offset", note="fewer than 10 packets at SNR >= 10 dB"))

    # clipped log: packets at the lowest reported RSSI cannot have high SNR unless the logger clipped RSSI
    rd, gd = r_all[dec], g_all[dec]
    fin = np.isfinite(rd) & np.isfinite(gd)
    if has_snr and fin.sum() >= 50:
        rmin = np.nanmin(rd[fin])
        at = fin & (rd <= rmin + 0.5)
        if at.sum() >= 20:
            share = float(np.sum(at & (gd >= 3.0)) / fin.sum())
            M.append(Metric("I5_clipped_floor", value=share, theory=0.0, departure=share, n=int(at.sum()),
                            inner=lim["I5_clipped_floor"][0], outer=lim["I5_clipped_floor"][1],
                            status=_status(share, lim["I5_clipped_floor"]),
                            note=f"{int(np.sum(at & (gd >= 3.0)))} of {int(at.sum())} packets at {rmin:g} dBm have SNR >= 3 dB"))
        else:
            M.append(Metric("I5_clipped_floor", note="fewer than 20 packets at the lowest reported RSSI"))
    else:
        M.append(Metric("I5_clipped_floor", note="needs SNR and 50 decoded packets"))
    # duplicated records: identical ordered (RSSI, SNR) sequences at different locations, 5 packets or more
    if group_col and group_col in d:
        seqs, nloc = {}, 0
        gdf = pd.DataFrame({"g": grp[dec], "r": r_all[dec], "s": g_all[dec]})
        for gk, rows in gdf.groupby("g", sort=False):
            if len(rows) >= 5:
                nloc += 1
                seqs.setdefault(tuple(np.round(rows[["r", "s"]].to_numpy(float), 3).ravel().tolist()), []).append(gk)
        dup = sum(len(v) - 1 for v in seqs.values() if len(v) > 1)
        if nloc >= 2:
            share = dup / nloc
            M.append(Metric("I6_duplicate_records", value=share, theory=0.0, departure=share, n=nloc,
                            inner=lim["I6_duplicate_records"][0], outer=lim["I6_duplicate_records"][1],
                            status=_status(share, lim["I6_duplicate_records"]),
                            note=f"{dup} of {nloc} locations repeat another's records" if dup else f"{nloc} locations"))
        else:
            M.append(Metric("I6_duplicate_records", note="fewer than two locations with 5 packets"))
    else:
        M.append(Metric("I6_duplicate_records", note="no location column"))
    # declared SF: the weakest decoded packets sit near the SF's demodulation limit
    if has_snr and fin.sum() >= 50:
        edge = float(np.percentile(gd[fin], 1))
        dep = edge - limit
        losses = not dec.all()
        st_ = _status(dep, lim["I7_sf_snr_edge"])
        note = f"1st percentile {edge:.1f} dB, limit {limit:g} dB"
        if dep > 0 and not (losses and _reaches_threshold(grp, dec)):
            st_, note = "NA", note + "; no location near the threshold, so a high edge is expected"
        M.append(Metric("I7_sf_snr_edge", value=edge, theory=limit, departure=dep, n=int(fin.sum()),
                        inner=lim["I7_sf_snr_edge"][0], outer=lim["I7_sf_snr_edge"][1], status=st_, note=note))
    else:
        M.append(Metric("I7_sf_snr_edge", note="needs SNR and 50 decoded packets"))

    # ---------------- near sensitivity
    n_th = thermal_noise_dbm(bw_hz, nf_db) + float(floor_shift_db or 0.0)   # e.g. RadioHead's LNA boost off
    if ext_noise_col and ext_noise_col in d:
        next_all = pd.to_numeric(d[ext_noise_col], errors="coerce").to_numpy(float)
    else:
        next_all = np.full(len(d), np.nan)
    nx = next_all[ok]
    has_n = np.isfinite(nx)
    n_th_row = np.where(has_n, 10 * np.log10(10 ** (n_th / 10) + 10 ** (np.where(has_n, nx, -300.0) / 10)), n_th)
    if idle_noise_col and idle_noise_col in d:
        nv = pd.to_numeric(d[idle_noise_col], errors="coerce").dropna().to_numpy(float)
        dv, src = nv - n_th, "idle-channel noise readings"
    else:
        sel = (g >= -15) & (g <= 5)
        quiet = sel & ~has_n
        use = quiet if quiet.sum() >= 10 else sel
        nv = _noise_from_reported(r[use], g[use])
        dv = nv - n_th_row[use]
        src = "R - 10log10(1 + 10^(SNR/10)), SNR -15 to +5 dB" + (
            ", rows without added noise" if use is quiet else (", theory includes added noise" if has_n.any() else ""))
    if floor_shift_db:
        src += f"; theory floor shifted {floor_shift_db:+.1f} dB ({floor_shift_note or 'declared driver'})"
    if len(nv) >= 10:
        dep = float(np.median(dv))
        M.append(Metric("N1_noise_floor_excess", value=float(np.median(nv)), theory=float(np.median(nv) - dep),
                        departure=dep, u=_median_u(dv), n=len(nv), inner=lim["N1_noise_floor_excess"][0],
                        outer=lim["N1_noise_floor_excess"][1], status=_status(dep, lim["N1_noise_floor_excess"]),
                        note=src))
    else:
        M.append(Metric("N1_noise_floor_excess", note="too few packets"))
    # compression law: bins of reported SNR within each noise level, one fitted floor per level, pooled MAE
    if len(g) >= 40:
        lvl = np.where(has_n, np.round(nx), np.nan)
        b = pd.DataFrame({"lvl": pd.Series(lvl).fillna(-999.0), "s": np.round(g), "r": r}) \
            .groupby(["lvl", "s"]).agg(n=("r", "size"), r=("r", "mean")).reset_index()
        b = b[(b.n >= 15) & (b.s <= 5)]                  # above about +5 dB the SNR register saturates
        parts, floors = [], []
        for lv, bl in b.groupby("lvl"):
            if len(bl) >= 3 and (bl.s.max() - bl.s.min()) >= 4:
                h = 10 * np.log10(1 + 10 ** (bl.s.to_numpy() / 10))
                nfit = np.average(bl.r - h, weights=bl.n)
                parts.append(pd.DataFrame({"n": bl.n.to_numpy(), "e": np.abs(bl.r.to_numpy() - nfit - h)}))
                floors.append(nfit)
        if parts and sum(len(p_) for p_ in parts) >= 4:
            pp = pd.concat(parts)
            mae = float(np.average(pp.e, weights=pp.n))
            M.append(Metric("N2_compression_law", value=mae, theory=0.0, departure=mae, n=int(pp.n.sum()),
                            inner=lim["N2_compression_law"][0], outer=lim["N2_compression_law"][1],
                            status=_status(mae, lim["N2_compression_law"]),
                            note=f"{len(pp)} SNR bins in {len(parts)} noise level(s); fitted floor(s) "
                                 + ", ".join(f"{f_:.1f}" for f_ in floors[:4]) + " dBm"))
        else:
            M.append(Metric("N2_compression_law", note="no noise level with 3 SNR bins of 15 packets spanning 4 dB at SNR <= +5 dB"))
    else:
        M.append(Metric("N2_compression_law", note="fewer than 40 decoded packets"))
    if len(g):
        frac = float(np.mean(g < limit - 2.5))
        M.append(Metric("N3_below_limit_decodes", value=frac, theory=0.0, departure=frac, n=len(g),
                        inner=lim["N3_below_limit_decodes"][0], outer=lim["N3_below_limit_decodes"][1],
                        status=_status(frac, lim["N3_below_limit_decodes"]), note=f"limit {limit} dB"))
    # non-propagation loss: groups whose decoded median SNR is >= 6 dB above the limit
    gg = pd.DataFrame({"grp": grp, "dec": dec, "snr": g_all})
    gs = gg.groupby("grp").agg(att=("dec", "size"), dec=("dec", "sum"),
                               snr=("snr", lambda v: np.nanmedian(v) if np.isfinite(v).any() else np.nan))
    hi = gs[(gs.snr >= limit + 6) & (gs.att >= 10)]
    if dec.all():
        M.append(Metric("N4_nonpropagation_loss", note="no lost packets recorded (received packets only)"))
    elif len(hi):
        loss = float(1 - hi.dec.sum() / hi.att.sum())
        p = 1 - loss
        M.append(Metric("N4_nonpropagation_loss", value=loss, theory=0.0, departure=loss,
                        u=float(np.sqrt(p * (1 - p) / hi.att.sum())), n=int(hi.att.sum()),
                        inner=lim["N4_nonpropagation_loss"][0], outer=lim["N4_nonpropagation_loss"][1],
                        status=_status(loss, lim["N4_nonpropagation_loss"]), note=f"{len(hi)} groups"))
    else:
        M.append(Metric("N4_nonpropagation_loss", note="no group with median SNR >= limit + 6 dB"))

    # ---------------- propagation
    s_hat = _signal_from_reported(r, g)
    keep = g >= limit + 3                  # well above the threshold: little censoring
    res = None
    if x_ok is not None and keep.sum() >= 20:
        if mode in ("bench", "fixed_path"):
            coef, se, res = _ols(x_ok[keep], s_hat[keep])
            dep = float(coef[1] - 1.0)
            M.append(Metric("P1_slope", value=float(coef[1]), theory=1.0, departure=dep, u=float(se[1]),
                            n=int(keep.sum()), inner=lim["P1_slope"][0], outer=lim["P1_slope"][1],
                            status=_status(dep, lim["P1_slope"]),
                            note="signal from reported RSSI and SNR against " + ("input" if mode == "bench" else "transmit") + " power"))
        else:
            dist = x_ok
            lx = 10 * np.log10(np.maximum(dist, 1.0))
            pl_th, tnote = theory_path_loss_db(propagation_theory, dist[keep], freq_hz=freq_hz, h_tx_m=h_tx_m,
                                               h_rx_m=h_rx_m, n_theory=n_theory, params=theory_params)
            # the theory's exponent over the same packets: slope of its path loss against 10 log10(d)
            nt = float(np.polyfit(lx[keep], pl_th, 1)[0]) if np.ptp(lx[keep]) > 0 else np.nan
            if np.ptp(lx[keep]) < 3:
                M.append(Metric("P1_exponent", note="distance span under 3 dB (factor 2) above the threshold margin"))
            else:
                coef, se, res = _ols(lx[keep], s_hat[keep])
                n_fit = float(-coef[1])
                dep = n_fit - nt
                M.append(Metric("P1_exponent", value=n_fit, theory=nt, departure=dep, u=float(se[1]),
                                n=int(keep.sum()), inner=lim["P1_exponent"][0], outer=lim["P1_exponent"][1],
                                status=_status(dep, lim["P1_exponent"]),
                                note=tnote + "; packets with SNR >= limit + 3 dB only (censoring bias remains at range)"))
        if res is not None:
            sd = float(np.std(res, ddof=2))
            M.append(Metric("P2_residual_sd", value=sd, theory=0.0, departure=sd, n=len(res),
                            inner=lim["P2_residual_sd"][0], outer=lim["P2_residual_sd"][1],
                            status=_status(sd, lim["P2_residual_sd"])))
            if block_col and block_col in d:
                blk = d[block_col].to_numpy()[ok][keep]
                bm = pd.Series(res).groupby(blk).agg(["mean", "size"])
                bm = bm[bm["size"] >= 10]
                if len(bm) >= 2:
                    rng_ = float(bm["mean"].max() - bm["mean"].min())
                    M.append(Metric("P3_block_drift", value=rng_, theory=0.0, departure=rng_, n=int(bm["size"].sum()),
                                    inner=lim["P3_block_drift"][0], outer=lim["P3_block_drift"][1],
                                    status=_status(rng_, lim["P3_block_drift"]), note=f"{len(bm)} blocks"))
                else:
                    M.append(Metric("P3_block_drift", note="fewer than two blocks with 10 packets"))
            else:
                M.append(Metric("P3_block_drift", note="no block column"))
    else:
        key = "P1_exponent" if mode == "field" else "P1_slope"
        M.append(Metric(key, note="no x column or fewer than 20 packets at SNR >= limit + 3 dB"))

    rep = Report(name=name, mode=mode, config=cfg, metrics=M, limits=lim, all_groups=list(gs.index))
    _decide(rep, gs)
    return rep


def _reaches_threshold(grp, dec, min_att=10):
    """True when some location with enough attempts delivers half or less: the route reaches the threshold."""
    g = pd.DataFrame({"g": grp, "d": dec}).groupby("g")["d"].agg(["size", "mean"])
    g = g[g["size"] >= min_att]
    return bool(len(g)) and bool((g["mean"] <= 0.5).any())


def _keep_union(subs):
    """ABOVE_FLOOR keeps only the near-floor-safe groups of the configurations that triggered it;
    configurations that passed keep all their groups."""
    keep = set()
    for sb in subs:
        if sb.verdict == "ABOVE_FLOOR":
            keep |= set(sb.keep_groups or [])
        elif sb.trainable:
            keep |= set(sb.all_groups or [])
    return sorted(keep, key=str)


def _decide(rep, gs=None):
    v, reasons = "TRAIN", []
    for m in rep.metrics:
        if m.status == "OUT":
            txt = f"{rep.config.get('label', '')}: {METRIC_INFO[m.key][1]} = " + \
                  (f"{m.value:.3g}" if m.value is not None else m.note) + \
                  (f" (outer tolerance {m.outer})" if m.outer is not None else "")
            reasons.append(txt)
            if m.layer == "Instrument" or m.key in ("P1_slope", "P1_exponent"):
                cand = "REFUSE"
            elif m.key == "P3_block_drift":
                cand = "SPLIT"
            elif m.layer == "Near sensitivity":
                cand = "ABOVE_FLOOR"
            else:
                cand = "TRAIN_LEARN"
            v = cand if _RANK[cand] > _RANK[v] else v
        elif m.status == "LEARN" and _RANK[v] < _RANK["TRAIN_LEARN"]:
            v = "TRAIN_LEARN"
    if v == "TRAIN_LEARN" and not reasons:
        reasons = [f"{rep.config.get('label', '')}: learned departure in " + ", ".join(
            METRIC_INFO[m.key][1] for m in rep.metrics if m.status == "LEARN")]
    rep.verdict, rep.reasons = v, reasons
    if v == "ABOVE_FLOOR" and gs is not None:
        rep.keep_groups = [k for k, row in gs.iterrows() if np.isfinite(row.snr) and row.snr >= 0]


def assess_by_config(df, *, config_cols=("sf", "bw_hz"), name="dataset", **kw):
    """Assess each (SF, bandwidth) configuration and combine: the overall verdict is the worst."""
    subs = []
    for key, part in df.groupby(list(config_cols)):
        sf, bw = int(key[0]), float(key[1])
        subs.append(assess(part, sf=sf, bw_hz=bw, name=name, **kw))
    top = Report(name=name, mode=kw.get("mode", ""), config={"label": "all configurations",
                 "nf_db": kw.get("nf_db", NF_DATASHEET_DB),
                 "propagation_theory": subs[0].config["propagation_theory"] if subs else "-"},
                 limits=subs[0].limits if subs else dict(DEFAULT_LIMITS), sub_reports=subs)
    worst = max(subs, key=lambda s: _RANK[s.verdict]) if subs else None
    top.verdict = worst.verdict if worst else "REFUSE"
    top.reasons = [x for s in subs for x in s.reasons]
    if top.verdict == "ABOVE_FLOOR":
        top.keep_groups = _keep_union(subs)
    return top


def require(report, purpose="training"):
    """Raise if the verdict does not allow training."""
    if not report.trainable:
        from .provenance import ProvenanceError
        raise ProvenanceError(f"{purpose.capitalize()} refused by the conformance check ({report.verdict}): "
                              + "; ".join(report.reasons))
    return report


def from_registers(df, u_col="U", v_col="V", c_port=-157.0, fate_col="D", decoded_col="decoded"):
    """Bench frame with reported RSSI and SNR in dB from raw registers (data-sheet laws)."""
    d = df.copy()
    d["rssi"] = pd.to_numeric(d[u_col], errors="coerce") + c_port
    if v_col in d:
        v = pd.to_numeric(d[v_col], errors="coerce")
        d["snr"] = v.where(v < 128, v - 256) / 4.0
    else:
        d["snr"] = np.nan
    if decoded_col not in d:
        d[decoded_col] = d[fate_col] == 3
    d[decoded_col] = d[decoded_col].astype(bool)
    return d


def _bench_labels(d):
    ntag = d["N_ext"].round(1).astype(str) if "N_ext" in d else ""
    return d["sf"].astype(str) + "_" + d["bw_hz"].astype(str) + "_" + d["P_in"].round(2).astype(str) + "_" + ntag


def keep_mask_bench(att, report):
    """Rows to train on: all, or for an ABOVE_FLOOR verdict only the kept levels."""
    if report.verdict != "ABOVE_FLOOR":
        return np.ones(len(att), bool)
    d = att.copy()
    if "N_ext" not in d and "cn_db" in d:
        d["N_ext"] = pd.to_numeric(d["P_in"], errors="coerce") - pd.to_numeric(d["cn_db"], errors="coerce")
    if "N_ext" in d:
        d["N_ext"] = pd.to_numeric(d["N_ext"], errors="coerce").replace([-np.inf, np.inf], np.nan)
    return _bench_labels(d).isin(set(report.keep_groups or [])).to_numpy()


def assess_bench(att, *, limits=None, name="bench run", block_col="block", freq_hz=868e6, library_lines=None):
    """Conformance of conducted-bench attempts (P_in, D or decoded, U, V, sf, bw_hz) with raw registers."""
    d = from_registers(att)
    if "N_ext" not in d and "cn_db" in d:
        d["N_ext"] = pd.to_numeric(d["P_in"], errors="coerce") - pd.to_numeric(d["cn_db"], errors="coerce")
    if "N_ext" in d:
        d["N_ext"] = pd.to_numeric(d["N_ext"], errors="coerce").replace([-np.inf, np.inf], np.nan)
    d["_lvl"] = _bench_labels(d)
    from .provenance import verify_raw_registers
    chk = d.dropna(subset=["U"]).copy()
    if "V" in chk:                                   # loggers write V as 0..255 or as signed int8
        v = pd.to_numeric(chk["V"], errors="coerce")
        chk["V"] = v.where(v < 128, v - 256)
    cert = verify_raw_registers(chk, "U", "V" if "V" in chk else None)
    if library_lines is not None and len(library_lines):
        agree, n_ind = independent_agreement(library_lines, freq_hz)
    else:
        agree, n_ind = independent_agreement(d, freq_hz)
    if agree is None:
        note = ("8-bit integer range check of U and V only; no independently logged reported values, "
                "so agreement of the conversion is not tested")
    else:
        note = f"conversion compared with {n_ind} independently logged library values (0.5 dB RSSI, 0.25 dB SNR)"
    blk = None
    if block_col in d:
        d["_blk"] = (d["run"].astype(str) + "/" if "run" in d else "") + d[block_col].astype(str)
        blk = "_blk"
    return assess_by_config(d, name=name, mode="bench", x_col="P_in", group_col="_lvl", block_col=blk,
                            ext_noise_col="N_ext" if "N_ext" in d else None,
                            chain_status=cert.status, chain_consistency=agree, chain_note=note, freq_hz=freq_hz,
                            limits=limits)


def independent_agreement(d, freq_hz=868e6):
    """Fraction of packets whose register conversion matches a library value logged independently
    (columns lib, rssi_x100, snr_x100 from library-mode receivers). None when no such values exist."""
    if not {"lib", "rssi_x100", "U"} <= set(d.columns):
        return None, 0
    q = d[d["lib"].notna() & pd.to_numeric(d["rssi_x100"], errors="coerce").notna() & d["U"].notna()]
    if not len(q):
        return None, 0
    from .drivers import DRIVERS
    ok = []
    for lib, g in q.groupby("lib"):
        key = str(lib).upper().replace("-", "_")
        if key not in DRIVERS:
            continue
        v = pd.to_numeric(g["V"], errors="coerce") if "V" in g else pd.Series(0, index=g.index)
        v = v.where(v < 128, v - 256)
        r_hat, s_hat = DRIVERS[key].law(g["U"].to_numpy(float), v.to_numpy(float), freq_hz)
        r_ok = np.abs(np.asarray(r_hat, float) - pd.to_numeric(g["rssi_x100"]).to_numpy(float) / 100) <= 0.5
        if "snr_x100" in g:
            s_obs = pd.to_numeric(g["snr_x100"], errors="coerce").to_numpy(float) / 100
            s_ok = ~np.isfinite(s_obs) | (np.abs(np.asarray(s_hat, float) - s_obs) <= 0.25)
            r_ok = r_ok & s_ok
        ok.append(r_ok)
    if not ok:
        return None, 0
    ok = np.concatenate(ok)
    return float(ok.mean()), int(ok.size)


def combine(subs, *, name="dataset", mode=""):
    """Combine per-configuration reports; the overall verdict is the worst."""
    top = Report(name=name, mode=mode, config={"label": "all configurations",
                 "nf_db": subs[0].config.get("nf_db", NF_DATASHEET_DB) if subs else NF_DATASHEET_DB,
                 "propagation_theory": subs[0].config["propagation_theory"] if subs else "-",
                 "h_tx_m": subs[0].config.get("h_tx_m") if subs else None,
                 "h_rx_m": subs[0].config.get("h_rx_m") if subs else None},
                 limits=subs[0].limits if subs else dict(DEFAULT_LIMITS), sub_reports=list(subs))
    worst = max(subs, key=lambda s: _RANK[s.verdict]) if subs else None
    top.verdict = worst.verdict if worst else "REFUSE"
    top.reasons = [x for s in subs for x in s.reasons]
    if top.verdict == "ABOVE_FLOOR":
        top.keep_groups = _keep_union(subs)
    return top
