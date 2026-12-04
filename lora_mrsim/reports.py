"""Collect the outputs of a session (dataset checks, calibrations, validations, what-if runs)
into one HTML report, or save each as its own file."""

import html
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def _df_html(df, max_rows=200):
    return df.head(max_rows).to_html(index=False, float_format=lambda x: f"{x:.4g}", border=0)


def fig_png(fig, dpi=150):
    """PNG bytes of a matplotlib figure."""
    import io
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=dpi, bbox_inches="tight")
    return b.getvalue()


def item(title, kind, *, df=None, conformance=None, text=None, extra=None, images=None):
    """One report entry. kind: 'conformance', 'table', 'figure' or 'text'.
    images: list of PNG bytes or PNG file paths."""
    it = {"title": title, "kind": kind, "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")}
    if conformance is not None:
        it["html"] = conformance.to_html()
        it["json"] = conformance.to_json()
        it["verdict"] = conformance.verdict
        it["conformance_dict"] = json.loads(it["json"])
    if df is not None:
        it["csv"] = df.to_csv(index=False)
        it["table_html"] = _df_html(df)
    if text:
        it["text"] = text
    if images:
        it["images"] = [Path(x).read_bytes() if isinstance(x, (str, Path)) else bytes(x) for x in images]
    if extra:
        it["extra"] = extra
    return it


def combined_html(items, title="lora_mrsim session report", version=""):
    parts = []
    for k, it in items.items():
        parts.append(f"<h2 id='{html.escape(k)}'>{html.escape(it['title'])}</h2>"
                     f"<p class='meta'>{html.escape(it['kind'])} · {it['created_utc']}"
                     + (f" · verdict <b>{it['verdict']}</b>" if it.get("verdict") else "") + "</p>")
        if it.get("text"):
            parts.append(f"<p>{html.escape(it['text'])}</p>")
        if it.get("html"):
            body = it["html"].split("<body>", 1)[-1].rsplit("</body>", 1)[0]
            parts.append(f"<div class='sub'>{body}</div>")
        if it.get("table_html"):
            parts.append(it["table_html"])
        for im in it.get("images", []):
            import base64
            parts.append(f"<img style='max-width:100%' src='data:image/png;base64,{base64.b64encode(im).decode()}'/>")
    toc = "".join(f"<li><a href='#{html.escape(k)}'>{html.escape(it['title'])}</a></li>" for k, it in items.items())
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;color:#222;max-width:1200px}}
table{{border-collapse:collapse;font-size:12px;margin-bottom:16px}}td,th{{border:1px solid #ccc;padding:3px 6px}}
th{{background:#f3f3f3}}.meta{{color:#666;font-size:12px}}.sub h2{{font-size:16px}}</style></head><body>
<h1>{html.escape(title)}</h1><p class='meta'>lora_mrsim {html.escape(version)} · generated
{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}</p><ol>{toc}</ol>{''.join(parts)}</body></html>"""


def save_all(items, folder, version=""):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for k, it in items.items():
        stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in k)
        if it.get("html"):
            (folder / f"{stem}.html").write_text(it["html"], encoding="utf-8"); written.append(f"{stem}.html")
        if it.get("json"):
            (folder / f"{stem}.json").write_text(it["json"], encoding="utf-8"); written.append(f"{stem}.json")
        if it.get("csv"):
            (folder / f"{stem}.csv").write_text(it["csv"], encoding="utf-8"); written.append(f"{stem}.csv")
    (folder / "session_report.html").write_text(combined_html(items, version=version), encoding="utf-8")
    written.append("session_report.html")
    report_pdf(items, version=version, path=folder / "session_report.pdf")
    written.append("session_report.pdf")
    return written


# --------------------------------------------------------------------------- PDF
def _reportlab():
    try:
        import reportlab  # noqa: F401
    except ImportError:
        import subprocess, sys
        print("Installing reportlab ...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", "reportlab"])
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
                                    ListFlowable, ListItem, Image)
    return locals()


_STATUS_COL = {"PASS": "#1b7f3b", "LEARN": "#b8860b", "OUT": "#b22222", "NA": "#777777"}
_VERDICT_COL = {"TRAIN": "#1b7f3b", "TRAIN_LEARN": "#b8860b", "ABOVE_FLOOR": "#b8860b", "SPLIT": "#b22222",
                "REFUSE": "#b22222"}


def _esc(x):
    return html.escape("" if x is None else str(x))


def _fmt(v, nd=4):
    if v is None:
        return "–"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return _esc(v)
    if f != f:
        return "–"
    return f"{f:.{nd}g}"


def report_pdf(items, title="lora_mrsim session report", version="", path=None, max_rows=80):
    """PDF of the collected reports (landscape A4). Returns bytes; also writes to path if given."""
    import io
    import pandas as pd
    R = _reportlab()
    if not version:
        from . import __version__ as version
    colors, mm = R["colors"], R["mm"]
    Paragraph, Spacer, Table, TableStyle = R["Paragraph"], R["Spacer"], R["Table"], R["TableStyle"]
    ss = R["getSampleStyleSheet"]()
    small = R["ParagraphStyle"]("small", parent=ss["BodyText"], fontSize=7, leading=8.5)
    body = R["ParagraphStyle"]("body", parent=ss["BodyText"], fontSize=9, leading=11.5)
    meta = R["ParagraphStyle"]("meta", parent=body, fontSize=8, textColor=colors.HexColor("#666666"))
    buf = io.BytesIO()
    page = R["landscape"](R["A4"])
    doc = R["SimpleDocTemplate"](buf, pagesize=page, leftMargin=14 * mm, rightMargin=14 * mm,
                                 topMargin=14 * mm, bottomMargin=14 * mm, title=title, author="lora_mrsim")
    width = page[0] - 28 * mm
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    st = [Paragraph(_esc(title), ss["Title"]),
          Paragraph(f"lora_mrsim {_esc(version)} · generated {now}", meta), Spacer(1, 4 * mm)]
    if len(items) > 1:
        st.append(Paragraph("Contents", ss["Heading3"]))
        for i, it in enumerate(items.values(), 1):
            st.append(Paragraph(f"{i}. {_esc(it['title'])}" + (f" — {it['verdict']}" if it.get("verdict") else ""), body))
        st.append(Spacer(1, 4 * mm))

    def grid(df, colw=None):
        df = df.head(max_rows)
        data = [[Paragraph(f"<b>{_esc(c)}</b>", small) for c in df.columns]]
        for row in df.itertuples(index=False):
            data.append([Paragraph(_fmt(v) if not isinstance(v, str) else _esc(v), small) for v in row])
        t = Table(data, colWidths=colw or [width / max(len(df.columns), 1)] * len(df.columns), repeatRows=1)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbbbbb")),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return t

    for i, (k, it) in enumerate(items.items(), 1):
        if i > 1:
            st.append(R["PageBreak"]())
        st.append(Paragraph(f"{i}. {_esc(it['title'])}", ss["Heading2"]))
        st.append(Paragraph(f"{_esc(it['kind'])} · {it['created_utc']}", meta))
        if it.get("text"):
            st.append(Paragraph(_esc(it["text"]), body))
        cd = it.get("conformance_dict")
        if cd:
            vc = _VERDICT_COL.get(cd["verdict"], "#222222")
            st.append(Spacer(1, 2 * mm))
            st.append(Paragraph(f"Mode: <b>{_esc(cd['mode'])}</b>. Reference: theoretical calculation (data-sheet "
                                f"register laws, thermal noise with NF = {_esc(cd['config'].get('nf_db', 6.0))} dB, "
                                f"data-sheet SNR limits, {_esc(cd['config'].get('propagation_theory', '-'))}"
                                + (f"; antenna heights {_esc(cd['config'].get('h_tx_m'))} m and {_esc(cd['config'].get('h_rx_m'))} m"
                                   if cd['config'].get('h_tx_m') else "")
                                + "). The theory was fixed before the check was run.", body))
            st.append(Paragraph(f"Verdict: <font color='{vc}'><b>{_esc(cd['verdict'])}</b></font> — "
                                f"{_esc(cd['verdict_text'])}", body))
            if cd.get("reasons"):
                st.append(R["ListFlowable"]([R["ListItem"](Paragraph(_esc(x), small)) for x in cd["reasons"]],
                                            bulletType="bullet", leftIndent=10))
            if cd.get("keep_groups"):
                st.append(Paragraph("Groups kept for training: " + _esc(", ".join(map(str, cd["keep_groups"]))), small))
            inp = {k: v for k, v in (cd.get("inputs") or {}).items() if isinstance(v, dict) and "source" in v}
            if inp:
                st.append(Spacer(1, 2 * mm))
                st.append(Paragraph("<b>Dataset inputs</b>", body))
                sup = [k for k, v in inp.items() if v.get("source") == "user-supplied"]
                if sup:
                    st.append(Paragraph("Inputs typed by the user: <b>" + _esc(", ".join(sup)) + "</b>", small))
                fdi = [k for k, v in inp.items() if str(v.get("source", "")).startswith("document")]
                if fdi:
                    st.append(Paragraph("Inputs taken from the accompanying document: <b>" + _esc(", ".join(fdi))
                                        + "</b>", small))
                cfl = [v.get("note", "") for v in inp.values() if v.get("status") == "conflict"]
                if cfl:
                    st.append(Paragraph("<font color='#b22222'><b>Data and document disagree:</b> "
                                        + _esc(" | ".join(cfl)) + "</font>", small))
                di = pd.DataFrame([{"item": k, "column": v.get("column", ""), "source": v.get("source", ""),
                                    "note": v.get("note", "")} for k, v in inp.items()])
                st.append(grid(di, [f * width for f in (0.14, 0.2, 0.12, 0.54)]))
            st.append(Spacer(1, 2 * mm))
            m = pd.DataFrame(cd["metrics"])
            if len(m):
                m["inner / outer"] = [f"{_fmt(a)} / {_fmt(b)}" for a, b in zip(m["inner"], m["outer"])]
                m = m[["config", "layer", "description", "value", "theory", "departure", "u", "n",
                       "inner / outer", "status", "note"]]
                fr = [0.08, 0.08, 0.22, 0.06, 0.06, 0.06, 0.05, 0.04, 0.07, 0.05, 0.23]
                t = grid(m, [f * width for f in fr])
                for r_i, s_ in enumerate(m["status"].tolist(), start=1):
                    t.setStyle(TableStyle([("TEXTCOLOR", (9, r_i), (9, r_i), colors.HexColor(_STATUS_COL.get(s_, "#222")))]))
                st.append(t)
            st.append(Paragraph("PASS: within the inner tolerance. LEARN: within the outer tolerance; the model "
                                "learns the departure as a calibrated term. OUT: beyond the outer tolerance. "
                                "NA: not testable with this dataset. Tolerances were fixed before assessment.", meta))
        if it.get("csv") and not cd:
            df = pd.read_csv(io.StringIO(it["csv"]))
            if df.shape[1] > 14:
                st.append(Paragraph(f"First 14 of {df.shape[1]} columns shown; the CSV has all.", meta))
                df = df.iloc[:, :14]
            if len(df) > max_rows:
                st.append(Paragraph(f"First {max_rows} of {len(df)} rows shown; the CSV has all.", meta))
            st.append(grid(df))
        for im in it.get("images", []):
            from reportlab.lib.utils import ImageReader
            iw, ih = ImageReader(io.BytesIO(im)).getSize()
            sc = min(width / iw, (page[1] - 60 * mm) / ih)
            st.append(Spacer(1, 3 * mm))
            st.append(R["Image"](io.BytesIO(im), width=iw * sc, height=ih * sc))

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(14 * mm, 8 * mm, f"{title} · lora_mrsim {version}")
        canvas.drawRightString(page[0] - 14 * mm, 8 * mm, f"page {doc_.page}")
        canvas.restoreState()
    doc.build(st, onFirstPage=footer, onLaterPages=footer)
    pdf = buf.getvalue()
    if path:
        Path(path).write_bytes(pdf)
    return pdf
