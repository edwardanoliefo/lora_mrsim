"""
Graphical interface for the mechanism-resolved SX1276 simulator.
Start it with run_gui.py (Run button in VS Code). It opens in your browser.
"""

import io
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _bootstrap():
    """Pressing Run on this file: install missing packages, then relaunch under Streamlit."""
    for pkg in ("numpy", "scipy", "pandas", "matplotlib", "streamlit", "reportlab", "pypdf"):
        try:
            __import__(pkg)
        except ImportError:
            print(f"Installing {pkg} ...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", pkg])
    from streamlit import runtime
    if not runtime.exists():
        print("Starting the interface in your browser (http://localhost:8501). Stop with the VS Code stop button.",
              flush=True)
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()),
                        "--browser.gatherUsageStats", "false"], cwd=str(HERE))
        sys.exit(0)


if __name__ == "__main__":
    _bootstrap()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from lora_mrsim import conformance as cfm, reports as rpt, ingest, descriptor as dsc
import lora_mrsim as _pkg
from lora_mrsim import params as prm, profiles, provenance as pv, whatif, libraries
_LIB_KEYS, _LIB_ERRORS = libraries.load_saved()        # user-defined libraries join the built-in ones
from lora_mrsim.calibrate import calibrate_bench
from lora_mrsim.runio import load_run_files, folder_files
from lora_mrsim.receiver import SX1276Receiver
from lora_mrsim.scoring import validate, validate_reported_values, validate_completion, split_locations

PROFILE_DIR = HERE / "profiles"
PROFILE_DIR.mkdir(exist_ok=True)
RECIPE_DIR = HERE / "recipes"
RECIPE_DIR.mkdir(exist_ok=True)
C_M, C_B, C_T = "#1f5fa8", "#d9822b", "#555555"
BW_CHOICES = {"62.5 kHz": 62.5e3, "125 kHz": 125e3, "250 kHz": 250e3, "500 kHz": 500e3}
CR_CHOICES = {"4/5": 1, "4/6": 2, "4/7": 3, "4/8": 4}
from lora_mrsim.drivers import DRIVERS as _DRIVER_TABLE
DRIVERS = list(_DRIVER_TABLE)          # built-in libraries plus any saved user-defined ones

st.set_page_config(page_title="SX1276 LoRa simulator", layout="wide")
st.title("Mechanism-resolved SX1276 LoRa simulator")
st.caption("Predicts what the receiver reports (RSSI, SNR, packet fate), not only the power at its antenna. "
           "Orange = conventional simulator convention (RSSI = input power, hard threshold).")

if "profile" not in st.session_state:
    st.session_state.profile = None


# =============================================================================
# sidebar: scenario
# =============================================================================
def sidebar():
    sb = st.sidebar
    sb.header("Radio")
    sc = {}
    sc["sf"] = sb.selectbox("Spreading factor", list(range(7, 13)), index=0)
    sc["bw_hz"] = BW_CHOICES[sb.selectbox("Bandwidth", list(BW_CHOICES), index=1)]
    sc["cr"] = CR_CHOICES[sb.selectbox("Coding rate", list(CR_CHOICES), index=0)]
    sc["payload_bytes"] = sb.number_input("Payload (bytes)", 1, 255, 47)
    sc["tx_power_dbm"] = sb.number_input("Transmit power (dBm)", -10.0, 30.0, 14.0, 0.5)
    sc["freq_hz"] = sb.number_input("Carrier (MHz)", 400.0, 1000.0, 868.1, 0.1) * 1e6

    sb.header("Receiver")
    sc["silicon"] = sb.selectbox("Silicon", ["SX1276", "SX1262"])
    sc["driver"] = sb.selectbox("Driver / library", DRIVERS, index=0, disabled=sc["silicon"] == "SX1262")
    files = ["(defaults)"] + sorted(p.name for p in PROFILE_DIR.glob("*.json"))
    if st.session_state.profile is not None:
        files.insert(1, "(trained in this session)")
    choice = sb.selectbox("Parameter profile", files)
    if choice == "(trained in this session)":
        sc["profile"] = st.session_state.profile
    elif choice != "(defaults)":
        sc["profile"] = profiles.load(PROFILE_DIR / choice)
    sc["unit_offset_db"] = sb.number_input("Board RSSI offset (dB)", -10.0, 10.0, 0.0, 0.5)
    sc["rx_crystal_ppm"] = sb.number_input("Receiver crystal error (ppm)", -50.0, 50.0, 0.0, 1.0)
    sc["tx_crystal_ppm"] = sb.number_input("Transmitter crystal error (ppm)", -50.0, 50.0, 0.0, 1.0)

    sb.header("Environment")
    if sb.checkbox("External noise / interference"):
        sc["external_noise_dbm"] = sb.number_input("In-band level at antenna (dBm)", -140.0, -60.0, -115.0, 1.0)
    if sb.checkbox("Temperature effect"):
        sc["temp_c"] = sb.number_input("Board temperature, TX and RX (degC)", -20.0, 85.0, 50.0, 1.0,
                                       help="Reference 25 degC. Applied to the distance view only.")
        src = sb.selectbox("Link coefficient source", list(whatif.TEMPERATURE_PRESETS) + ["Custom"])
        if src == "Custom":
            sc["link_temp_coef"] = sb.number_input("Link RSSI coefficient (dB/degC)", -0.5, 0.0, -0.08, 0.005)
        else:
            sc["link_temp_coef"] = whatif.TEMPERATURE_PRESETS[src]
            sb.caption(f"{sc['link_temp_coef']:+.3f} dB/degC, measured with TX and RX heated together "
                       "(Boano, Cattani and Roemer, SENSORNETS 2018). Not split by side; noise floor not measured.")
        sc["nf_temp_coef"] = sb.number_input("Extra noise-figure coefficient (dB/degC, assumed)", 0.0, 0.2, 0.0, 0.005,
                                             help="No measured value. Leave 0 unless exploring.")

    sb.header("Propagation")
    sc["path_loss_model"] = sb.selectbox("Path-loss model", ["log_distance", "okumura_hata", "free_space"])
    if sc["path_loss_model"] == "log_distance":
        sc["pl_exponent"] = sb.number_input("Exponent n", 1.5, 6.0, 3.0, 0.1)
        sc["pl0_db"] = sb.number_input("Loss at 1 m (dB)", 20.0, 80.0, 40.0, 0.5)
    elif sc["path_loss_model"] == "okumura_hata":
        sc["hb_m"] = sb.number_input("Gateway height (m)", 1.0, 200.0, 30.0)
        sc["hm_m"] = sb.number_input("Node height (m)", 0.5, 10.0, 1.5)
        sc["hata_env"] = sb.selectbox("Environment", ["urban_small", "urban_large", "suburban", "rural"])
    sc["tx_gain_db"] = sb.number_input("TX antenna gain (dBi)", -10.0, 15.0, 0.0, 0.5)
    sc["rx_gain_db"] = sb.number_input("RX antenna gain (dBi)", -10.0, 15.0, 0.0, 0.5)
    sc["cable_loss_db"] = sb.number_input("Cable/connector loss (dB)", 0.0, 20.0, 0.0, 0.5)
    sc["extra_loss_db"] = sb.number_input("Extra loss: walls, body (dB)", 0.0, 60.0, 0.0, 1.0)
    sc["shadow_sigma_db"] = sb.number_input("Shadowing SD (dB)", 0.0, 15.0, 6.0, 0.5)
    sc["fading"] = sb.selectbox("Fading", ["rayleigh", "nakagami", "rician", "none"])
    if sc["fading"] == "nakagami":
        sc["nakagami_m"] = sb.number_input("Nakagami m", 0.5, 20.0, 2.0, 0.5)

    sb.header("Evaluation")
    sc["attempts"] = sb.slider("Attempts per point", 100, 2000, 400, 100)
    sc["d_min_m"], sc["d_max_m"] = sb.select_slider("Distance range (m)", options=[10, 20, 50, 100, 200, 500, 1000,
                                                    2000, 5000, 10000, 20000, 50000], value=(20, 20000))
    sc["seed"] = sb.number_input("Random seed", 0, 10**6, 1)
    return sc


SC = sidebar()


@st.cache_data(show_spinner="Simulating...")
def run_eval(sc_json):
    return whatif.evaluate(json.loads(sc_json))


def sc_key(sc):
    return json.dumps(sc, sort_keys=True, default=str)


def fig_input(curves, title_suffix=""):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, r in curves.items():
        ci = r["vs_input"]
        ax[0].plot(ci["P_in"], ci["delivery"], lw=1.6, label=name)
        ax[1].plot(ci["P_in"], ci["rssi"], lw=1.6, label=name)
    ci = next(iter(curves.values()))["vs_input"]
    ax[0].plot(ci["P_in"], ci["base_delivery"], ls="--", color=C_B, label="conventional")
    ax[1].plot(ci["P_in"], ci["P_in"], ls="--", color=C_B, label="conventional (RSSI = input)")
    ax[0].set(xlabel="Input power at antenna (dBm)", ylabel="Valid-decode fraction", title="Delivery" + title_suffix)
    ax[1].set(xlabel="Input power at antenna (dBm)", ylabel="Mean reported RSSI, decoded (dBm)", title="Reported RSSI" + title_suffix)
    for a in ax:
        a.grid(alpha=0.3); a.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return fig


def fig_distance(curves):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, r in curves.items():
        cd = r["vs_distance"]
        ax[0].semilogx(cd["distance_m"], cd["delivery"], lw=1.6, label=name)
        ax[1].semilogx(cd["distance_m"], cd["rssi"], lw=1.6, label=name)
    cd = next(iter(curves.values()))["vs_distance"]
    ax[0].semilogx(cd["distance_m"], cd["base_delivery"], ls="--", color=C_B, label="conventional")
    ax[1].semilogx(cd["distance_m"], cd["base_rssi"], ls="--", color=C_B, label="conventional")
    ax[1].semilogx(cd["distance_m"], cd["mean_input"], ls=":", color=C_T, label="true mean input")
    ax[0].set(xlabel="Distance (m)", ylabel="Delivery (coverage average)", title="Delivery vs distance")
    ax[1].set(xlabel="Distance (m)", ylabel="Mean reported RSSI, decoded (dBm)", title="Reported RSSI vs distance")
    for a in ax:
        a.grid(alpha=0.3, which="both"); a.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return fig


def fig_energy(curves):
    fig, ax = plt.subplots(1, 1, figsize=(5.2, 3.4))
    for name, r in curves.items():
        cd = r["vs_distance"]
        e = cd["energy per delivered packet (mJ)"].replace(np.inf, np.nan)
        ax.loglog(cd["distance_m"], e, lw=1.6, label=name)
    ax.set(xlabel="Distance (m)", ylabel="TX energy per delivered packet (mJ)",
           title="Energy per delivered packet (retransmit until delivered)")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return fig


def fmt(v):
    if isinstance(v, float):
        return "∞" if not np.isfinite(v) else f"{v:,.2f}"
    return str(v)


def pdf_bytes_conf(crep):
    return crep.to_pdf(version=getattr(_pkg, "__version__", ""))


def register(key, title, **kw):
    st.session_state.setdefault("report_store", {})[key] = rpt.item(title, kw.pop("kind", "table"), **kw)


def show_conformance(crep, key):
    register(f"conformance_{key}", f"Conformance with theory: {crep.name} ({key})", kind="conformance", conformance=crep)
    col = {"TRAIN": "green", "TRAIN_LEARN": "orange", "ABOVE_FLOOR": "orange", "SPLIT": "red", "REFUSE": "red"}[crep.verdict]
    st.markdown(f"Conformance with theory: :{col}[**{crep.verdict}**] — {cfm.VERDICT_TEXT[crep.verdict]}")
    for r_ in crep.reasons:
        st.write("• " + r_)
    t = crep.table()
    st.dataframe(t[["config", "layer", "description", "value", "theory", "departure", "u", "n", "inner", "outer",
                    "status", "note"]].round(3), hide_index=True)
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download conformance report (PDF)", pdf_bytes_conf(crep), f"conformance_{key}.pdf",
                       key=f"cfp_{key}", mime="application/pdf")
    c2.download_button("Download conformance report (HTML)", crep.to_html(), f"conformance_{key}.html", key=f"cfh_{key}")
    c3.download_button("Download conformance report (JSON)", crep.to_json(), f"conformance_{key}.json", key=f"cfj_{key}")


def document_ui(key):
    """Optional paper or data descriptor. Returns ({item: accepted value with page and quote}, Document or None)."""
    up = st.file_uploader("Accompanying paper or data descriptor (optional: PDF, TXT, MD or HTML)",
                          type=["pdf", "txt", "md", "html", "htm"], key=f"{key}_doc")
    st.session_state[f"{key}_doc_chain"] = None
    st.session_state[f"{key}_doc_heights"] = None
    if up is None:
        return {}, None
    try:
        doc = dsc.read_document(up.name, up.getvalue())
    except ValueError as e:
        st.error(str(e))
        return {}, None
    props = dsc.extract(doc)
    st.caption(f"{doc.name}: {len(doc.pages)} page(s); DOI {doc.doi or 'not found'}; SHA-256 {doc.sha256[:16]}…")
    if doc.scanned:
        st.warning("The PDF has little or no extractable text (a scan?). Nothing can be read from it; "
                   "the app asks for what it needs instead.")
        return {}, doc
    if not props:
        st.info("No radio settings, hardware or firmware found in the document.")
        return {}, doc
    acc = {}
    with st.expander("Found in the document (accept what applies; data columns always take precedence)",
                     expanded=True):
        st.dataframe(dsc.table(props), hide_index=True)
        cc = st.columns(4)
        for i, item in enumerate(("sf", "bw_hz", "freq_hz", "tx_power_dbm")):
            if item not in props:
                continue
            p_ = props[item]
            opts_ = ["(don't use)"] + [dsc.fmt_value(item, v) for v in p_.values]
            ch = cc[i].selectbox(f"Use {dsc.LABELS[item].lower()}", opts_, index=1 if p_.single else 0,
                                 key=f"{key}_docuse_{item}")
            if ch != "(don't use)":
                v = p_.values[opts_.index(ch) - 1]
                acc[item] = {"value": v, "page": p_.page, "quote": p_.quote, "document": doc.name}
        hd = {}
        for item, k_ in (("gateway_height_m", "gateway_m"), ("node_height_m", "node_m")):
            if item in props and props[item].single and st.checkbox(
                    f"Use {dsc.LABELS[item].lower()}: {props[item].values[0]:g} m (page {props[item].page})",
                    value=True, key=f"{key}_docuse_{item}"):
                hd[k_] = (float(props[item].values[0]), props[item].page)
        st.session_state[f"{key}_doc_heights"] = hd
        hw = props.get("receiver_hardware")
        fw = props.get("firmware")
        if hw or fw:
            model = ", ".join((hw.values if hw else []) + (fw.values if fw else []))
            ev = "; ".join(f'"{p_.quote}" ({doc.name}, page {p_.page})' for p_ in (hw, fw) if p_)
            st.session_state[f"{key}_doc_chain"] = {"model": model, "evidence": ev + (f"; DOI {doc.doi}" if doc.doi else "")}
            st.caption("Hardware and firmware named in the document are offered as evidence for a declared "
                       "reporting chain. A declared chain stays DECLARED; it is never IDENTIFIED.")
    return acc, doc


def intake_ui(raw, key, mode, rssi_is_register=False, require_snr=False):
    """
    Shared dataset intake. Columns are detected automatically; the user is asked only for what detection
    could not settle. Returns an ingest.Intake; its frame is None while anything required is open.
    """
    fdoc, doc = document_ui(key)
    auto = ingest.detect(raw, mode=mode, rssi_is_register=rssi_is_register, require_snr=require_snr,
                         from_document=fdoc)
    opts = ["(auto)", ingest.NONE] + list(raw.columns)
    shown = [k for k, it in auto.items.items()
             if it.required or it.column not in (ingest.NONE, "") or it.status in ("ambiguous", "implausible")
             or k in ("snr", "location_id", "block", "order")]
    ov = {}
    with st.expander("Detected columns (change any line)",
                     expanded=any(auto.items[k].status in ("ambiguous", "implausible") for k in shown)):
        st.caption("'(auto)' keeps the automatic choice. Choose '(none)' to drop a wrongly matched column; "
                   "the item is then asked for below if it is needed.")
        cc = st.columns(4)
        for i, k in enumerate(shown):
            it = auto.items[k]
            ch = cc[i % 4].selectbox(f"{it.label} — auto: {it.column or '(none)'}", opts, key=f"{key}_ov_{k}")
            if ch != "(auto)":
                ov[k] = ch
    first = ingest.detect(raw, mode=mode, overrides=ov, rssi_is_register=rssi_is_register, require_snr=require_snr,
                          from_document=fdoc)
    sup = {}
    # what an empty RSSI record means: asked whenever the file has empty records and no decoded flag
    dec_it = first.items.get("decoded")
    if dec_it is not None and dec_it.column in ("", ingest.NONE) and (
            dec_it.status == "missing" or st.session_state.get(f"{key}_empty", "(choose)") != "(choose)"):
        meaning = st.selectbox(
            "What does an empty RSSI record mean? (from the paper or the logger design)",
            ["(choose)", "Received packets only: the file has no lost-packet records",
             "One-way transmission attempts: empty = packet not received",
             "Request-reply exchanges: empty = exchange not completed (uplink or downlink)"], key=f"{key}_empty",
            help="A request-reply logger leaves a slot empty when either the request or the reply was lost; such a "
                 "file gives no one-way loss rate.")
        if meaning != "(choose)":
            sup["scope"] = {"Received": "received", "One-way": "attempts", "Request-reply": "exchange"}[meaning.split()[0]]
    # numbered RSSI/SNR columns that do not line up
    issues = first.wide_issues
    if issues:
        st.warning("Numbered RSSI and SNR columns do not line up:  \n" + "  \n".join(
            f"slot {i['slot']}: {i['problem']}" for i in issues))
        al = st.columns([2, 1])
        excl = al[0].multiselect("Slots to exclude", sorted({i["slot"] for i in issues}), key=f"{key}_xslots")
        ok_ = al[1].checkbox("I have reviewed the flagged slots", key=f"{key}_slots_ok")
        if excl:
            sup["exclude_slots"] = excl
        if ok_:
            sup["slots_resolved"] = True
    if first.dropped.get("reshaped"):
        dm_txt = st.text_input("Slot-to-device mapping from the paper (optional), e.g. 1,5=A; 2,6=B; 3,7=C; 4,8=D",
                               key=f"{key}_devmap",
                               help="Which radio sent each numbered packet column. Slots of one device share its "
                                    "board offset; the report lists the offset of each device.")
        try:
            dm = ingest.parse_device_map(dm_txt)
            if dm:
                sup["device_map"] = dm
        except ValueError as e:
            st.error("Slot-to-device mapping: " + str(e))
    head = st.empty()
    if first.blocking:
        for it in first.blocking:
            if it.key == "sf" and it.status == "missing":
                v = st.selectbox("Spreading factor for the whole file", ["(choose)"] + list(range(6, 13)), key=f"{key}_s_sf")
                if v != "(choose)":
                    sup["sf"] = v
            elif it.key == "bw_hz" and it.status == "missing":
                v = st.selectbox("Bandwidth for the whole file", ["(choose)"] + list(BW_CHOICES), key=f"{key}_s_bw")
                if v != "(choose)":
                    sup["bw_hz"] = BW_CHOICES[v]
            elif it.key == "freq_hz" and it.status == "missing":
                v = st.text_input("Carrier frequency for the whole file (MHz)", "", key=f"{key}_s_f",
                                  placeholder="e.g. 868.1")
                try:
                    if v.strip():
                        sup["freq_hz"] = float(v) * 1e6
                except ValueError:
                    st.error("Frequency must be a number in MHz.")
            elif it.key == "distance_m" and "coordinates" in it.candidates:
                st.write(f"**{it.label}:** {it.note}.")
                g = st.columns(3)
                la = g[0].text_input("Gateway latitude (deg)", "", key=f"{key}_s_glat")
                lo = g[1].text_input("Gateway longitude (deg)", "", key=f"{key}_s_glon")
                al = g[2].text_input("Gateway altitude (m, optional)", "", key=f"{key}_s_galt")
                try:
                    if la.strip() and lo.strip():
                        sup["gateway"] = {"lat": float(la), "lon": float(lo), "alt": float(al) if al.strip() else None}
                except ValueError:
                    st.error("Gateway position must be numbers.")
            elif it.key in ("decoded", "slot_alignment"):
                st.error(f"**{it.label}**: {it.note}. Answer above.")
            elif it.key == "tx_power_dbm" and it.can_supply and it.status == "missing":
                v = st.text_input("Transmit power for the whole file (dBm)", "", key=f"{key}_s_tx")
                try:
                    if v.strip():
                        sup["tx_power_dbm"] = float(v)
                except ValueError:
                    st.error("Transmit power must be a number in dBm.")
            else:
                why = {"ambiguous": "several columns match", "implausible": "the matched column fails the "
                       "plausibility test", "missing": "no column matches"}.get(it.status, it.status)
                hint = "It is a measurement and cannot be typed by hand; " if not it.can_supply else ""
                nt = (" " + it.note.rstrip(".") + ".") if it.note else ""
                st.error(f"**{it.label}**: {why}.{nt} {hint}choose the right column under 'Detected columns'.")
    res = ingest.detect(raw, mode=mode, overrides=ov, supplied=sup, from_document=fdoc,
                        rssi_is_register=rssi_is_register,
                        require_snr=require_snr)
    if first.blocking:
        if res.ok:
            head.success("Missing information supplied. Values you typed are labelled 'user-supplied' in every report.")
        else:
            head.warning("Missing information. The automatic procedure could not settle the items below. "
                         "Values you type are labelled 'user-supplied' in every report.")
    if doc is not None:
        res.document = doc.info()
        hd = st.session_state.get(f"{key}_doc_heights") or {}
        if hd:
            base = dict(res.heights or {"gateway_m": 1.5, "node_m": 1.5, "note": ""})
            notes = []
            for k_, (v_, pg) in hd.items():
                base[k_] = v_
                notes.append(f"{k_.replace('_m', '')} {v_:g} m from the document, page {pg}")
            base["note"] = "; ".join(notes) + (f"; otherwise {base['note']}" if base.get("note") else "")
            res.heights = base
    for c_ in res.conflicts:
        st.error("Data and document disagree. " + c_ + ". The data column is used; the conflict is reported.")
    t = res.table()
    st.dataframe(t, hide_index=True)
    if res.dropped:
        if res.dropped.get("reshaped"):
            st.info("Reshaped: " + res.dropped["reshaped"] + ".")
        aside = {k: v for k, v in res.dropped.items() if k != "reshaped"}
        if aside:
            st.caption("Rows set aside: " + ", ".join(f"{k} ({v})" for k, v in aside.items()) + ".")
    if res.frame is not None and len(res.frame):
        cfgs = list(ingest.split_configs(res.frame))
        st.caption("Radio configurations: " + ", ".join(
            ingest.config_label(*k) + f" (n={len(p)})" for k, p in cfgs))
    if not res.ok:
        st.info("Complete the items above to continue.")
        res.confirmed = False
        return res
    # how the importer interpreted the dataset; a fit is allowed only after the user has confirmed it
    st.markdown("**How the dataset was interpreted**")
    c1, c2 = st.columns([1, 2])
    c1.dataframe(pd.DataFrame({"count": list(res.counts), "value": [str(v) for v in res.counts.values()]}),
                 hide_index=True)
    pa = ingest.permitted_analyses(res)
    c2.markdown("Outcome: **" + ingest.OUTCOME_LABEL.get(res.outcome, res.outcome) + "**")
    c2.dataframe(pd.DataFrame([{"analysis": k, "allowed": "yes" if v[0] else "no", "why": v[1]}
                               for k, v in pa.items()]), hide_index=True)
    sig = hashlib.sha256(json.dumps([res.outcome, res.counts, sorted(res.provenance().keys())],
                                    default=str).encode()).hexdigest()[:10]
    res.confirmed = st.checkbox("I have checked this interpretation (counts, outcome, permitted analyses)",
                                key=f"{key}_confirm_{sig}")
    if not res.confirmed:
        st.info("Confirm the interpretation to enable the check and the fit.")
    return res


CUSTOM_LABEL = "(not documented)"


def chain_form_ui(key, allow_unstated=True):
    """
    Declared reporting chain, stage by stage: receiver hardware, firmware conversion, calibration and export
    processing, each with its own evidence. Returns (chain name or None, a, b, problem, stages).
    The chain name is the firmware conversion followed by the calibration and export steps; with no firmware
    conversion documented, nothing can be tested record by record (chain name None).
    """
    dch = st.session_state.get(f"{key}_doc_chain") or {}
    st.markdown("**Reporting chain, stage by stage** (give evidence for each stage that is documented)")
    stages = {}
    c = st.columns([1, 2])
    hw = c[0].text_input("1. Receiver hardware (the radio that measured)", dch.get("model", ""), key=f"{key}_st_hw",
                         placeholder="e.g. RFM95W end device (SX1276)")
    hw_ev = c[1].text_input("Evidence for the hardware", dch.get("evidence", ""), key=f"{key}_ev_hw")
    stages["receiver hardware"] = (hw.strip(), hw_ev.strip())
    bases = [k for k, v in pv.CHAINS.items() if not v.get("declare_only")]
    c = st.columns([1, 2])
    base = c[0].selectbox("2. Firmware conversion (register to reported RSSI/SNR)", [CUSTOM_LABEL] + bases,
                          key=f"{key}_cbase", format_func=lambda k: k if k == CUSTOM_LABEL else pv.CHAINS[k]["label"])
    fw_ev = c[1].text_input("Evidence for the firmware conversion", key=f"{key}_ev_fw")
    stages["firmware conversion"] = ("" if base == CUSTOM_LABEL else pv.CHAINS[base]["label"], fw_ev.strip())
    c = st.columns([1, 2])
    cal_txt = c[0].text_area("3. Calibration steps (one per line)", key=f"{key}_cal", height=90,
                             placeholder="esp\ninverse a=28.5 b=0.83", help=pv.STEP_HELP)
    cal_ev = c[1].text_area("Evidence for the calibration", key=f"{key}_ev_cal", height=90)
    c = st.columns([1, 2])
    exp_txt = c[0].text_area("4. Export processing steps (one per line)", key=f"{key}_exp", height=90,
                             placeholder="esp_to_rssi\nround q=1", help=pv.STEP_HELP)
    exp_ev = c[1].text_area("Evidence for the export processing", key=f"{key}_ev_exp", height=90)
    with st.expander("Step syntax"):
        st.code(pv.STEP_HELP)
    problem = ""
    try:
        cal = pv.parse_steps(cal_txt)
        exp = pv.parse_steps(exp_txt)
    except ValueError as e:
        st.error(str(e))
        cal, exp, problem = [], [], "steps not valid"
    stages["calibration"] = (pv.steps_text(cal), cal_ev.strip())
    stages["export processing"] = (pv.steps_text(exp), exp_ev.strip())
    name = None
    if base != CUSTOM_LABEL and not problem:
        name = pv.custom_chain(base, cal + exp) if (cal or exp) else base
        if cal or exp:
            with st.expander("Preview: what stages 2-4 make of typical readings (check that it looks like the archive)",
                             expanded=False):
                st.dataframe(pv.preview_steps(base, cal + exp).round(2), hide_index=True)
    rows = []
    for stg, (val, ev) in stages.items():
        rows.append({"stage": stg, "stated": val or "not stated",
                     "documented": "yes" if (val and ev) else ("stated without evidence" if val else "no"),
                     "evidence": ev})
    rows.append({"stage": "record-level agreement", "stated": "tested when the check runs" if name else
                 "cannot be tested: firmware conversion not documented", "documented": "", "evidence": ""})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    if name is None and not problem:
        st.caption("Without a documented firmware conversion the chain is declared but not verified. Prediction of the "
                   "recorded RSSI and SNR (archived values) remains available.")
    if (cal or exp) and base == CUSTOM_LABEL:
        st.warning("Calibration or export steps need the firmware conversion they start from.")
    if not allow_unstated and name is None and not problem:
        problem = "state the firmware conversion"
    st.session_state[f"{key}_stages"] = stages
    return name, 0.0, 1.0, problem, stages


def stages_evidence(stages):
    """One evidence text for the certificate; empty when no stage is documented."""
    parts = [f"{k}: {v}" + (f" [evidence: {e}]" if e else " [no evidence]") for k, (v, e) in stages.items() if v]
    has_ev = any(e for _, (v, e) in stages.items() if v)
    return "; ".join(parts) if has_ev else ""

_NOT_RECIPE = ("chk_csv", "chk_doc", "chk_bench", "field", "trn_doc", "chk_report", "chk_devoff", "chk_chain_failed")


def _recipe_widgets(prefixes):
    out = {}
    for k, v in st.session_state.items():
        if not isinstance(k, str) or not k.startswith(prefixes) or k in _NOT_RECIPE or "_go" in k:
            continue
        if k.endswith(("_doc_chain", "_doc_heights", "_custom_desc")) or k.startswith(("rpb_", "pdf_")):
            continue
        if isinstance(v, (str, int, float, bool)) and not isinstance(v, np.generic):
            out[k] = v
    return out


def recipe_ui(prefixes, file_name, data, tab):
    """
    Layout recipe: every choice made for this file (columns, empty-cell meaning, slot-to-device mapping, values
    typed or taken from the paper, declared chain and the authors' steps, propagation theory). Saved under the
    file's SHA-256, reloaded automatically the next time the same file is opened, and downloadable for publication.
    """
    sha = hashlib.sha256(data).hexdigest()
    path = RECIPE_DIR / f"{tab}_{sha[:16]}.json"
    flag = f"recipe_applied_{tab}"

    def apply(rec, origin):
        if rec.get("sha256") not in (None, sha):
            st.warning(f"The recipe ({origin}) was written for another file (SHA-256 {str(rec.get('sha256'))[:16]}); "
                       "applied anyway, check every line.")
        for k, v in (rec.get("widgets") or {}).items():
            try:
                st.session_state[k] = v
            except Exception:
                pass
        st.session_state[flag] = sha
        st.session_state[f"{flag}_origin"] = origin

    if path.exists() and st.session_state.get(flag) != sha:
        apply(json.loads(path.read_text(encoding="utf-8")), f"saved recipe {path.name}")
        st.rerun()
    with st.expander("Layout recipe (save once, reload with the file)", expanded=False):
        if st.session_state.get(flag) == sha:
            st.caption("Loaded: " + st.session_state.get(f"{flag}_origin", ""))
        rec = {"lora_mrsim": getattr(_pkg, "__version__", ""), "file": file_name, "sha256": sha, "tab": tab,
               "saved_utc": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
               "inputs": (st.session_state.chk_report.inputs if tab == "check" and "chk_report" in st.session_state
                          and st.session_state.chk_report.inputs else None),
               "widgets": _recipe_widgets(prefixes)}
        r1, r2, r3 = st.columns(3)
        if r1.button("Save recipe for this file", key=f"recipe_save_{tab}"):
            path.write_text(json.dumps(profiles.to_jsonable(rec), indent=2, default=str), encoding="utf-8")
            st.session_state[flag] = sha
            st.success(f"Saved as recipes/{path.name}. It loads by itself when this file is opened again.")
        r2.download_button("Download recipe (JSON)", json.dumps(profiles.to_jsonable(rec), indent=2, default=str),
                           f"recipe_{tab}_{sha[:16]}.json", key=f"recipe_dl_{tab}")
        up = r3.file_uploader("Load a recipe", type="json", key=f"recipe_up_{tab}")
        if up is not None and st.session_state.get(f"{flag}_upid") != up.file_id:
            st.session_state[f"{flag}_upid"] = up.file_id
            apply(json.loads(up.getvalue()), f"uploaded {up.name}")
            st.rerun()
        st.caption("The recipe holds every choice made for this file and its SHA-256. Publish it with the paper so "
                   "anyone can read the archive the same way. Attach the paper again if values came from it.")


def theory_ui(key, heights=None):
    """Propagation theory for the conformance check. Fix it from the site before looking at the result."""
    st.caption("Choose the propagation theory from the site (urban gateway on a mast: Okumura-Hata or 3GPP UMa), "
               "before running the check. Trying theories until one passes makes the check meaningless.")
    names = list(cfm.PROPAGATION_THEORIES)
    c = st.columns(4)
    th = c[0].selectbox("Propagation theory", names, format_func=lambda k: cfm.PROPAGATION_THEORIES[k], key=f"{key}_pt")
    hg = float(heights["gateway_m"]) if heights else 1.5
    hn = float(heights["node_m"]) if heights else 1.5
    needs_h = th not in ("free_space", "log_distance", "dual_slope")
    h_n = c[1].number_input("Node antenna height (m)", 0.1, 500.0, hn, 0.1, key=f"{key}_hn", disabled=not needs_h)
    h_g = c[2].number_input("Gateway antenna height (m)", 0.1, 500.0, hg, 0.1, key=f"{key}_hg", disabled=not needs_h)
    if heights and needs_h:
        st.caption("Heights suggested from the file's altitudes: " + heights["note"] + ". Correct them if you know better.")
    n_t, params = None, None
    if th == "log_distance":
        n_t = c[3].number_input("Theory exponent n", 1.5, 6.0, 3.0, 0.1, key=f"{key}_nt")
    elif th == "dual_slope":
        q = st.columns(3)
        params = {"n1": q[0].number_input("Exponent before the breakpoint", 1.5, 6.0, 2.0, 0.1, key=f"{key}_n1"),
                  "n2": q[1].number_input("Exponent beyond the breakpoint", 1.5, 8.0, 4.0, 0.1, key=f"{key}_n2"),
                  "d_bp_m": q[2].number_input("Breakpoint (m)", 1.0, 1e5, 100.0, 10.0, key=f"{key}_bp")}
    elif th.startswith("3gpp_rma"):
        q = st.columns(2)
        params = {"building_h_m": q[0].number_input("Average building height (m)", 5.0, 50.0, 5.0, 1.0, key=f"{key}_bh"),
                  "street_w_m": q[1].number_input("Average street width (m)", 5.0, 50.0, 20.0, 1.0, key=f"{key}_sw")}
    return th, h_n, h_g, n_t, params


tab_link, tab_whatif, tab_check, tab_train, tab_reports, tab_params, tab_theory = st.tabs(
    ["Link explorer", "What-if", "Check a dataset", "Train with real data", "Reports", "Parameters", "Theory"])

# =============================================================================
# 1. link explorer
# =============================================================================
with tab_link:
    res = run_eval(sc_key(SC))
    s = res["summary"]
    c = st.columns(6)
    c[0].metric("Time on air", f"{s['time on air (ms)']:.1f} ms",
                help=f"TX energy {s['TX energy per packet (mJ)']:.2f} mJ per packet at {s['TX current (mA)']:.0f} mA")
    c[1].metric("50 % threshold", f"{s['50% threshold (dBm)']:.1f} dBm")
    c[2].metric("Max path loss", f"{s['max path loss (dB)']:.1f} dB")
    c[3].metric("RSSI-blind band", f"{s['RSSI-blind band (dB)']:.1f} dB",
                help="Input range where packets decode but RSSI changes < 0.5 dB per dB")
    c[4].metric("Range, 50 % delivery", fmt(s["range at 50% delivery (m)"]) + " m")
    c[5].metric("Conventional range", fmt(s["conventional range at 50% (m)"]) + " m")
    e = st.columns(4)
    e[0].metric("TX energy per packet", f"{s['TX energy per packet (mJ)']:.2f} mJ")
    e[1].metric("Energy per delivered packet, 50 % range", f"{s['energy per delivered packet at 50% range (mJ)']:.2f} mJ")
    e[2].metric("Coding-rate gain", f"{s['coding-rate gain (dB)']:.2f} dB",
                help="Payload-stage threshold reduction from Hamming correction (CR 4/7, 4/8). "
                     "Literature value (IDLab BER fits), not yet calibrated.")
    e[3].metric("Payload RSSI offset", f"{s['payload RSSI offset (dB)']:+.2f} dB",
                help="Short packets read low in packet RSSI. Measured in Bucharest run E1 (RFM95_A).")
    _f1, _f2, _f3 = fig_input({"metrology-aware": res}), fig_distance({"metrology-aware": res}), fig_energy({"metrology-aware": res})
    st.pyplot(_f1); st.pyplot(_f2); st.pyplot(_f3)
    register("link_explorer", "Link explorer: sidebar scenario", kind="figure",
             df=pd.DataFrame([{k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in s.items()}]).T
                .reset_index().rename(columns={"index": "quantity", 0: "value"}),
             text="Scenario: " + json.dumps({k: v for k, v in SC.items() if k != "profile"}, default=str),
             images=[rpt.fig_png(f) for f in (_f1, _f2, _f3)])
    with st.expander("All link figures"):
        st.dataframe(pd.DataFrame([{k: fmt(v) for k, v in s.items()}]).T.rename(columns={0: "value"}))
    d1, d2 = st.columns(2)
    d1.download_button("Download curves vs input (CSV)", res["vs_input"].to_csv(index=False), "curves_vs_input.csv")
    d2.download_button("Download curves vs distance (CSV)", res["vs_distance"].to_csv(index=False), "curves_vs_distance.csv")

# =============================================================================
# 2. what-if
# =============================================================================
with tab_whatif:
    st.subheader("Compare the sidebar scenario with variants")
    mode = st.radio("Mode", ["Named variants", "Sweep one setting", "Compare libraries"], horizontal=True)
    settable = list(whatif.SETTING_LABELS)
    if mode == "Named variants":
        variants = {}
        for i in range(3):
            cols = st.columns([2, 3, 2])
            on = cols[0].checkbox(f"Variant {i + 1}", value=(i == 0), key=f"v_on{i}")
            key = cols[1].selectbox("Setting", settable, index=settable.index(["driver", "external_noise_dbm", "sf"][i]),
                                    format_func=lambda k: whatif.SETTING_LABELS[k], key=f"v_key{i}")
            default = {"driver": "RADIOHEAD", "external_noise_dbm": "-110", "sf": "12"}.get(key, "")
            val = cols[2].text_input("Value", value=default, key=f"v_val{i}")
            if on and val != "":
                try:
                    parsed = json.loads(val) if key not in ("driver", "silicon", "fading") else val
                except json.JSONDecodeError:
                    parsed = val
                variants[f"{whatif.SETTING_LABELS[key]} = {val}"] = {key: parsed}
        if st.button("Run comparison", type="primary"):
            tab, results = whatif.compare(SC, variants)
            st.session_state.wi = (tab, results)
        if "wi" in st.session_state:
            tab, results = st.session_state.wi
            _w = [fig_input(results), fig_distance(results), fig_energy(results)]
            register("whatif_comparison", "What-if comparison", df=tab, images=[rpt.fig_png(f) for f in _w])
            show = ["scenario", "50% threshold (dBm)", "max path loss (dB)", "RSSI-blind band (dB)",
                    "range at 90% delivery (m)", "range at 50% delivery (m)", "conventional range at 50% (m)",
                    "time on air (ms)", "coding-rate gain (dB)", "payload RSSI offset (dB)",
                    "TX energy per packet (mJ)", "energy per delivered packet at 50% range (mJ)"]
            st.dataframe(tab[show].round(2), hide_index=True)
            ch = [c for c in tab.columns if c.startswith("change:")]
            if ch:
                st.caption("Change from base")
                st.dataframe(tab[["scenario"] + ch].iloc[1:].round(2), hide_index=True)
            for f in _w:
                st.pyplot(f)
            st.download_button("Download comparison table (CSV)", tab.to_csv(index=False), "whatif_comparison.csv")
    elif mode == "Compare libraries":
        st.caption("The same input levels pass through the same receiver; only the host library differs. "
                   "Add your own library below; it is then available everywhere (sidebar, chain check, batch script).")
        for e in _LIB_ERRORS:
            st.warning("Saved library not loaded: " + e)
        all_libs = list(DRIVERS)
        cl = st.columns([4, 2, 2, 2])
        chosen = cl[0].multiselect("Libraries", all_libs, default=all_libs)
        lo = cl[1].number_input("Lowest input (dBm)", -150.0, -40.0, -130.0 + 10 * (SC["sf"] < 10), 1.0)
        hi = cl[2].number_input("Highest input (dBm)", -140.0, -20.0, -80.0, 1.0)
        stp = cl[3].number_input("Step (dB)", 0.5, 10.0, 2.0, 0.5)
        if st.button("Compare libraries", type="primary", disabled=not chosen or SC["silicon"] == "SX1262"):
            per_l, summ_l = libraries.compare_libraries(
                whatif.make_receiver(SC), sf=SC["sf"], bw_hz=SC["bw_hz"], freq_hz=SC["freq_hz"],
                levels=np.arange(lo, hi + 1e-9, stp), attempts=int(SC["attempts"]),
                n_ext=SC.get("external_noise_dbm"), rng=np.random.default_rng(SC["seed"]), libraries=chosen)
            st.session_state.libcmp = (per_l, summ_l)
        if "libcmp" in st.session_state:
            per_l, summ_l = st.session_state.libcmp
            register("library_comparison", "Library comparison", df=summ_l)
            st.dataframe(summ_l.round(2), hide_index=True)
            fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
            for lib, d in per_l.groupby("library"):
                ax[0].plot(d["P_in"], d["rssi"], ".-", ms=3, label=lib)
                ax[1].plot(d["P_in"], d["rssi_minus_raw"], ".-", ms=3, label=lib)
                ax[2].plot(d["P_in"], d["delivery"], ".-", ms=3, label=lib)
            xs = np.sort(per_l["P_in"].unique())
            ax[0].plot(xs, xs, "k:", lw=1, label="RSSI = input")
            ax[0].set(xlabel="Input power (dBm)", ylabel="Reported RSSI (dBm)")
            ax[1].set(xlabel="Input power (dBm)", ylabel="Reported RSSI minus RAW (dB)")
            ax[2].set(xlabel="Input power (dBm)", ylabel="Valid-decode fraction")
            for a in ax:
                a.grid(alpha=0.3); a.legend(fontsize=7, frameon=False)
            fig.tight_layout(); st.pyplot(fig)
            st.download_button("Download library comparison (CSV)", per_l.to_csv(index=False), "library_comparison.csv")

        with st.expander("Add or remove a library"):
            st.markdown("Write the library's reporting law in the raw registers. Names: `U` (RegPktRssiValue), "
                        "`V` (RegPktSnrValue, signed), `SNR` (= V/4), `f` (Hz), `PORT` (-157 HF, -164 LF). "
                        "Functions: `trunc floor ceil round where minimum maximum abs idiv(a,b) shr(a,n)`. "
                        "Use `idiv` for C integer division and `shr` for `>>`. Check the law against a "
                        "raw-register replay of that library before relying on it.")
            tpl = st.selectbox("Start from", list(libraries.TEMPLATES))
            t = libraries.TEMPLATES[tpl]
            a1, a2 = st.columns(2)
            lib_name = a1.text_input("Library name", "" if tpl == "Blank" else tpl.split(" (")[0], key=f"ln_{tpl}")
            lib_note = a2.text_input("Note (version, source file)", t["note"], key=f"lnote_{tpl}")
            lib_r = st.text_input("Reported RSSI =", t["rssi"], key=f"lr_{tpl}")
            lib_s = st.text_input("Reported SNR =", t["snr"], key=f"ls_{tpl}")
            b1, b2 = st.columns(2)
            lib_boost = b1.checkbox("Library leaves LNA boost on (RegLna 0x23)", value=t["lna_boost"], key=f"lb_{tpl}")
            lib_fail = b2.text_input("SFs at 125 kHz that never decode with this library (comma-separated)", "",
                                     key=f"lf_{tpl}")
            if st.button("Save library"):
                try:
                    fail = [int(x) for x in lib_fail.split(",") if x.strip()]
                    k = libraries.define_library(lib_name, lib_r, lib_s, lna_boost=lib_boost, ldro_fail_sf=fail,
                                                 note=lib_note, chain_freq_hz=SC["freq_hz"])
                    st.success(f"Saved as {k}. It is now in the sidebar, the library comparison and the chain check.")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))
            saved = libraries.load_store()
            if saved:
                st.dataframe(pd.DataFrame(saved).T[["rssi", "snr", "lna_boost", "note"]])
                rm = st.selectbox("Remove a saved library", ["(none)"] + list(saved))
                if rm != "(none)" and st.button("Remove"):
                    libraries.remove_library(rm)
                    st.rerun()
    else:
        cols = st.columns([3, 4])
        key = cols[0].selectbox("Setting to sweep", settable, index=settable.index("pl_exponent"),
                                format_func=lambda k: whatif.SETTING_LABELS[k])
        vals = cols[1].text_input("Values (comma-separated)", "2.5, 3.0, 3.5, 4.0")
        if st.button("Run sweep", type="primary"):
            parsed = []
            for v in vals.split(","):
                v = v.strip()
                try:
                    parsed.append(json.loads(v))
                except json.JSONDecodeError:
                    parsed.append(v)
            tab, results = whatif.sweep(SC, key, parsed)
            st.session_state.sw = (key, tab, results)
        if "sw" in st.session_state:
            key, tab, results = st.session_state.sw
            _ws = [fig_distance({f"{key}={k}": v for k, v in results.items()}),
                   fig_energy({f"{key}={k}": v for k, v in results.items()})]
            register("whatif_sweep", f"What-if sweep of {key}", df=tab, images=[rpt.fig_png(f) for f in _ws])
            st.dataframe(tab[[key, "50% threshold (dBm)", "max path loss (dB)", "RSSI-blind band (dB)",
                              "range at 50% delivery (m)", "conventional range at 50% (m)", "time on air (ms)",
                              "TX energy per packet (mJ)", "energy per delivered packet at 50% range (mJ)"]].round(2),
                         hide_index=True)
            for f in _ws:
                st.pyplot(f)
            st.download_button("Download sweep table (CSV)", tab.to_csv(index=False), "whatif_sweep.csv")

# =============================================================================
# 3. check a dataset against theory
# =============================================================================
with tab_check:
    st.subheader("Check a dataset against theory")
    st.caption("Compares a dataset with theoretical calculation in three layers, after the reporting chain is "
               "established: instrument (data-sheet register laws), near sensitivity (thermal noise, "
               "R = 10log10(S + N), data-sheet SNR limits) and propagation (free space, two-ray or log-distance; "
               "unit slope against known power). Nothing is trained here. The same check runs automatically "
               "before every training step.")
    with st.expander("Conformance tolerances (theory reference; fixed before assessing a dataset)"):
        st.caption("PASS within the inner tolerance, LEARN within the outer (the model learns the departure as a "
                   "calibrated term), OUT beyond. Set these before checking a dataset; they are saved in the report.")
        lim_txt = st.text_area("Tolerances (inner, outer) per metric, JSON",
                               json.dumps({k: v for k, v in cfm.DEFAULT_LIMITS.items() if v is not None}, indent=1),
                               height=260)
        try:
            st.session_state.cf_limits = {k: tuple(v) for k, v in json.loads(lim_txt).items()}
        except Exception as e:
            st.error(f"Tolerances not valid JSON: {e}")

    src_kind = st.radio("Data source", ["CSV file (one row per attempt)", "Bench run files or folders"], horizontal=True)
    if src_kind == "Bench run files or folders":
        ups_c = st.file_uploader("Bench run files", type=["csv", "txt", "json", "jsonl"], key="chk_bench",
                                 accept_multiple_files=True)
        fold_c = st.text_area("Or run folders on this computer, one per line", key="chk_folders", height=70)
        paths_c = [f.strip().strip('"') for f in fold_c.splitlines() if f.strip()]
        if (ups_c or paths_c) and st.button("Check dataset", type="primary", key="chk_go_bench"):
            try:
                files = [(u.name, u.getvalue()) for u in (ups_c or [])]
                for f in paths_c:
                    files += folder_files(f)
                att_c, info_c = load_run_files(files, noise_bw_hz=st.session_state.get("noise_bw") or None)
                st.session_state.chk_report = cfm.assess_bench(
                    att_c, limits=st.session_state.get("cf_limits"), library_lines=info_c.get("library_lines"),
                    name="runs " + ", ".join(map(str, info_c["runs"])))
            except (ValueError, KeyError) as e:
                st.error(str(e))
    else:
        upc = st.file_uploader("Dataset CSV", type="csv", key="chk_csv")
        if upc is not None:
            rawc = pd.read_csv(upc)
            recipe_ui(("chk_",), upc.name, upc.getvalue(), "check")
            st.dataframe(rawc.head(), hide_index=True)
            mode_c = st.radio("Dataset type", ["field (distance)", "fixed path (transmit-power steps)",
                                               "bench (known input power)", "archived values (describe only)"],
                              horizontal=True, key="chk_mode")
            mode_key = {"field": "field", "fixed": "fixed_path", "bench": "bench", "archived": "describe"}[mode_c.split()[0]]
            r0 = st.columns(3)
            regs = r0[0].checkbox("RSSI is the raw register U", key="chk_regs", disabled=mode_key == "describe")
            regs_v = r0[1].checkbox("SNR is the raw register V", key="chk_regs_v", disabled=mode_key == "describe")
            filt_c = r0[2].text_input("Row filter (pandas query on the file's own column names, optional)", "",
                                      key="chk_filt")
            try:
                srcc = rawc.query(filt_c) if filt_c.strip() else rawc
            except Exception as e:
                st.error(f"Row filter not valid: {e}")
                st.stop()
            st.markdown("**Dataset inputs**")
            ink = intake_ui(srcc, "chk", mode_key, rssi_is_register=regs and mode_key != "describe")
            if mode_key == "describe":
                st.caption("Describes archived RSSI and SNR of received packets: how well distance predicts them at "
                           "held-out locations. No receiver model is fitted and nothing is trained; the provenance "
                           "gate and the conformance check do not apply. Locations are split by location only; "
                           "each radio configuration is fitted separately. 'floor_aware' clips the distance line at a "
                           "fitted reporting floor.")
                q = st.columns(2)
                split_r = q[0].selectbox("Hold out", ["Farther locations", "Random locations"], key="chk_r_split")
                frac_r = q[1].slider("Training fraction", 0.2, 0.8, 0.5, 0.05, key="chk_r_frac")
                if st.button("Describe archived values", type="primary", key="chk_r_go",
                             disabled=not (ink.ok and ink.confirmed)):
                    try:
                        full = ink.frame
                        spl = "distance" if split_r.startswith("Farther") else "random"
                        tl = split_locations(full, train_fraction=frac_r, split=spl)   # one split for both scores
                        fr = full[full["decoded"]] if "decoded" in full else full
                        summary, held = validate_reported_values(fr, train_fraction=frac_r, split=spl,
                                                                 train_locations=tl)
                        if ink.outcome == "exchange":
                            csum, cper = validate_completion(full, train_locations=tl)
                            st.markdown("**Exchange completion** (all scheduled slots, zero-reply locations included; "
                                        "the same held-out locations as below)")
                            st.dataframe(csum.round(4), hide_index=True)
                            st.caption("Fitted P(complete) = 1/(1 + exp(-(a + b log10 d))): a = "
                                       f"{csum.attrs['fit']['a']:.3f}, b = {csum.attrs['fit']['b_per_decade']:.3f} "
                                       "per decade of distance. No one-way loss rate is reported for a request-reply "
                                       "file.")
                            register("exchange_completion", f"Exchange completion: {upc.name}", df=csum,
                                     text=f"{split_r}, training fraction {frac_r:.0%}. Outcome: "
                                          + ingest.OUTCOME_LABEL["exchange"] + ". Counts: "
                                          + json.dumps(ink.counts, default=str))
                            register("exchange_completion_per_location", "Exchange completion per held-out location",
                                     df=cper)
                            st.markdown("**Recorded RSSI and SNR** (completed exchanges only)")
                        notes = summary.attrs.get("notes", [])
                        sup = ink.user_supplied()
                        register("archived_values", f"Archived values described: {upc.name}", df=summary,
                                 text=f"{split_r}, training fraction {frac_r:.0%}. Inputs: "
                                      + json.dumps(profiles.to_jsonable(ink.provenance()), default=str)
                                      + (" Notes: " + " ".join(notes) if notes else ""))
                        register("archived_values_predictions", "Held-out predictions of archived values", df=held)
                        st.dataframe(summary.round(3), hide_index=True)
                        for n_ in notes:
                            st.write("• " + n_)
                        if sup:
                            st.caption("User-supplied inputs: " + ", ".join(sup) + ".")
                    except ValueError as exc:
                        st.error(str(exc))
            else:
                c_n = ingest.NONE
                n_c = ingest._candidates(list(srcc.columns), ["noise_mean", "noise_dbm", "idle_rssi", "noise_floor",
                                                               "idle_noise"])[0]
                r3 = st.columns(4)
                c_n = r3[0].selectbox("Idle noise reading (optional)", [ingest.NONE] + list(srcc.columns),
                                      index=1 + list(srcc.columns).index(n_c[0]) if len(n_c) == 1 else 0, key="chk_n")
                chain_c = r3[1].selectbox("Reporting chain", ["Identify from the data", "Raw registers from my own firmware",
                                                              "Declared with evidence", "Not established"], key="chk_chain")
                if mode_key == "field":
                    pt_c, ht_c, hr_c, nt_c, tp_c = theory_ui("chk", ink.heights)
                else:
                    pt_c, ht_c, hr_c, nt_c, tp_c = "free_space", None, None, None, None
                ev_c, decl_chain, decl_a, decl_b, decl_problem, decl_stages = "", None, 0.0, 1.0, "", {}
                if chain_c == "Declared with evidence":
                    decl_chain, decl_a, decl_b, decl_problem, decl_stages = chain_form_ui("chk")
                    ev_c = stages_evidence(decl_stages) if decl_stages["receiver hardware"][0] else ""
                    if decl_problem:
                        st.info("Declared chain incomplete: " + decl_problem + ".")
                    if not ev_c:
                        st.info("A declared chain needs the receiver hardware and evidence for at least one stage. "
                                "'Check dataset' is enabled once they are filled.")
                declared_incomplete = chain_c == "Declared with evidence" and (not ev_c or bool(decl_problem))
                if st.button("Check dataset", type="primary", key="chk_go", disabled=not (ink.ok and ink.confirmed) or declared_incomplete):
                    f_ = ink.frame
                    if ink.outcome == "exchange":
                        f_ = f_[f_["decoded"]].copy()
                        st.caption(f"Request-reply file: the check uses the {len(f_)} completed exchanges only; an "
                                   "empty slot cannot say which direction failed.")
                    d = pd.DataFrame(index=f_.index)
                    d["decoded"] = f_["decoded"].astype(bool)
                    d["rssi"] = f_["rssi"] + (SX1276Receiver().v("C_PORT_HF") if regs else 0.0)
                    if "snr" in f_:
                        v = f_["snr"]
                        d["snr"] = v.where(v < 128, v - 256) / 4.0 if regs_v else v
                    else:
                        d["snr"] = np.nan
                    d["x"] = f_[{"field": "distance_m", "fixed_path": "tx_power_dbm", "bench": "p_in_dbm"}[mode_key]]
                    d["grp"] = f_["location_id"].to_numpy() if "location_id" in f_ else d["x"].round(1)
                    if "block" in f_:
                        d["blk"] = f_["block"].to_numpy()
                    if c_n != ingest.NONE:
                        nv = pd.to_numeric(srcc.loc[f_.index, c_n], errors="coerce")
                        d["noise"] = nv + SX1276Receiver().v("C_PORT_HF") if regs else nv
                    for k_ in ("sf", "bw_hz", "freq_hz"):
                        d[k_] = f_[k_]
                    subs = []
                    try:
                        for (sf_v, bw_v, fq_v), part in d.groupby(["sf", "bw_hz", "freq_hz"]):
                            dec_p = part[part["decoded"] & part["rssi"].notna()]   # missing values: I3
                            if chain_c == "Raw registers from my own firmware":
                                cst, ccons = ("RAW_REGISTERS_VERIFIED", 1.0) if regs else ("UNIDENTIFIED", None)
                            elif chain_c == "Identify from the data":
                                cert_c, _ = pv.identify(dec_p, "rssi", "snr" if "snr" in f_ else None, None, None,
                                                        sf=int(sf_v), bw_hz=float(bw_v), freq_hz=float(fq_v))
                                cst, ccons = cert_c.status, cert_c.consistency
                                if cst == "IDENTIFIED" and cert_c.chain not in (None, "OFFSET_ONLY"):
                                    part = part.copy()                 # back to packet RSSI for the floor tests
                                    part["rssi"] = pv.packet_rssi_from_archive(part["rssi"], part["snr"], cert_c.chain)
                            elif chain_c == "Declared with evidence" and decl_chain:
                                cert_c, _ = pv.declare(dec_p, decl_chain, ev_c, "rssi", "snr" if "snr" in f_ else None,
                                                       decl_a, decl_b, int(sf_v), float(bw_v))
                                cst, ccons = cert_c.status, cert_c.consistency
                                part = part.copy()
                                part["rssi"] = pv.packet_rssi_from_archive(part["rssi"], part["snr"], decl_chain,
                                                                           decl_a, decl_b)
                            elif chain_c == "Declared with evidence":
                                cst, ccons = ("DECLARED", None) if ev_c else ("UNIDENTIFIED", None)
                            else:
                                cst, ccons = "UNIDENTIFIED", None
                            used_chain = (decl_chain if chain_c == "Declared with evidence" else
                                          (cert_c.chain if chain_c == "Identify from the data" and cst == "IDENTIFIED"
                                           else None))
                            fs_, fsn_ = pv.floor_shift_db(used_chain)
                            subs.append(cfm.assess(part, mode=mode_key, sf=int(sf_v), bw_hz=float(bw_v),
                                                   floor_shift_db=fs_, floor_shift_note=fsn_,
                                                   freq_hz=float(fq_v), chain_status=cst, chain_consistency=ccons,
                                                   chain_note=ev_c if cst == "DECLARED" else "",
                                                   x_col="x", group_col="grp",
                                                   block_col="blk" if "blk" in part else None,
                                                   idle_noise_col="noise" if "noise" in part else None,
                                                   propagation_theory=pt_c, n_theory=nt_c, h_tx_m=ht_c, h_rx_m=hr_c,
                                                   theory_params=tp_c, limits=st.session_state.get("cf_limits"),
                                                   name=upc.name, label=ingest.config_label(sf_v, bw_v, fq_v)))
                        rep_c = subs[0] if len(subs) == 1 else cfm.combine(subs, name=upc.name, mode=mode_key)
                        prov = ink.provenance()
                        if chain_c == "Declared with evidence":
                            agreed = [s_.metrics for s_ in subs]
                            i2 = [m for ms in agreed for m in ms if m.key == "I2_consistency" and m.value is not None]
                            prov["reporting_chain"] = {"column": "", "status": "ok", "source": "user-supplied",
                                                       "note": "declared" + (", verified record by record"
                                                                             if decl_chain else ", not verified")}
                            for stg, (val, ev) in decl_stages.items():
                                prov[f"chain stage: {stg}"] = {
                                    "column": "", "status": "ok" if (val and ev) else "not documented",
                                    "source": "user-supplied" if val else "",
                                    "note": (val or "not stated") + (f" — evidence: {ev}" if ev else " — no evidence")}
                            prov["chain stage: record-level agreement"] = {
                                "column": "", "status": "ok", "source": "check",
                                "note": (", ".join(f"{m.value:.1%} of records reproduced" for m in i2) if i2 else
                                         "not tested (firmware conversion not documented)")}
                        else:
                            prov["reporting_chain"] = {"column": "", "status": "ok",
                                                       "source": "file" if chain_c.startswith("Raw") else "auto",
                                                       "note": chain_c}
                        rep_c.inputs = prov
                        st.session_state.chk_report = rep_c
                        st.session_state.chk_devoff = ingest.device_offsets(
                            f_.assign(rssi=d["rssi"]) if "device" in f_ else f_)
                        st.session_state.chk_chain_failed = chain_c == "Identify from the data" and any(
                            m.key == "I1_chain" and m.status == "OUT" for s_ in subs for m in s_.metrics)
                    except pv.ProvenanceError as e:
                        st.error(str(e))
                if st.session_state.get("chk_chain_failed") and chain_c == "Identify from the data":
                    if st.session_state.get("chk_doc_chain"):
                        st.info("The document names: " + st.session_state["chk_doc_chain"]["model"]
                                + ". Choosing 'Declared with evidence' fills these in.")
                    st.warning("Missing information: the reporting chain could not be identified from the data. "
                               "Training stays refused unless you declare the receiver with evidence. Choose "
                               "'Declared with evidence' under Reporting chain and enter the receiver model and the "
                               "source. A declared chain is reported as DECLARED and user-supplied.")
    if "chk_report" in st.session_state:
        show_conformance(st.session_state.chk_report, "dataset")
        dvo = st.session_state.get("chk_devoff")
        if dvo is not None and len(dvo):
            st.markdown("**Device offsets** (same-location comparison of the devices; propagation cancels)")
            st.dataframe(dvo.round(2), hide_index=True)
            register("device_offsets", "Device offsets from same-location comparison", df=dvo)

# =============================================================================
# 3. train with real data
# =============================================================================
with tab_train:
    st.caption("Every dataset is checked against theory before training (tolerances in the 'Check a dataset' tab). "
               "Training is refused on REFUSE and SPLIT verdicts.")
    st.subheader("A. Calibrate the receiver from a bench sweep")
    st.caption("Load the run folder files together: the trigger table, packet_events.csv and run_metadata.json "
               "(more runs of the same unit may be added). A per-attempt CSV with input power, U and D also works. "
               "Other files in the folder are skipped.")
    ups = st.file_uploader("Bench run files", type=["csv", "txt", "json", "jsonl"], key="bench",
                           accept_multiple_files=True)
    folders = st.text_area("Or run folders on this computer, one per line (use this to combine runs, e.g. E1 and E2)",
                           key="bench_folders", height=80)
    st.number_input("Generator noise bandwidth (Hz); 0 = equal to the channel. Used only for runs with added noise "
                    "and no AWGN readback.", 0.0, 1e8, 0.0, 1000.0, key="noise_bw")
    raw, run_info = None, None
    paths = [f.strip().strip('"') for f in folders.splitlines() if f.strip()]
    if ups or paths:
        try:
            files = [(u.name, u.getvalue()) for u in (ups or [])]
            for f in paths:
                files += folder_files(f)
            raw, run_info = load_run_files(files, noise_bw_hz=st.session_state.get("noise_bw") or None)
        except ValueError as e:
            st.error(str(e))
    if raw is not None:
        st.write(f"**{run_info['n_attempts']} attempts** from run(s) {', '.join(map(str, run_info['runs']))}; "
                 f"fates D {run_info['fates']}"
                 + (f"; unit {', '.join(run_info['units'])}" if run_info["units"] else "")
                 + (f"; path loss {run_info['path_loss_db']} dB" if run_info["path_loss_db"] else ""))
        for m in run_info["messages"]:
            st.warning(m)
        if run_info["skipped"]:
            st.caption("Skipped: " + ", ".join(run_info["skipped"]))
        st.dataframe(raw.head(), hide_index=True)
        cols = ["(none)"] + list(raw.columns)
        low = {c.lower(): i + 1 for i, c in enumerate(raw.columns)}

        def _pick(*names):
            for n in names:
                if n.lower() in low:
                    return low[n.lower()]
            return 0

        i_p = _pick("P_in", "rx_input_dbm", "input_dbm", "p_in_dbm", "level_dbm")
        i_d = _pick("decoded", "D", "fate")
        i_u = _pick("U", "rssi_reg", "pkt_rssi_reg")
        i_v = _pick("V", "snr_reg", "pkt_snr_reg")
        if i_u == 0:
            st.warning("No raw RSSI register column (U) in this file. A trigger or verdict table cannot calibrate "
                       "the receiver; load the per-attempt file that joins triggers to packet U and V.")
        g = st.columns(4)
        m_p = g[0].selectbox("Input power (dBm)", cols, index=i_p)
        m_d = g[1].selectbox("Decoded flag or D", cols, index=i_d)
        m_u = g[2].selectbox("Raw RSSI register U", cols, index=i_u)
        m_v = g[3].selectbox("Raw SNR register V", cols, index=i_v)
        g2 = st.columns(4)
        m_n = g2[0].selectbox("Added noise N_ext (dBm)", cols, index=_pick("N_ext", "noise_dbm", "awgn_dbm"))
        use_D = g2[1].checkbox("Flag column is packet fate D (0-3)", value=(m_d in ("D", "fate")))
        sf_c = g2[2].selectbox("SF", ["from column 'sf'"] + list(range(7, 13)), index=0 if "sf" in raw else 1)
        bw_c = g2[3].selectbox("Bandwidth", ["from column 'bw_hz'"] + list(BW_CHOICES), index=0 if "bw_hz" in raw else 2)
        use_thr = False
        if run_info["thresholds"]:
            use_thr = st.checkbox("Use the declared thresholds from run_metadata where the sweep does not reach "
                                  "the sensitivity slope", value=True)
        name = st.text_input("Profile name", " ".join(run_info["units"] + run_info["runs"][:4]) or "bench calibration")
        missing = [lab for lab, m in [("input power", m_p), ("decoded flag or D", m_d), ("U", m_u)] if m == "(none)"]
        if st.button("Calibrate", type="primary", disabled=bool(missing)):
            d = pd.DataFrame({"P_in": raw[m_p]})
            d["D" if use_D else "decoded"] = raw[m_d]
            d["U"] = raw[m_u]
            if m_v != "(none)":
                d["V"] = raw[m_v]
            if m_n != "(none)":
                d["N_ext"] = raw[m_n]
            d["sf"] = raw["sf"] if sf_c == "from column 'sf'" else sf_c
            d["bw_hz"] = raw["bw_hz"] if bw_c == "from column 'bw_hz'" else BW_CHOICES[bw_c]
            if "block" in raw:
                d["block"] = raw["block"]
            try:
                crep = cfm.assess_bench(d, limits=st.session_state.get("cf_limits"), name=name,
                                        library_lines=run_info.get("library_lines"))
                st.session_state.cal_conformance = crep
                cfm.require(crep, "bench calibration")
                if crep.verdict == "ABOVE_FLOOR":
                    d = d[cfm.keep_mask_bench(d, crep)]
                    st.info(f"ABOVE_FLOOR: calibrating on {len(d)} attempts at the kept levels only.")
                prof, rep = calibrate_bench(d, use_D=use_D, name=name,
                                            source="runs " + ", ".join(map(str, run_info["runs"])),
                                            known_thresholds=run_info["thresholds"] if use_thr else None)
                if run_info["units"]:
                    prof["unit"] = ", ".join(run_info["units"])
                if run_info["path_loss_db"]:
                    prof["path_loss_db"] = run_info["path_loss_db"]
                st.session_state.profile = prof
                st.session_state.cal_report = rep
            except pv.ProvenanceError as e:
                st.error(str(e))
        if "cal_conformance" in st.session_state:
            show_conformance(st.session_state.cal_conformance, "bench")
        if "cal_report" in st.session_state:
            register("bench_calibration", "Bench calibration report", df=st.session_state.cal_report)
            st.dataframe(st.session_state.cal_report.round(3), hide_index=True)
            prof = st.session_state.profile
            st.success("Profile active as '(trained in this session)' in the sidebar.")
            b1, b2 = st.columns(2)
            b1.download_button("Download profile (JSON)", json.dumps(profiles.to_jsonable(prof), indent=2),
                               f"{prof['name'].replace(' ', '_')}.json")
            if b2.button("Save profile to the profiles folder"):
                profiles.save(prof, PROFILE_DIR / f"{prof['name'].replace(' ', '_')}.json")
                st.info("Saved. It now appears in the sidebar list.")

    st.divider()
    st.subheader("B. Field data")
    st.caption("Establish the reporting chain from the data, raw registers, or documented evidence before fitting. "
               "To describe archived values without training, use 'Check a dataset' → archived values.")
    upf = st.file_uploader("Field CSV (one row per attempt or per received packet)", type="csv", key="field")
    if upf is not None:
        raw = pd.read_csv(upf)
        recipe_ui(("trn_", "cf_", "f_filt", "f_cfg"), upf.name, upf.getvalue(), "train")
        st.dataframe(raw.head(), hide_index=True)
        filt = st.text_input("Row filter (pandas query on the file's own column names, optional)", "", key="f_filt")
        try:
            raw_f = raw.query(filt) if filt.strip() else raw
        except Exception as e:
            st.error(f"Row filter not valid: {e}")
            st.stop()
        ink_f = intake_ui(raw_f, "trn", "field")
        if not (ink_f.ok and ink_f.confirmed):
            st.stop()
        std = ink_f.frame
        if ink_f.outcome == "exchange":
            std = std[std["decoded"]].copy()
            st.caption(f"Request-reply file: the chain check, conformance check and training use the {len(std)} "
                       "completed exchanges only (received packets); exchange completion is not modelled as "
                       "packet delivery.")
        cfgs = {ingest.config_label(*k): p_ for k, p_ in ingest.split_configs(std)}
        cfg_names = sorted(cfgs, key=lambda n: -len(cfgs[n]))
        cfg_pick = cfg_names[0]
        if len(cfg_names) > 1:
            cfg_pick = st.selectbox("Radio configuration to check and train (one at a time)", cfg_names, key="f_cfg")
            st.info(f"Several configurations in the file. The chain check, conformance check and training use "
                    f"{cfg_pick} only.")
        src = cfgs[cfg_pick]
        eff_sf, eff_bw = int(src["sf"].iloc[0]), float(src["bw_hz"].iloc[0])
        eff_f = float(src["freq_hz"].iloc[0])
        if (eff_sf, eff_bw) != (int(SC["sf"]), float(SC["bw_hz"])):
            st.caption(f"The data give SF{eff_sf} {eff_bw / 1e3:g} kHz {eff_f / 1e6:g} MHz; the sidebar is not used "
                       "for this field analysis.")
        f_l, f_d, f_k, f_r = "location_id", "distance_m", "decoded", "rssi"
        f_s = "snr" if "snr" in src else "(none)"
        f_o = "order" if "order" in src else "(none)"
        f_g = "gateway" if "gateway" in src else "(none)"
        f_u = "rssi_reg" if "rssi_reg" in src else "(none)"
        f_D = "D" if "D" in src else "(none)"
        f_sf, f_bw = "sf", "bw_hz"
        opt = ["(none)"] + [c for c in ("block", "order", "gateway") if c in src]
        prov_f = ink_f.provenance()

        st.markdown("**Step 1. Reporting chain**")
        mode = st.radio("How is the chain established?",
                        ["Identify from the data", "Raw registers from my own firmware", "Declare with evidence"],
                        horizontal=True, key="trn_mode")
        decl = {}
        if mode == "Declare with evidence":
            decl["chain"], decl["a"], decl["b"], tprob, tstages = chain_form_ui("trn", allow_unstated=False)
            if tprob:
                st.info("Declared chain incomplete: " + tprob + ". A receiver-aware fit needs the firmware conversion; "
                        "prediction of the recorded values stays available in 'Check a dataset' → archived values.")
            decl["evidence"] = stages_evidence(tstages)
        # Everything the chain check depends on. A change after the check invalidates the certificate.
        fp_now = hashlib.sha256(repr((upf.name, upf.size, json.dumps(prov_f, sort_keys=True, default=str), filt, mode,
                                      sorted(decl.items()), cfg_pick, eff_sf, eff_bw, eff_f)).encode()).hexdigest()
        if "gate" in st.session_state and st.session_state.get("gate_fp") != fp_now:
            st.session_state.pop("gate", None)
            st.session_state.pop("field", None)
            st.warning("The file, dataset inputs, row filter, chain mode or radio configuration changed since the last "
                       "chain check. The certificate is no longer valid. Run the check again.")
        if st.button("Check reporting chain", type="primary"):
            dec_mask = src[f_k].astype(bool).to_numpy()
            dsub = src[dec_mask & src[f_r].notna().to_numpy()]     # missing values are scored by I3
            try:
                if mode == "Raw registers from my own firmware":
                    if f_u == "(none)":
                        raise pv.ProvenanceError("Choose the raw register column U.")
                    cert = pv.verify_raw_registers(dsub, f_u)
                    rec = pd.DataFrame({"U_lo": dsub[f_u], "U_hi": dsub[f_u], "n_U": 1.0, "V_lo": np.nan,
                                        "V_hi": np.nan, "consistent": True, "segment": 0.0, "offset_a": 0.0},
                                       index=dsub.index)
                elif mode == "Declare with evidence":
                    if not decl["chain"]:
                        raise pv.ProvenanceError("State the chain form (or the authors' steps) before checking.")
                    cert, rec = pv.declare(dsub, decl["chain"], decl["evidence"], f_r,
                                           None if f_s == "(none)" else f_s, decl["a"], decl["b"],
                                           eff_sf, eff_bw)
                else:
                    cert, rec = pv.identify(dsub, f_r, None if f_s == "(none)" else f_s,
                                            None if f_o == "(none)" else f_o, None if f_g == "(none)" else f_g,
                                            sf=eff_sf, bw_hz=eff_bw, freq_hz=eff_f,
                                            rx=whatif.make_receiver(SC))
                st.session_state.gate = (cert, rec, dec_mask, src.index.to_numpy())
                st.session_state.gate_fp = fp_now
                st.session_state.pop("field", None)
            except pv.ProvenanceError as e:
                st.session_state.pop("gate", None)
                st.error(str(e))

        if "gate" in st.session_state:
            cert, rec, dec_mask, idx = st.session_state.gate
            colour = {"IDENTIFIED": "green", "DECLARED": "blue", "RAW_REGISTERS_VERIFIED": "green"}.get(cert.status, "red")
            st.markdown(f"Chain status: :{colour}[**{cert.status}**] — {cert.chain_label or cert.chain or 'none'}  \n"
                        f"Records reproduced by the chain: **{cert.consistency:.1%}**; single-valued inversion: "
                        f"**{cert.single_valued_fraction:.1%}**  \n"
                        f"Offset: **{cert.offset_status}**"
                        + (f" (SNR anchor {cert.physics_offset:+.2f} dB, board spread ±{cert.physics_offset_sd:.1f} dB)"
                           if cert.physics_offset is not None else ""))
            for msg in cert.messages:
                st.write("• " + msg)
            if cert.candidates:
                with st.expander("Candidate chains"):
                    st.dataframe(pd.DataFrame(cert.candidates), hide_index=True)
            if len(cert.segments) > 1:
                st.dataframe(pd.DataFrame(cert.segments), hide_index=True)
            if cert.offset_status == "ANCHORED":
                cert.acknowledged_offset = st.checkbox(
                    f"I accept removing the SNR-anchored offset ({cert.physics_offset:+.1f} dB) before fitting.",
                    value=cert.acknowledged_offset)
            if len(cert.segments) > 1:
                cert.acknowledged_segments = st.checkbox(
                    "I accept the per-segment offset correction shown above.", value=cert.acknowledged_segments)
            if cert.trainable:
                st.success("Reporting chain established. Training is allowed.")
            else:
                st.warning("Training refused: " + "; ".join(cert.blockers()) + ".")
            st.download_button("Download chain certificate (JSON)",
                               json.dumps(profiles.to_jsonable(cert.to_dict()), indent=2), "chain_certificate.json")

            st.markdown("**Step 1b. Conformance with theory**")
            ptheory, h_t, h_r, n_t, tp_f = theory_ui("cf", ink_f.heights)
            b_c = st.selectbox("Time-block column (fixed geometry)", opt, key="cf_bc")
            fd = pd.DataFrame({"loc": src[f_l].to_numpy(), "distance_m": src[f_d].to_numpy(float),
                               "decoded": src[f_k].astype(bool).to_numpy(), "rssi": src[f_r].to_numpy(float),
                               "snr": src[f_s].to_numpy(float) if f_s != "(none)" else np.nan})
            if cert.status == "DECLARED" and cert.chain in pv.CHAINS:
                fd["rssi"] = pv.packet_rssi_from_archive(fd["rssi"], fd["snr"], cert.chain, cert.affine_a,
                                                         cert.affine_b)
                st.caption("Conformance uses packet RSSI recovered from the declared form and calibration "
                           f"(a = {cert.affine_a:g}, b = {cert.affine_b:g}).")
            if b_c != "(none)":
                fd["blk"] = src[b_c].to_numpy()
            fs_, fsn_ = pv.floor_shift_db(cert.chain)
            subs = [cfm.assess(fd, mode="field", sf=eff_sf, bw_hz=eff_bw, freq_hz=eff_f,
                               floor_shift_db=fs_, floor_shift_note=fsn_,
                               chain_status=cert.status, chain_consistency=cert.consistency, x_col="distance_m",
                               group_col="loc", block_col="blk" if b_c != "(none)" else None,
                               propagation_theory=ptheory, n_theory=n_t, h_tx_m=h_t, h_rx_m=h_r, theory_params=tp_f,
                               limits=st.session_state.get("cf_limits"), name=upf.name, label=cfg_pick)]
            crep = subs[0]
            crep.inputs = prov_f
            show_conformance(crep, "field")

            st.markdown("**Step 2. Train and validate**")
            h = st.columns(3)
            fad = h[0].selectbox("Fading model to fit", ["nakagami", "gaussian"])
            frac = h[1].slider("Training fraction (nearest locations)", 0.2, 0.8, 0.5, 0.05)
            split = h[2].selectbox("Split", ["distance", "random"])
            if not crep.trainable:
                st.warning("Training refused by the conformance check (" + crep.verdict + ").")
            elif crep.verdict == "ABOVE_FLOOR":
                st.info(f"Training uses {len(crep.keep_groups or [])} locations whose median reported SNR is above 0 dB.")
            if st.button("Train and validate", type="primary", disabled=not (cert.trainable and crep.trainable)):
                if st.session_state.get("gate_fp") != fp_now or not np.array_equal(idx, src.index.to_numpy()):
                    st.error("Inputs changed since the chain check. Run the check again.")
                    st.stop()
                d = pd.DataFrame({"location_id": src[f_l].to_numpy(), "distance_m": src[f_d].to_numpy(),
                                  "decoded": src[f_k].astype(bool).to_numpy(), "rssi": src[f_r].to_numpy()},
                                 index=src.index)
                if f_s != "(none)":
                    d["snr"] = src[f_s].to_numpy(float)
                if f_D != "(none)":
                    d["D"] = src[f_D].to_numpy()
                for c in ("U_lo", "U_hi", "n_U", "V_lo", "V_hi", "segment", "offset_a"):
                    d[c] = np.nan
                d.loc[rec.index, ["U_lo", "U_hi", "n_U", "V_lo", "V_hi", "segment", "offset_a"]] = \
                    rec[["U_lo", "U_hi", "n_U", "V_lo", "V_hi", "segment", "offset_a"]].to_numpy(float)
                d["chain_consistent"] = True
                d.loc[rec.index, "chain_consistent"] = rec["consistent"].astype(bool).to_numpy()
                d["U"] = d["U_lo"]
                d = pv.attach(d, cert)
                if crep.verdict == "ABOVE_FLOOR":
                    d = d[d["location_id"].isin(crep.keep_groups or [])]
                drv = cert.driver if cert.driver in DRIVERS else SC["driver"]
                rx = whatif.make_receiver(SC)
                try:
                    with st.spinner("Fitting..."):
                        summ, per, est = validate(d, split=split, train_fraction=frac, sf=eff_sf,
                                                  bw_hz=eff_bw, driver=drv, freq_hz=eff_f,
                                                  fading=fad, rx=rx, rng=np.random.default_rng(SC["seed"]),
                                                  snr_col="snr" if "snr" in d else None,
                                                  fate_col="D" if "D" in d else None)
                    st.session_state.field = (summ, per, est)
                except pv.ProvenanceError as e:
                    st.error(str(e))
        if "field" in st.session_state:
            summ, per, est = st.session_state.field
            register("field_validation", "Field training and held-out validation", df=summ,
                     text="Fitted propagation: " + json.dumps(profiles.to_jsonable(est), default=str))
            register("field_validation_per_location", "Field validation, per location", df=per)
            st.write("Fitted propagation")
            st.dataframe(pd.DataFrame(est).T.astype(str))
            st.write("Held-out scores (lower Brier and CRPS are better; pi90 coverage should be near 0.90). "
                     "Predictions are scored at the archive's reporting stage: " + summ.attrs.get("scored_at", "") + ". "
                     "ideal_reporting keeps the input model and soft reception but reports RSSI = input power; "
                     "the gap to metrology_aware is what the RSSI and SNR mechanisms contribute.")
            st.dataframe(summ.round(3), hide_index=True)
            fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
            for name, d in per.groupby("pipeline"):
                col = {"metrology_aware": C_M, "conventional": C_B}.get(name, "#7f7f7f")
                d = d.sort_values("distance_m")
                ax[0].semilogx(d["distance_m"], d["p_pred"], ".-", color=col, label=name)
                ax[1].semilogx(d["distance_m"], d["rssi_crps"], ".-", color=col, label=name)
            d = per[per["pipeline"] == "metrology_aware"].sort_values("distance_m")
            ax[0].semilogx(d["distance_m"], d["p_obs"], "k.", label="observed")
            ax[0].set(xlabel="Distance (m)", ylabel="Delivery"); ax[1].set(xlabel="Distance (m)", ylabel="RSSI CRPS (dB)")
            for a in ax:
                a.grid(alpha=0.3, which="both"); a.legend(fontsize=7, frameon=False)
            fig.tight_layout(); st.pyplot(fig)
            st.download_button("Download per-location scores (CSV)", per.to_csv(index=False), "field_validation.csv")

# =============================================================================
# reports
# =============================================================================
with tab_reports:
    st.subheader("Reports")
    store = st.session_state.get("report_store", {})
    if not store:
        st.info("No reports yet. Check a dataset, calibrate, validate or run a what-if comparison; each result "
                "is collected here.")
    else:
        st.caption(f"{len(store)} reports collected in this session.")
        for k, it in store.items():
            c = st.columns([5, 1, 1, 1, 1, 1])
            c[0].markdown(f"**{it['title']}**  \n{it['kind']} · {it['created_utc']}"
                          + (f" · verdict **{it['verdict']}**" if it.get("verdict") else ""))
            if c[1].button("PDF", key=f"rpb_{k}"):
                st.session_state[f"pdf_{k}"] = rpt.report_pdf({k: it}, title=it["title"],
                                                              version=getattr(_pkg, "__version__", ""))
            if st.session_state.get(f"pdf_{k}"):
                c[1].download_button("Save PDF", st.session_state[f"pdf_{k}"], f"{k}.pdf", key=f"rp_{k}",
                                     mime="application/pdf")
            if it.get("html"):
                c[2].download_button("HTML", it["html"], f"{k}.html", key=f"rh_{k}")
            if it.get("json"):
                c[3].download_button("JSON", it["json"], f"{k}.json", key=f"rj_{k}")
            if it.get("csv"):
                c[4].download_button("CSV", it["csv"], f"{k}.csv", key=f"rc_{k}")
            if c[5].button("Remove", key=f"rr_{k}"):
                store.pop(k); st.rerun()
        st.divider()
        b = st.columns(3)
        if b[0].button("Build combined report (PDF)", type="primary"):
            st.session_state.combined_pdf = rpt.report_pdf(store, version=getattr(_pkg, "__version__", ""))
        if st.session_state.get("combined_pdf"):
            b[0].download_button("Download combined report (PDF)", st.session_state.combined_pdf,
                                 "lora_mrsim_session_report.pdf", mime="application/pdf")
        b[0].download_button("Download combined report (HTML)",
                             rpt.combined_html(store, version=getattr(_pkg, "__version__", "")),
                             "lora_mrsim_session_report.html")
        out_dir = b[1].text_input("Save all to folder", "reports_output")
        if b[1].button("Save all reports"):
            p = Path(out_dir) if Path(out_dir).is_absolute() else Path(__file__).resolve().parent / out_dir
            files = rpt.save_all(store, p, version=getattr(_pkg, "__version__", ""))
            st.success(f"Wrote {len(files)} files to {p}")
        if b[2].button("Clear all reports"):
            st.session_state.report_store = {}; st.rerun()

# =============================================================================
# 4. parameters
# =============================================================================
with tab_params:
    t = profiles.build_table(SC.get("profile"))
    rows = [(k, json.dumps(profiles.to_jsonable(p.value)) if isinstance(p.value, (dict, tuple, list)) else p.value,
             p.unit, p.tag, p.source, p.note) for k, p in t.items()]
    df = pd.DataFrame(rows, columns=["parameter", "value", "unit", "tag", "source", "note"])
    tags = st.multiselect("Show tags", sorted(df["tag"].unique()), default=sorted(df["tag"].unique()))
    st.dataframe(df[df["tag"].isin(tags)].astype(str), hide_index=True)
    st.download_button("Download parameter table (CSV)", df.to_csv(index=False), "parameters_provenance.csv")

# =============================================================================
# 5. theory
# =============================================================================
with tab_theory:
    st.markdown("**Chain.** Propagation gives input power and noise at the antenna port; the receiver turns them into registers; the driver turns registers into logged values.")
    st.latex(r"P_{\mathrm{in}} = P_{\mathrm{tx}} + G_t + G_r - L_c - L(d) + U + Z")
    st.latex(r"N_{\mathrm{eff}} = 10\log_{10}\!\left(10^{N_{\mathrm{rx}}/10} + 10^{N_{\mathrm{ext}}/10}\right),\quad N_{\mathrm{rx}} = N_{125} + 10\log_{10}\tfrac{B}{125\,\mathrm{kHz}} + \Delta_{\mathrm{SF}}")
    st.latex(r"h(P_{\mathrm{in}}) = c_R + 10\log_{10}\!\left(10^{P_{\mathrm{in}}/10} + k\,10^{N_{\mathrm{eff}}/10}\right),\qquad \frac{\partial h}{\partial P_{\mathrm{in}}} = \frac{1}{1 + k\,10^{-\Gamma/10}}")
    st.latex(r"\Pr(D=3) = (1-\lambda_L)\,\Phi\!\left(\frac{\mu - P_{\mathrm{th}}}{\sqrt{\sigma^2 + w^2}}\right),\qquad W_{\mathrm{blind}} = 10\log_{10}k - \gamma_{\mathrm{th}}")
    st.latex(r"\mathbb{E}[P_{\mathrm{in}} \mid D=3] = \mu + \frac{\sigma^2}{\sqrt{\sigma^2+w^2}}\,\frac{\phi(a)}{\Phi(a)}")
    st.markdown("Full derivation: `theoretical_model.tex`.")
