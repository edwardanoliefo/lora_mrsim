"""
Planted-value test of the document reader (lora_mrsim/descriptor.py).

Synthetic data descriptors are written with known radio settings, hardware, firmware and antenna heights,
phrased in varied ways and mixed with distracting sentences that carry other numbers (sensitivities, RSSI
values, regulatory bands, other spreading factors). A share of them is rendered to PDF to test the PDF path.
For each item the reader's proposal is classed as:
    correct     one value proposed, and it is the planted value
    choice      several values proposed and the planted value is among them (the user must choose)
    wrong       a value proposed, but not the planted one
    missed      nothing proposed
Press Run in VS Code. Results go to OUTPUT_DIR.
"""

# ============================== SETTINGS =====================================
SETTINGS = {
    "DOCUMENTS": 200,
    "PDF_SHARE": 0.25,
    "DISTRACTORS": True,
    "SEED": 2028,
    "PHRASING": "held_out_2",        # "development", "held_out" (round 1 test) or "held_out_2" (round 2 test)
    "OUTPUT_DIR": "descriptor_test_results",
}
# =============================================================================

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lora_mrsim import descriptor as dsc  # noqa: E402

TEMPL = {
    "sf": ["All end devices transmitted with spreading factor {sf}.", "The nodes used SF{sf} throughout the campaign.",
           "Packets were sent at SF {sf} with a fixed configuration.", "The spreading factor was set to {sf}."],
    "bw": ["The channel bandwidth was {bw} kHz.", "A bandwidth (BW) of {bw} kHz was used.",
           "Transmissions used {bw} kHz bandwidth."],
    "freq": ["The carrier frequency was {f} MHz.", "All packets were sent on the {f} MHz channel.",
             "Nodes transmitted on a single channel at {f} MHz."],
    "tx": ["The transmit power was {tx} dBm.", "Each node transmitted at {tx} dBm.",
           "The output power of the nodes was set to {tx} dBm."],
    "hw": ["The gateway is built around a {hw} radio.", "End devices used the {hw} transceiver.",
           "The receiver hardware was a {hw} module."],
    "fw": ["The firmware used the {fw} library.", "Packets were logged through the {fw}.",
           "Nodes ran {fw} on the microcontroller."],
    "gh": ["The gateway antenna was mounted at a height of {gh} m above ground.",
           "The gateway was installed on a rooftop mast, {gh} m above the ground."],
    "nh": ["The end devices were held at a height of {nh} m above ground.",
           "Each sensor node was mounted {nh} m above ground level."],
}
DISTRACT = ["The receiver sensitivity is -137 dBm at SF12 and -123 dBm at SF7.",
            "Reported RSSI ranged from -120 dBm to -60 dBm.",
            "Operation in the 863-870 MHz band is limited to a 1 % duty cycle.",
            "Figure 4 shows the delivery ratio against distance for 25 locations.",
            "Higher spreading factors such as SF11 and SF12 extend the range at the cost of airtime.",
            "LoRa supports bandwidths of 125, 250 and 500 kHz.",
            "The study area spans 4.5 km along the coast.",
            "Previous work used a 30 m tower in a rural setting [12]."]


# Held-out phrasing: written after the reader was finished and not used to change it.
TEMPL_HELD_OUT = {
    "sf": ["Uplinks were configured with SF = {sf} and a 4/5 coding rate.", "We fixed the data rate to SF{sf}BW{bw}.",
           "Every frame used a spreading factor of {sf}.", "Spreading factor: {sf}."],
    "bw": ["Uplinks occupied a {bw} kHz channel bandwidth.", "BW = {bw} kHz.", "We used SF and BW of {sf} and {bw} kHz."],
    "freq": ["The gateway listened on {f} MHz only.", "Frequency: {f} MHz.", "Uplinks were sent on {f} MHz."],
    "tx": ["Transmit power: +{tx} dBm.", "The radios were configured for a TX power of {tx} dBm.",
           "Nodes emitted {tx} dBm at the antenna port."],
    "hw": ["Nodes are based on the {hw} chip.", "The gateway concentrator is a {hw}.",
           "Hardware: {hw}."],
    "fw": ["Firmware was written with {fw}.", "The logging software relied on {fw}.", "Software stack: {fw}."],
    "gh": ["The gateway was placed {gh} m above the ground on a pole.",
           "Gateway antenna height: {gh} m."],
    "nh": ["The node antenna height was {nh} m.", "Devices were carried {nh} m above the ground by a pedestrian."],
}
DISTRACT_HELD_OUT = ["SF7 offers the shortest airtime, while SF12 offers the best link budget.",
                     "In Europe the 868 MHz band hosts three default channels.",
                     "A typical node draws 120 mA at 20 dBm.",
                     "The 125 kHz configuration is the most common in LoRaWAN deployments [3].",
                     "Packets below -130 dBm were rarely decoded.",
                     "The campaign lasted 14 days and covered 37 sites.",
                     "Section 5 compares 4/5 and 4/8 coding rates.",
                     "The building is 18 m tall."]


# Second held-out phrasing: written before the reader's second revision and not used to change it.
TEMPL_HELD_OUT_2 = {
    "sf": ["The devices operated at SF-{sf}.", "Our configuration (SF{sf}, {bw} kHz) was kept constant.",
           "A spreading factor equal to {sf} was selected for all transmissions.", "LoRa parameters: SF {sf}, CR 4/5."],
    "bw": ["Our configuration used {bw} kHz of bandwidth.", "Bandwidth was {bw} kHz for every packet.",
           "The signal bandwidth equalled {bw} kHz."],
    "freq": ["Center frequency {f} MHz.", "All nodes were tuned to {f} MHz.",
             "The radios operated at a carrier of {f} MHz."],
    "tx": ["Output power was fixed at {tx} dBm.", "The TX power level equalled {tx} dBm.",
           "Nodes transmitted with {tx} dBm."],
    "hw": ["We used {hw}-based boards.", "Gateway: {hw}.", "The radio front end is the {hw}."],
    "fw": ["Data were collected with {fw}.", "The nodes were programmed with {fw}.", "We relied on {fw} for logging."],
    "gh": ["The gateway sat {gh} m above the ground.", "Height of the gateway antenna: {gh} m."],
    "nh": ["Node antennas stood {nh} m above the ground.", "The end device was {nh} m above ground."],
}
DISTRACT_HELD_OUT_2 = ["Increasing the SF from 7 to 12 doubles the airtime per step.",
                       "Some operators use 868.1, 868.3 and 868.5 MHz as join channels.",
                       "The maximum allowed power in the band is 14 dBm ERP.",
                       "A 500 kHz channel is mandatory for US915 downlinks.",
                       "The RSSI floor was about -125 dBm.",
                       "Twelve gateways cover the city at heights of 20 to 40 m.",
                       "Table 2 lists SF8 results for comparison only.",
                       "The study took place 3 km from the shore."]


def make_doc(rng):
    truth = {"sf": int(rng.choice([7, 8, 9, 10, 11, 12])), "bw": float(rng.choice([125, 250, 500])),
             "freq": float(rng.choice([433.175, 868.1, 868.3, 868.5, 915.0, 923.2])),
             "tx": float(rng.choice([2, 10, 14, 17, 20])),
             "hw": str(rng.choice(["SX1276", "SX1272", "RFM95W", "SX1302", "SX1301"])),
             "fw": str(rng.choice(["LMIC", "RadioHead", "RadioLib", "Arduino-LoRa", "packet forwarder"])),
             "gh": float(rng.choice([3.5, 6, 12, 25, 30])), "nh": float(rng.choice([0.5, 1, 1.5, 2]))}
    sents = []
    tmpl = {"held_out": TEMPL_HELD_OUT, "held_out_2": TEMPL_HELD_OUT_2}.get(SETTINGS["PHRASING"], TEMPL)
    dis = {"held_out": DISTRACT_HELD_OUT, "held_out_2": DISTRACT_HELD_OUT_2}.get(SETTINGS["PHRASING"], DISTRACT)
    for k, ts in tmpl.items():
        t = ts[rng.integers(len(ts))]
        val = {"sf": truth["sf"], "bw": f"{truth['bw']:g}", "f": f"{truth['freq']:g}", "tx": f"{truth['tx']:g}",
               "hw": truth["hw"], "fw": truth["fw"], "gh": f"{truth['gh']:g}", "nh": f"{truth['nh']:g}"}
        sents.append(t.format(**val))
    if SETTINGS["DISTRACTORS"]:
        sents += list(rng.choice(dis, 3, replace=False))
    rng.shuffle(sents)
    return truth, " ".join(sents)


def to_pdf(text):
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import Paragraph, SimpleDocTemplate
    from reportlab.lib.styles import getSampleStyleSheet
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4).build([Paragraph(text, getSampleStyleSheet()["Normal"])])
    return buf.getvalue()


def classify(prop, truth, eq):
    if prop is None:
        return "missed"
    hits = [v for v in prop.values if eq(v, truth)]
    if prop.single:
        return "correct" if hits else "wrong"
    return "choice" if hits else "wrong"


def main():
    S = SETTINGS
    import os
    if os.environ.get("DT_PHRASING"):
        S["PHRASING"] = os.environ["DT_PHRASING"]
    if os.environ.get("DT_SEED"):
        S["SEED"] = int(os.environ["DT_SEED"])
    rng = np.random.default_rng(S["SEED"])
    rows = []
    for i in range(S["DOCUMENTS"]):
        truth, text = make_doc(rng)
        if rng.random() < S["PDF_SHARE"]:
            doc = dsc.read_document(f"d{i}.pdf", to_pdf(text))
            kind = "pdf"
        else:
            doc = dsc.read_document(f"d{i}.txt", text.encode())
            kind = "txt"
        p = dsc.extract(doc)
        checks = {
            "sf": (p.get("sf"), truth["sf"], lambda a, b: int(a) == b),
            "bw_hz": (p.get("bw_hz"), truth["bw"] * 1e3, lambda a, b: abs(a - b) < 1),
            "freq_hz": (p.get("freq_hz"), truth["freq"] * 1e6, lambda a, b: abs(a - b) < 2e3),
            "tx_power_dbm": (p.get("tx_power_dbm"), truth["tx"], lambda a, b: abs(a - b) < 0.05),
            "receiver_hardware": (p.get("receiver_hardware"), truth["hw"], lambda a, b: a.lower() == b.lower()),
            "firmware": (p.get("firmware"), truth["fw"], lambda a, b: a.lower() == b.lower()),
            "gateway_height_m": (p.get("gateway_height_m"), truth["gh"], lambda a, b: abs(a - b) < 0.05),
            "node_height_m": (p.get("node_height_m"), truth["nh"], lambda a, b: abs(a - b) < 0.05),
        }
        for item, (prop, t, eq) in checks.items():
            rows.append({"document": i, "format": kind, "item": item, "truth": t,
                         "proposed": "" if prop is None else "|".join(map(str, prop.values)),
                         "result": classify(prop, t, eq)})
    df = pd.DataFrame(rows)
    out = Path(S["OUTPUT_DIR"]) / S["PHRASING"]
    out.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)
    df.to_csv(out / "descriptor_test_runs.csv", index=False)
    summ = (df.groupby("item", sort=False)["result"].value_counts(normalize=True).unstack(fill_value=0)
              .reindex(columns=["correct", "choice", "wrong", "missed"], fill_value=0))
    summ.to_csv(out / "descriptor_test_summary.csv")
    print((summ * 100).round(1).to_string())
    print("by format:", df.groupby("format")["result"].apply(lambda r: (r == "correct").mean()).round(3).to_dict())


if __name__ == "__main__":
    main()
