"""
Read the paper or data descriptor that accompanies a dataset and propose the items the intake needs.

Fixed patterns, no language model: the same document always gives the same proposals, and a reviewer can rerun
them. Each proposal carries its page and the sentence it came from. Nothing is applied until the user accepts it,
and a value found in the document never overrides a data column: a disagreement is reported as a conflict.

    doc = read_document("paper.pdf", raw_bytes)      # pages, sha256, doi
    props = extract(doc)                              # {item: Proposal}
"""

import hashlib
import html as _html
import io
import re
from dataclasses import dataclass, field

BW_VALUES_KHZ = (7.8, 10.4, 15.6, 20.8, 31.25, 41.7, 62.5, 125.0, 250.0, 500.0)

CHIPS = ["SX1276", "SX1277", "SX1278", "SX1279", "SX1272", "SX1273", "SX1261", "SX1262", "SX1268", "LR1110",
         "LR1121", "SX1301", "SX1302", "SX1303", "SX1308", "RFM95W", "RFM95", "RFM96", "RFM98", "RFM69",
         "RN2483", "RN2903", "CMWX1ZZABZ", "Murata ABZ", "LoPy4", "LoPy", "FiPy", "Heltec", "TTGO", "LilyGO",
         "T-Beam", "Dragino", "LG308", "LPS8", "Kerlink", "Wirnet", "MultiTech", "Conduit", "RAK2245",
         "RAK2287", "RAK7258", "RAK7249", "RAK831", "RAK811", "RAK3172", "RAK4631", "iC880A", "IMST",
         "Laird RG1", "Cisco IXM", "Tektelic", "Microchip"]
FIRMWARE = ["LMIC", "Arduino-LMIC", "MCCI LMIC", "LoRaMac-node", "LoRaMac", "RadioHead", "Arduino-LoRa",
            "arduino-LoRa", "sandeepmistry", "RadioLib", "packet forwarder", "packet_forwarder",
            "UDP packet forwarder", "Basic Station", "BasicStation", "ChirpStack", "The Things Network",
            "TTN", "The Things Stack", "Pycom", "MicroPython", "LoRaWAN stack", "Semtech UDP"]


@dataclass
class Document:
    name: str
    sha256: str
    pages: list                       # text per page (one page for plain text)
    doi: str = ""
    scanned: bool = False             # PDF without extractable text
    found: list = field(default_factory=list)   # items the reader proposed

    def info(self):
        return {"name": self.name, "sha256": self.sha256, "doi": self.doi, "pages": len(self.pages),
                "scanned": self.scanned, "found": list(self.found)}


@dataclass
class Proposal:
    item: str
    values: list                      # distinct values found, most frequent first
    page: int                         # page of the first mention of the first value
    quote: str                        # sentence of that mention
    count: dict = field(default_factory=dict)   # value -> number of mentions

    @property
    def single(self):
        return len(self.values) == 1


def read_document(name, data):
    """PDF, TXT, MD or HTML bytes -> Document."""
    sha = hashlib.sha256(data).hexdigest()
    low = name.lower()
    pages, scanned = [], False
    if low.endswith(".pdf"):
        try:
            from pypdf import PdfReader
            pages = [p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages]
        except Exception:
            try:
                import pypdfium2 as pdfium
                pdf = pdfium.PdfDocument(data)
                pages = [pdf[i].get_textpage().get_text_range() for i in range(len(pdf))]
            except Exception as e:
                raise ValueError(f"Could not read the PDF: {e}")
        scanned = sum(len(p.strip()) for p in pages) < 50 * max(len(pages), 1)
    else:
        txt = data.decode("utf-8", errors="replace")
        if low.endswith((".html", ".htm")) or "<html" in txt[:500].lower():
            txt = re.sub(r"(?is)<(script|style).*?</\1>", " ", txt)
            txt = re.sub(r"(?s)<[^>]+>", " ", txt)
            txt = _html.unescape(txt)
        pages = [txt]
    pages = [re.sub(r"[ \t\r\f\v]+", " ", p.replace("­", "").replace("−", "-")) for p in pages]
    m = re.search(r"\b10\.\d{4,9}/[^\s\"<>,;]+", " ".join(pages))
    return Document(name=name, sha256=sha, pages=pages, doi=m.group(0).rstrip(".)") if m else "", scanned=scanned)


def _sentences(text):
    flat = re.sub(r"\s*\n\s*", " ", text)
    return [s.strip() for s in re.split(r"(?<=[.;:!?])\s+(?=[A-Z(\[])", flat) if s.strip()]


def _num(s):
    return float(s.replace(",", "."))


def _scan(doc, finder):
    """finder(sentence) -> list of values. Returns {value: [(page, sentence), ...]} in document order."""
    hits = {}
    for pi, page in enumerate(doc.pages, start=1):
        for sent in _sentences(page):
            for v in finder(sent):
                hits.setdefault(v, []).append((pi, sent))
    return hits


def _proposal(item, hits):
    if not hits:
        return None
    order = sorted(hits, key=lambda v: (-len(hits[v]), hits[v][0][0]))
    page, sent = hits[order[0]][0]
    return Proposal(item=item, values=order, page=page, quote=sent[:300],
                    count={v: len(hits[v]) for v in order})


# ----------------------------------------------------------------------------- finders
_SF_LIST = re.compile(r"\bSF\s*-?\s*(\d{1,2})\s*(?:to|-|–|through)\s*(?:SF\s*-?\s*)?(\d{1,2})\b", re.I)
_SF_ONE = re.compile(r"\bSF\s*-?\s*=?\s*(\d{1,2})(?!\d)")
_SF_WORD = re.compile(r"spreading\s+factors?\s*(?:\(SF\)\s*)?(?:(?:of|=|:|was|were|is|are|set|to|equal|fixed|at)\s*){0,4}"
                      r"(\d{1,2})(?:\s*(?:,|and|or|to)\s*(\d{1,2}))*", re.I)

# sentences about LoRa in general, regulation or other work, not about this dataset's settings
_GENERIC = re.compile(r"sensitivit|such\s+as|e\.g\.|\bsupports?\b|\bcan\s+be\b|\ballows?\b|\bextend|in\s+general|"
                      r"typically|\bup\s+to\b|duty\s+cycle|regulat|\[\d+(?:[,–-]\s*\d+)*\]|previous|prior\s+work|"
                      r"literature|datasheet|data\s+sheet|range[sd]?\s+(?:from|between)|trade-?off|\bwhile\b|\bwhereas\b|"
                      r"\boffers?\b|\bbest\b|most\s+common|\bcompar", re.I)


def _specific(s):
    return not _GENERIC.search(s)


def _find_sf(s):
    if not _specific(s):
        return []
    out = []
    for a, b in _SF_LIST.findall(s):
        a, b = int(a), int(b)
        if 6 <= a <= b <= 12:
            out += list(range(a, b + 1))
    if not out:
        out = [int(x) for x in _SF_ONE.findall(s)]
        for m in _SF_WORD.finditer(s):
            out += [int(x) for x in re.findall(r"\d{1,2}", m.group(0))]
    return sorted({v for v in out if 6 <= v <= 12})


_KHZ = re.compile(r"(\d{1,3}(?:[.,]\d{1,2})?)\s*kHz", re.I)


def _find_bw(s):
    if not re.search(r"bandwidth|\bBW\b", s, re.I) or not _specific(s):
        return []
    out = []
    for x in _KHZ.findall(s):
        v = _num(x)
        if any(abs(v - b) < 0.06 for b in BW_VALUES_KHZ):
            out.append(min(BW_VALUES_KHZ, key=lambda b: abs(v - b)) * 1e3)
    return sorted(set(out))


_MHZ = re.compile(r"(\d{3}(?:[.,]\d{1,4})?)\s*MHz", re.I)


def _find_freq(s):
    if not re.search(r"frequen|carrier|channel|band|ISM|MHz", s, re.I) or not _specific(s):
        return []
    s = re.sub(r"\d{3}(?:[.,]\d+)?\s*[-–]\s*\d{3}(?:[.,]\d+)?\s*MHz", " ", s)   # band edges, not a carrier
    s = re.sub(r"\d{3}(?:[.,]\d+)?\s*MHz\s+(?:ISM\s+|SRD\s+)?band", " ", s, flags=re.I)   # a band's name
    out = [_num(x) * 1e6 for x in _MHZ.findall(s)]
    return sorted({round(v, -3) for v in out if 137e6 <= v <= 1020e6})


_DBM = re.compile(r"([+-]?\d{1,2}(?:[.,]\d)?)\s*dBm", re.I)


def _find_tx(s):
    if not re.search(r"transmi|\bTX\b|output\s+power|power\s+(?:level|of|was|set)|EIRP|ERP|\bemit", s, re.I):
        return []
    if re.search(r"sensitivity|RSSI|received", s, re.I) and not re.search(r"transmi|\bTX\b", s, re.I):
        return []
    return sorted({_num(x) for x in _DBM.findall(s) if -10 <= _num(x) <= 36})


def _find_cr(s):
    if not re.search(r"coding\s+rate|\bCR\b", s, re.I):
        return []
    return sorted({f"4/{x}" for x in re.findall(r"4\s*/\s*([5-8])", s)})


def _names(s, names):
    out, seen = [], set()
    for n in names:
        if n.lower() in seen:
            continue
        seen.add(n.lower())
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(n) + r"(?![A-Za-z0-9])", s, re.I):
            out.append(n)
    # drop a name contained in a longer one found in the same sentence (RFM95 inside RFM95W)
    return sorted({n for n in out if not any(n != m and n.lower() in m.lower() for m in out)})


_HEIGHT = re.compile(r"(\d{1,3}(?:[.,]\d{1,2})?)\s*(?:m|metres|meters)\b(?:\s*(?:above|high|height|agl|a\.g\.l\.))?",
                     re.I)


def _find_height(role):
    def f(s):
        if not re.search(r"height|above\s+(?:the\s+)?ground|\bAGL\b|mounted|installed|rooftop|roof|mast|tower|elevat",
                         s, re.I):
            return []
        if role == "gateway" and not re.search(r"gateway|base\s+station|receiver|\bGW\b|concentrator", s, re.I):
            return []
        if role == "node" and not re.search(r"node|end\s*device|transmitter|sensor|mote|device", s, re.I):
            return []
        return sorted({_num(x) for x in _HEIGHT.findall(s) if 0.1 <= _num(x) <= 300})
    return f


FINDERS = {
    "sf": _find_sf,
    "bw_hz": _find_bw,
    "freq_hz": _find_freq,
    "tx_power_dbm": _find_tx,
    "coding_rate": _find_cr,
    "receiver_hardware": lambda s: _names(s, CHIPS),
    "firmware": lambda s: _names(s, FIRMWARE),
    "gateway_height_m": _find_height("gateway"),
    "node_height_m": _find_height("node"),
}
LABELS = {"sf": "Spreading factor", "bw_hz": "Bandwidth", "freq_hz": "Carrier frequency",
          "tx_power_dbm": "Transmit power (dBm)", "coding_rate": "Coding rate",
          "receiver_hardware": "Radio hardware named", "firmware": "Firmware or library named",
          "gateway_height_m": "Gateway antenna height (m)", "node_height_m": "Node antenna height (m)"}


def extract(doc):
    """{item: Proposal} for every item the document mentions."""
    out = {}
    for item, f in FINDERS.items():
        p = _proposal(item, _scan(doc, f))
        if p:
            out[item] = p
    doc.found = list(out)
    return out


def fmt_value(item, v):
    if item == "bw_hz":
        return f"{v / 1e3:g} kHz"
    if item == "freq_hz":
        return f"{v / 1e6:g} MHz"
    if item == "sf":
        return f"SF{int(v)}"
    if item == "tx_power_dbm":
        return f"{v:g} dBm"
    if item.endswith("_m"):
        return f"{v:g} m"
    return str(v)


def table(props):
    import pandas as pd
    return pd.DataFrame([{"item": LABELS.get(k, k), "values found": ", ".join(fmt_value(k, v) for v in p.values[:8]),
                          "page": p.page, "first mention": p.quote} for k, p in props.items()])
