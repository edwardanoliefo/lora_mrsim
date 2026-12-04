"""
Dataset intake: find the columns a check or a training step needs, automatically first.

detect(raw, mode=...) matches column names loosely (case, spacing, units in brackets do not matter),
parses values (SF10, 125 kHz written as 125, 868.1 MHz written as 868.1), computes distance from
coordinates and a gateway position when no distance column exists, and tests each choice for
plausibility. It never falls back to the first column. An item it cannot settle is reported as
'missing', 'ambiguous', 'implausible' or 'conflict'; the interface then asks the user for that item
only. Values typed by the user are labelled 'user-supplied' in every report.

Measured values (RSSI, SNR, receiver input power) cannot be supplied by hand.
"""

import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NONE = "(none)"

# item -> (label, candidate names, required by mode, may the user type a constant?)
ITEMS = {
    "rssi":        ("RSSI (dBm)", ["rssi", "rssi_dbm", "pkt_rssi", "packet_rssi", "rssi_db", "rssi_pkt", "rssi_avg",
                                   "mean_rssi", "rssi_mean"], ("field", "fixed_path", "bench", "describe"), False),
    "snr":         ("SNR (dB)", ["snr", "lsnr", "snr_db", "pkt_snr", "packet_snr", "snr_avg", "mean_snr",
                                 "snr_mean"], (), False),
    "rssi_reg":    ("Raw RSSI register U", ["u", "raw", "rssi_raw", "rssi_reg", "pkt_rssi_reg", "rssi_register", "pktrssi"], (), False),
    "distance_m":  ("Distance (m)", ["distance_m", "distance", "dist", "dist_m", "range_m", "range", "distance_meters",
                                     "distance_metres", "d_m"], (), False),
    "tx_power_dbm": ("Transmit power (dBm)", ["tx_power_dbm", "tx_power", "transmission_power", "txpower", "tx_pwr",
                                              "power", "ptx", "tx_dbm", "transmit_power"], ("fixed_path",), True),
    "p_in_dbm":    ("Receiver input power (dBm)", ["p_in", "p_in_dbm", "rx_input_dbm", "input_dbm", "level_dbm",
                                                   "input_power"], ("bench",), False),
    "location_id": ("Location", ["location_id", "location", "loc", "site", "position", "point", "spot", "pos_id"],
                    (), False),
    "decoded":     ("Decoded flag", ["decoded", "received", "success", "delivered", "crc_ok", "rx_ok", "ok",
                                     "packet_received"], (), False),
    "fate":        ("Packet fate D (0-3)", ["d", "fate"], (), False),
    "sf":          ("Spreading factor", ["sf", "spreading_factor", "spreadingfactor", "spreading", "datr",
                                         "datarate", "data_rate"], ("field", "fixed_path", "bench", "describe"), True),
    "bw_hz":       ("Bandwidth", ["bw_hz", "bw", "bandwidth", "bw_khz", "bandwidth_hz", "bandwidth_khz", "datr"],
                    ("field", "fixed_path", "bench", "describe"), True),
    "freq_hz":     ("Carrier frequency", ["freq_hz", "freq", "frequency", "frequency_hz", "freq_mhz", "carrier",
                                          "carrier_hz", "channel_frequency", "f_hz"],
                    ("field", "fixed_path", "bench"), True),
    "block":       ("Time block", ["block", "run", "session", "batch"], (), False),
    "order":       ("Record order", ["order", "time", "timestamp", "utc", "datetime", "date_time", "seq", "fcnt",
                                     "counter", "frame_counter", "packet_id", "seqno"], (), False),
    "gateway":     ("Gateway id", ["gateway", "gw", "gateway_id", "gw_id", "gweui", "gateway_eui"], (), False),
}
ESP_NAMES = ["esp", "esp_dbm", "estimated_signal_power", "signal_power", "rssi_esp", "esp_cal", "calibrated_esp",
             "esp_calibrated", "estimated_power"]
COORD_NAMES = {"lat": ["lat", "latitude", "node_lat"], "lon": ["lon", "lng", "long", "longitude", "node_lon"],
               "alt": ["alt", "altitude", "height", "elevation", "node_alt", "h"]}
COORD_PAIR_NAMES = ["coordinates", "coordinate", "coords", "position_wgs84", "gps", "latlon", "lat_lon", "location_gps"]

PLAUSIBLE = {"rssi": (-160.0, 10.0), "snr": (-35.0, 35.0), "rssi_reg": (0.0, 255.0), "distance_m": (0.1, 3e5),
             "tx_power_dbm": (-10.0, 36.0), "p_in_dbm": (-160.0, 20.0)}
SF_OK = set(range(6, 13))
BW_OK = (7.8e3, 500e3)
FREQ_OK = (137e6, 1020e6)


def norm(name):
    """'RSSI (dBm)' -> 'rssi'; 'Spreading Factor' -> 'spreading_factor'."""
    s = re.sub(r"[\(\[\{].*?[\)\]\}]", " ", str(name)).strip().lower()
    s = re.sub(r"[^0-9a-z]+", "_", s).strip("_")
    return s


def _unit(name):
    m = re.search(r"[\(\[]\s*([^\)\]]+)\s*[\)\]]", str(name))
    return m.group(1).strip().lower() if m else ""


def _num(series):
    return pd.to_numeric(series, errors="coerce")


def parse_sf(series):
    """10, '10', 'SF10', 'SF10BW125' -> 10."""
    s = series.astype(str).str.upper()
    m = s.str.extract(r"SF\s*(\d{1,2})")[0]
    out = pd.to_numeric(m, errors="coerce")
    return out.fillna(_num(series))


def parse_bw(series, colname=""):
    """Hz; 'SF10BW125' -> 125e3; 125 -> 125e3 (values up to 1000 are kHz, whatever the label says)."""
    s = series.astype(str).str.upper()
    m = pd.to_numeric(s.str.extract(r"BW\s*(\d+(?:\.\d+)?)")[0], errors="coerce")
    v = m.fillna(_num(series))
    return v.where(v > 1000, v * 1e3)


def parse_freq(series, colname=""):
    """Hz; 868.1 -> 868.1e6; 868100 (kHz) -> 868.1e6; 868100000 -> itself."""
    v = _num(series)
    return np.where(v < 1e4, v * 1e6, np.where(v < 1e7, v * 1e3, v)).astype(float) if len(v) else v


def parse_bool(series):
    """0/1, true/false, yes/no, ok/fail, received/lost -> bool; anything else NaN."""
    mp = {"0": False, "0.0": False, "false": False, "no": False, "n": False, "fail": False, "failed": False,
          "lost": False, "crc_error": False, "error": False,
          "1": True, "1.0": True, "true": True, "yes": True, "y": True, "ok": True, "received": True,
          "success": True, "crc_ok": True}
    return series.astype(str).str.strip().str.lower().map(mp)


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371008.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


@dataclass
class Item:
    key: str
    label: str
    column: str = NONE
    source: str = ""          # column, derived, auto, user-supplied, sidebar
    status: str = "missing"   # ok, missing, ambiguous, implausible, conflict, not needed
    note: str = ""
    candidates: list = field(default_factory=list)
    required: bool = False
    can_supply: bool = False


@dataclass
class Intake:
    mode: str
    items: dict
    frame: pd.DataFrame = None       # standard columns, one row per kept record
    gateway: dict = None             # {'lat','lon','alt','source'}
    received_only: bool = False
    outcome: str = "unknown"         # received | attempts (one-way) | exchange (request-reply)
    counts: dict = field(default_factory=dict)
    wide_issues: list = field(default_factory=list)
    confirmed: bool = False          # the user has checked the interpretation
    dropped: dict = field(default_factory=dict)
    heights: dict = None             # suggested antenna heights from altitudes (nodes assumed 1.5 m above ground)
    conflicts: list = field(default_factory=list)   # data columns that disagree with the accompanying document
    document: dict = None            # name, sha256, doi of the accompanying document

    @property
    def blocking(self):
        return [it for it in self.items.values() if it.required and it.status != "ok"]

    @property
    def ok(self):
        return not self.blocking and self.frame is not None

    def table(self):
        return pd.DataFrame([{"item": it.label, "column": it.column if it.column != NONE else "",
                              "source": it.source, "status": it.status, "note": it.note}
                             for it in self.items.values() if it.status != "not needed" or it.column != NONE])

    def provenance(self):
        """Saved in every report: what came from the file and what the user typed."""
        out = {k: {"column": it.column, "source": it.source, "status": it.status, "note": it.note}
               for k, it in self.items.items() if it.status != "not needed"}
        if self.gateway:
            g = self.gateway
            out["gateway_position"] = {
                "column": "", "status": "ok",
                "source": "user-supplied" if g.get("source") == "user-supplied" else "file",
                "note": (f"lat {g['lat']:.6f}, lon {g['lon']:.6f}" + (f", alt {g['alt']:g} m" if np.isscalar(g.get("alt")) and g.get("alt") is not None else "")
                         if np.isscalar(g["lat"]) else "per-row gateway positions")
                        + ("" if g.get("source") == "user-supplied" else f" ({g.get('source')})")}
        out["rows"] = {"kept": 0 if self.frame is None else int(len(self.frame)), **self.dropped}
        out["received_only"] = self.received_only
        out["outcome"] = {"column": "", "status": "ok", "source": "user-supplied" if self.outcome != "unknown" else "",
                          "note": OUTCOME_LABEL.get(self.outcome, self.outcome)}
        for k_, v_ in self.counts.items():
            out[f"count: {k_}"] = {"column": "", "status": "ok", "source": "import", "note": str(v_)}
        pa = permitted_analyses(self)
        out["permitted analyses"] = {"column": "", "status": "ok", "source": "import",
                                     "note": "; ".join(f"{k}: {'yes' if v[0] else 'no'} ({v[1]})" for k, v in pa.items())}
        if self.frame is not None and "device" in self.frame:
            out["device"] = {"column": "", "status": "ok", "source": "user-supplied" if "slot" in self.frame else "column",
                             "note": f"{pd.Series(self.frame['device']).nunique()} devices"}
        if self.document:
            found = self.document.get("found") or []
            hw = [f for f in found if f in ("receiver_hardware", "firmware")]
            note = (f"{self.document.get('name')}; DOI {self.document.get('doi') or 'not found'}; "
                    f"SHA-256 {str(self.document.get('sha256'))[:16]}; ")
            if self.document.get("scanned"):
                note += "no extractable text"
            else:
                note += ("names " + " and ".join(h.replace("receiver_", "radio ").replace("_", " ") for h in hw)
                         if hw else "names no radio hardware or firmware")
            out["document"] = {"column": "", "status": "ok", "source": "file", "note": note}
        for i, c in enumerate(self.conflicts):
            out[f"conflict_{i + 1}"] = {"column": "", "status": "conflict", "source": "data vs document", "note": c}
        if self.heights:
            out["antenna_heights"] = {"column": "", "status": "ok", "source": "derived",
                                      "note": f"gateway {self.heights['gateway_m']:g} m, node {self.heights['node_m']:g} m "
                                              f"({self.heights['note']})"}
        return out

    def user_supplied(self):
        return [it.label for it in self.items.values() if it.source == "user-supplied"]


def _candidates(cols, names, exclude=()):
    """Exact match on the normalised name first, then whole-word token match."""
    nm = {c: norm(c) for c in cols}
    targets = [norm(n) for n in names]
    exact = [c for c in cols if nm[c] in targets]
    if exact:
        return exact, "exact"
    tok = []
    for c in cols:
        parts = set(nm[c].split("_"))
        if any(t and "_" not in t and t in parts for t in targets) and not (parts & set(exclude)):
            tok.append(c)
    return tok, "token"


def _plausible(key, v):
    lo, hi = PLAUSIBLE[key]
    f = v[np.isfinite(v)]
    if len(f) == 0:
        return False, "no numeric values"
    frac = float(((f >= lo) & (f <= hi)).mean())
    if frac < 0.99:
        return False, f"{1 - frac:.0%} of values outside {lo:g} to {hi:g} (median {np.median(f):g})"
    return True, f"median {np.median(f):.4g}"


_WIDE = re.compile(r"^(rssi|snr|esp|pkt_rssi|pkt_snr)_?(\d{1,3})$")
GW_TOKENS = {"ga", "gw", "gateway", "bs", "rx", "receiver", "base"}
NODE_TOKENS = {"ed", "node", "dev", "device", "tx", "sensor", "transmitter", "ue"}


def unwide(raw):
    """
    A wide archive stores one row per location (or burst) with repeated packets in numbered columns
    (RSSI1..RSSIn, SNR1..SNRn). Return one row per slot, the row's identity as location_id, the slot number,
    and a numeric order; other columns are repeated. Returns (frame, info). info is {} for a long file; for a
    wide file it holds the note, the source row count, the slots, and alignment issues between the RSSI and SNR
    columns (a slot number present for one value and not the other, or rows where one value of a slot is blank
    and the other is not).
    """
    groups = {}
    for c in raw.columns:
        m = _WIDE.match(norm(c))
        if m:
            groups.setdefault(m.group(1).replace("pkt_", ""), {})[int(m.group(2))] = c
    if "rssi" not in groups and "esp" not in groups:
        return raw, {}
    val = "rssi" if "rssi" in groups else "esp"
    if len(groups[val]) < 2:
        return raw, {}
    snr_g = groups.get("snr", {})
    ks = sorted(set(groups[val]) | set(snr_g))
    issues = []
    for k in ks:
        if k not in groups[val]:
            issues.append({"slot": k, "problem": f"{snr_g[k]} has no matching {val.upper()}{k} column", "rows": len(raw)})
        elif snr_g and k not in snr_g:
            issues.append({"slot": k, "problem": f"{groups[val][k]} has no matching SNR{k} column", "rows": len(raw)})
        elif snr_g:
            rv, sv = _num(raw[groups[val][k]]).notna(), _num(raw[snr_g[k]]).notna()
            mism = int((rv ^ sv).sum())
            if mism:
                issues.append({"slot": k, "problem": f"{mism} rows have only one of {groups[val][k]} and {snr_g[k]}",
                               "rows": mism})
    wide_cols = {c for g in groups.values() for c in g.values()}
    keep = [c for c in raw.columns if c not in wide_cols]
    rid = None
    for c in keep:
        if norm(c) in ("id", "row_id", "measurement_id", "point_id", "location_id", "position"):
            rid = c
            break
    base = raw[keep].reset_index(drop=True)
    loc = base[rid].astype(str).to_numpy() if rid else (np.arange(len(base)) + 1).astype(str)
    t0, tcol = None, None
    for c in keep:
        if norm(c) in ("timestamp", "time", "datetime", "date_time", "utc"):
            t0, tcol = _to_seconds(base[c]), c
            break
    frames = []
    for k in ks:
        f = base.copy()
        f["location_id"] = loc
        f["packet"] = k
        f["RSSI" if val == "rssi" else "ESP"] = (_num(raw[groups[val][k]]).to_numpy() if k in groups[val]
                                                 else np.full(len(base), np.nan))
        if snr_g:
            f["SNR"] = _num(raw[snr_g[k]]).to_numpy() if k in snr_g else np.full(len(base), np.nan)
        f["order"] = (t0 if t0 is not None else np.arange(len(base), dtype=float) * 1000.0) + k * 1e-3
        frames.append(f)
    long = pd.concat(frames, ignore_index=True).sort_values(["order"]).reset_index(drop=True)
    long = long.drop(columns=[c for c in (rid, tcol) if c and c in long])   # carried by location_id and order
    note = (f"wide file: {len(base)} rows x {len(ks)} slots ({val.upper()} and SNR, slots {ks[0]}..{ks[-1]}) reshaped "
            f"to one row per slot; location = {'column ' + repr(rid) if rid else 'row number'}; order = "
            + (f"{tcol!r} plus slot number" if tcol else "row and slot number"))
    return long, {"note": note, "source_rows": len(base), "slots": ks, "issues": issues}


def _to_seconds(series):
    v = pd.to_numeric(series, errors="coerce")
    if v.notna().mean() > 0.95:
        return v.to_numpy(float)
    t = pd.to_datetime(series.astype(str).str.replace(r"(\d{2}/\d{2}/\d{4})-", r"\1 ", regex=True),
                       dayfirst=True, errors="coerce", format="mixed")
    if t.notna().mean() > 0.95:
        return ((t - t.min()).dt.total_seconds()).to_numpy(float)
    return np.arange(len(series), dtype=float)


def detect(raw, *, mode="field", overrides=None, supplied=None, rssi_is_register=False, require_snr=False,
           from_document=None):
    """
    raw        the file as read (after any row filter)
    mode       'field', 'fixed_path', 'bench' or 'describe' (archived values, no training)
    overrides  {item: column or NONE} chosen by the user in the detection report
    supplied   {item: value} typed by the user for items detection could not settle:
               sf, bw_hz, freq_hz, tx_power_dbm (constants); 'scope' ('received' or 'attempts');
               'gateway' ({'lat','lon','alt'}); 'distance_from' ('coordinates' to accept computed distance)
    """
    overrides = dict(overrides or {})
    supplied = dict(supplied or {})
    from_document = dict(from_document or {})    # {item: {"value", "page", "quote", "document"}} accepted by the user
    conflicts = []
    n_source = len(raw)
    raw, wide = unwide(raw)
    wide_note = wide.get("note", "")
    excluded_slots = sorted({int(k) for k in (supplied.get("exclude_slots") or [])})
    n_excluded = 0
    if wide and excluded_slots:
        drop_ = raw["packet"].isin(excluded_slots)
        n_excluded = int(drop_.sum())
        raw = raw[~drop_].reset_index(drop=True)
    cols = list(raw.columns)
    items = {}
    esp_note = [False]
    for k, (label, names, req_modes, can) in ITEMS.items():
        items[k] = Item(k, label, required=mode in req_modes, can_supply=can)
    if require_snr:
        items["snr"].required = True
    if mode == "field" or mode == "describe":
        items["distance_m"].required = True
    open_issues = [i for i in wide.get("issues", []) if i["slot"] not in excluded_slots]
    if wide.get("issues"):
        it_a = Item("slot_alignment", "Numbered RSSI/SNR columns", required=True)
        if open_issues and not supplied.get("slots_resolved"):
            it_a.status = "missing"
            it_a.note = "; ".join(f"slot {i['slot']}: {i['problem']}" for i in open_issues)
        else:
            it_a.status, it_a.source = "ok", "user-supplied"
            it_a.note = ((f"excluded slots {', '.join(map(str, excluded_slots))}; " if excluded_slots else "")
                         + ("kept as is: " + "; ".join(f"slot {i['slot']}: {i['problem']}" for i in open_issues)
                            if open_issues else "all flagged slots excluded"))
        items["slot_alignment"] = it_a

    # ------------------------------------------------------------------ column choice
    excl = {"rssi": ("snr", "noise", "reg", "register", "std", "sd"), "snr": ("std", "sd"),
            "tx_power_dbm": ("rssi", "rx", "noise"), "order": ()}
    for k, it in items.items():
        if k not in ITEMS:
            continue
        if k in overrides:
            it.column = overrides[k]
            it.source = "column (chosen)" if it.column != NONE else ""
            it.candidates = [it.column]
            continue
        cands, how = _candidates(cols, ITEMS[k][1], excl.get(k, ()))
        if k == "rssi" and rssi_is_register:
            cands, how = _candidates(cols, ITEMS["rssi_reg"][1] + ITEMS["rssi"][1], ())
        if k == "rssi" and not cands and not rssi_is_register:
            cands, how = _candidates(cols, ESP_NAMES, ())         # an archive of (calibrated) ESP
            if len(cands) == 1:
                esp_note[0] = True
        if k == "fate":          # a bare 'D' only when it holds 0-3
            cands = [c for c in cands if _num(raw[c]).dropna().isin([0, 1, 2, 3]).all() and len(_num(raw[c]).dropna())]
        it.candidates = cands
        if len(cands) == 1:
            it.column, it.source = cands[0], "column"
        elif len(cands) > 1:
            it.status, it.note = "ambiguous", "several candidate columns: " + ", ".join(map(str, cands))

    # never let one column serve two measured items
    used = {}
    for k in ("rssi", "snr", "distance_m", "tx_power_dbm", "p_in_dbm"):
        c = items[k].column
        if c != NONE:
            if c in used:
                for kk in (k, used[c]):
                    items[kk].status, items[kk].note = "ambiguous", f"column '{c}' matched two items"
                    items[kk].column = NONE
            else:
                used[c] = k

    d = raw.copy()
    dropped = {}

    # ------------------------------------------------------------------ gateway rows and coordinates
    lat = lon = alt = None
    pair = [c for c in cols if norm(c) in COORD_PAIR_NAMES or norm(c).startswith("coordinate")]
    if pair:
        parts = d[pair[0]].astype(str).str.split(r"[,;\s]+", expand=True, regex=True)
        parts = parts.apply(pd.to_numeric, errors="coerce")
        if parts.shape[1] >= 2 and parts[0].notna().mean() > 0.9:
            lat, lon = parts[0], parts[1]
            alt = parts[2] if parts.shape[1] >= 3 else None
            coord_src = f"'{pair[0]}' (lat,lon" + (",alt" if alt is not None else "") + ")"
    gw_cols = None
    if lat is None:
        # gateway and node coordinates in separate columns (Latitude_GA, Longitude_ED, gw_lat, node_lon ...)
        def role(c):
            t = set(norm(c).split("_"))
            return "gw" if t & GW_TOKENS else ("node" if t & NODE_TOKENS else None)
        rc = {(kind, r_): [] for kind in ("lat", "lon", "alt") for r_ in ("gw", "node")}
        for c in cols:
            t = set(norm(c).split("_"))
            for kind, names in COORD_NAMES.items():
                if t & set(names) and role(c):
                    rc[(kind, role(c))].append(c)
        if all(len(rc[(k_, r_)]) == 1 for k_ in ("lat", "lon") for r_ in ("gw", "node")):
            lat, lon = _num(d[rc[("lat", "node")][0]]), _num(d[rc[("lon", "node")][0]])
            alt = _num(d[rc[("alt", "node")][0]]) if len(rc[("alt", "node")]) == 1 else None
            gw_cols = {"lat": rc[("lat", "gw")][0], "lon": rc[("lon", "gw")][0],
                       "alt": rc[("alt", "gw")][0] if len(rc[("alt", "gw")]) == 1 else None}
            coord_src = (f"node '{rc[('lat', 'node')][0]}', '{rc[('lon', 'node')][0]}' and gateway "
                         f"'{gw_cols['lat']}', '{gw_cols['lon']}'")
    if lat is None:
        cl = {k: _candidates(cols, v, ())[0] for k, v in COORD_NAMES.items()}
        if len(cl["lat"]) == 1 and len(cl["lon"]) == 1:
            lat, lon = _num(d[cl["lat"][0]]), _num(d[cl["lon"][0]])
            alt = _num(d[cl["alt"][0]]) if len(cl["alt"]) == 1 else None
            coord_src = f"'{cl['lat'][0]}', '{cl['lon'][0]}'" + (f", '{cl['alt'][0]}'" if alt is not None else "")
    rssi_col = items["rssi"].column
    r_raw = _num(d[rssi_col]) if rssi_col != NONE else pd.Series(np.nan, index=d.index)
    txt = d.astype(str).apply(lambda s: s.str.lower().str.contains(r"\bgateway\b|\bgw\b", regex=True)).any(axis=1)
    gw_rows = txt & r_raw.isna()
    gw = None
    if gw_rows.any():
        if lat is not None and gw_rows.sum() == 1:
            i = gw_rows.idxmax()
            gw = {"lat": float(lat[i]), "lon": float(lon[i]),
                  "alt": float(alt[i]) if alt is not None and np.isfinite(alt[i]) else None, "source": "gateway row in file"}
        dropped["gateway rows"] = int(gw_rows.sum())
        keep = ~gw_rows
        d, r_raw = d[keep], r_raw[keep]
        if lat is not None:
            lat, lon = lat[keep], lon[keep]
            alt = alt[keep] if alt is not None else None
    if gw_cols is not None:
        glat, glon = _num(d[gw_cols["lat"]]), _num(d[gw_cols["lon"]])
        galt = _num(d[gw_cols["alt"]]) if gw_cols["alt"] else None
        const = glat.nunique() == 1 and glon.nunique() == 1
        gw = {"lat": float(glat.iloc[0]) if const else glat.to_numpy(float),
              "lon": float(glon.iloc[0]) if const else glon.to_numpy(float),
              "alt": (float(galt.iloc[0]) if const else galt.to_numpy(float)) if galt is not None else None,
              "source": "gateway columns in file" + ("" if const else f" ({glat.nunique()} positions)")}
    if "gateway" in supplied and supplied["gateway"]:
        g = supplied["gateway"]
        gw = {"lat": float(g["lat"]), "lon": float(g["lon"]),
              "alt": None if g.get("alt") in (None, "") else float(g["alt"]), "source": "user-supplied"}

    # ------------------------------------------------------------------ build the standard frame
    out = pd.DataFrame(index=d.index)

    def take(k):
        it = items[k]
        if it.column == NONE:
            return None
        if it.column not in d:
            it.status, it.note, it.column = "missing", "column not in file", NONE
            return None
        return d[it.column]

    # measured values
    for k in ("rssi", "snr", "distance_m", "p_in_dbm"):
        s = take(k)
        it = items[k]
        if s is None:
            if it.status != "ambiguous":
                it.status = "missing" if it.required else "not needed"
            continue
        v = _num(s)
        key = "rssi_reg" if (k == "rssi" and rssi_is_register) else k
        ok, note = _plausible(key, v.to_numpy(float))
        if k == "distance_m" and "km" in _unit(it.column):
            v = v * 1e3
            ok, note = _plausible(key, v.to_numpy(float))
            note += " (km converted to m)"
        it.status, it.note = ("ok" if ok else "implausible"), note
        if k == "rssi" and esp_note[0]:
            it.note += ("; this column holds ESP (estimated signal power), not packet RSSI: declare the reporting "
                        "chain with an 'ESP from ...' form and its calibration a, b")
        if ok:
            out[k] = v

    # distance from coordinates
    if "distance_m" not in out and mode in ("field", "describe") and lat is not None:
        it = items["distance_m"]
        if gw is None:
            it.status = "missing"
            it.note = f"coordinates found in {coord_src}; gateway position needed"
            it.candidates = ["coordinates"]
        else:
            h = haversine_m(gw["lat"], gw["lon"], lat.to_numpy(float), lon.to_numpy(float))
            if alt is not None and gw.get("alt") is not None:
                h = np.sqrt(h ** 2 + (alt.to_numpy(float) - gw["alt"]) ** 2)
            ok, note = _plausible("distance_m", h)
            it.column, it.source = "coordinates", "derived"
            it.status = "ok" if ok else "implausible"
            it.note = (f"from {coord_src}; {note}" if gw_cols is not None
                       else f"from {coord_src} and the gateway ({gw['source']}); {note}")
            if ok:
                out["distance_m"] = h
                if items["location_id"].column == NONE:
                    out["location_id"] = (lat.round(6).astype(str) + "," + lon.round(6).astype(str)).to_numpy()
                    items["location_id"].column, items["location_id"].source = "coordinates", "derived"
                    items["location_id"].status, items["location_id"].note = "ok", "one location per coordinate"

    # location
    it = items["location_id"]
    if "location_id" not in out:
        s = take("location_id")
        if s is not None:
            out["location_id"] = s.to_numpy()
            it.status, it.note = "ok", f"{s.nunique()} locations"
        elif "distance_m" in out:
            out["location_id"] = out["distance_m"].round(0).to_numpy()
            it.column, it.source, it.status, it.note = "distance", "derived", "ok", "one location per distance (1 m)"
        elif "tx_power_dbm" in items and mode == "fixed_path":
            it.status = "not needed"
        else:
            it.status = "not needed" if mode == "bench" else ("missing" if it.required else "not needed")

    # decoded and scope
    it = items["decoded"]
    s = take("decoded")
    received_only = False
    outcome = "unknown"
    if s is not None:
        b = parse_bool(s)
        if b.isna().mean() > 0.01:
            it.status, it.note = "implausible", f"{int(b.isna().sum())} values are not 0/1, true/false, yes/no"
        else:
            out["decoded"] = b.fillna(False).astype(bool)
            outcome = "attempts"
            it.status, it.note = "ok", f"{int(out['decoded'].sum())} of {len(out)} decoded"
    if "decoded" not in out and items["fate"].column != NONE:
        f = _num(d[items["fate"].column])
        out["decoded"] = (f == 3).to_numpy()
        outcome = "attempts"
        it.column, it.source, it.status, it.note = items["fate"].column, "derived", "ok", "decoded = fate D == 3"
    if "decoded" not in out and it.status != "implausible":
        scope = supplied.get("scope")
        has_r = r_raw.notna() if rssi_col != NONE else pd.Series(False, index=d.index)
        if scope == "received" or (scope is None and len(has_r) and has_r.all()):
            out["decoded"] = True
            received_only = True
            outcome = "received"
            it.column, it.source, it.status = "", "auto" if scope is None else "user-supplied", "ok"
            it.note = "file holds received packets only; loss tests are not possible"
            if not has_r.all():
                keep_rows = has_r.to_numpy()
                dropped["empty rows (no RSSI)"] = int((~keep_rows).sum())
                out = out[keep_rows]
                d, r_raw = d[keep_rows], r_raw[keep_rows]
                if lat is not None:
                    lat, lon = lat[keep_rows], lon[keep_rows]
                    alt = alt[keep_rows] if alt is not None else None
                if gw is not None and not np.isscalar(gw["lat"]):
                    gw = dict(gw, lat=gw["lat"][keep_rows], lon=gw["lon"][keep_rows],
                              alt=None if gw.get("alt") is None or np.isscalar(gw["alt"]) else gw["alt"][keep_rows])
        elif scope == "exchange":
            out["decoded"] = has_r.to_numpy()
            outcome = "exchange"
            it.column, it.source, it.status = "", "user-supplied", "ok"
            it.note = (f"request-reply slots: {int(has_r.sum())} of {len(has_r)} exchanges completed; an empty slot "
                       "mixes uplink and downlink failure, so checks and training use completed slots only")
        elif scope == "attempts":
            out["decoded"] = has_r.to_numpy()
            outcome = "attempts"
            it.column, it.source, it.status = "", "user-supplied", "ok"
            it.note = f"one-way transmission attempts: received where RSSI is present ({int(has_r.sum())} of {len(has_r)})"
        else:
            it.status = "missing"
            it.note = (f"{int((~has_r).sum())} of {len(has_r)} records have no RSSI: say what an empty RSSI cell means"
                       if len(has_r) and has_r.any() else "say which rows the file holds")
    it.required = True
    if items["fate"].column != NONE:
        out["D"] = _num(d[items["fate"].column]).to_numpy()
        items["fate"].status = "ok"
    else:
        items["fate"].status = "not needed"

    # radio configuration
    for k, parser in (("sf", parse_sf), ("bw_hz", parse_bw), ("freq_hz", parse_freq)):
        it = items[k]
        s = take(k)
        if s is not None:
            v = pd.Series(parser(s), index=d.index).astype(float)
            dec_mask = out["decoded"].to_numpy(bool) if "decoded" in out else np.ones(len(v), bool)
            vv = v[dec_mask]
            bad = int(vv.isna().sum())
            if k == "sf":
                out_rng = sorted(set(vv.dropna().astype(int)) - SF_OK)
            elif k == "bw_hz":
                out_rng = sorted(set(vv.dropna()[(vv.dropna() < BW_OK[0]) | (vv.dropna() > BW_OK[1])]))
            else:
                out_rng = sorted(set(vv.dropna()[(vv.dropna() < FREQ_OK[0]) | (vv.dropna() > FREQ_OK[1])]))
            if bad or out_rng:
                it.status = "implausible"
                it.note = (f"{bad} decoded rows without a value" if bad else "") + \
                          (("; " if bad else "") + f"values out of range: {out_rng[:5]}" if out_rng else "")
            else:
                out[k] = v.fillna(vv.mode().iloc[0] if len(vv.dropna()) else np.nan)
                u = sorted(vv.unique())
                lab = {"sf": lambda x: f"SF{int(x)}", "bw_hz": lambda x: f"{x / 1e3:g} kHz",
                       "freq_hz": lambda x: f"{x / 1e6:g} MHz"}[k]
                it.status, it.note = "ok", ", ".join(lab(x) for x in u[:6]) + (" ..." if len(u) > 6 else "")
                if k in from_document:
                    dv = float(from_document[k]["value"])
                    tol = 0.5 if k == "sf" else (100.0 if k == "bw_hz" else 50e3)
                    if not any(abs(dv - x) <= tol for x in u):
                        msg = (f"{it.label}: the data say {', '.join(lab(x) for x in u[:4])}; the document says "
                               f"{lab(dv)} (page {from_document[k].get('page', '?')})")
                        conflicts.append(msg)
                        it.note += f"; CONFLICT with the document ({lab(dv)}, page {from_document[k].get('page', '?')})"
                if k in supplied and supplied[k] not in (None, ""):
                    it.note += f"; the typed value ({supplied[k]}) is ignored because the file has this column"
        if k not in out and it.status != "implausible" and k in from_document:
            val = float(from_document[k]["value"])
            out[k] = val
            it.column, it.source, it.status = "", f"document p. {from_document[k].get('page', '?')}", "ok"
            it.note = ({"sf": f"SF{int(val)}", "bw_hz": f"{val / 1e3:g} kHz", "freq_hz": f"{val / 1e6:g} MHz"}[k]
                       + f" — \"{str(from_document[k].get('quote', ''))[:160]}\"")
        elif k not in out and it.status != "implausible" and k in supplied and supplied[k] not in (None, ""):
            val = float(supplied[k])
            if k == "bw_hz" and val <= 1000:
                val *= 1e3
            if k == "freq_hz":
                val = float(parse_freq(pd.Series([val]))[0])
            out[k] = val
            it.column, it.source, it.status = "", "user-supplied", "ok"
            it.note = {"sf": f"SF{int(val)}", "bw_hz": f"{val / 1e3:g} kHz", "freq_hz": f"{val / 1e6:g} MHz"}[k]
        elif k not in out and it.status not in ("implausible", "ambiguous"):
            it.status = "missing" if it.required else "not needed"

    # transmit power (fixed path needs it as x; field keeps it if present)
    it = items["tx_power_dbm"]
    s = take("tx_power_dbm")
    if s is not None:
        v = _num(s)
        ok, note = _plausible("tx_power_dbm", v.to_numpy(float))
        it.status, it.note = ("ok" if ok else "implausible"), note
        if ok:
            out["tx_power_dbm"] = v
            if "tx_power_dbm" in from_document:
                dv = float(from_document["tx_power_dbm"]["value"])
                if not (np.abs(v.dropna().unique() - dv) <= 0.5).any():
                    msg = (f"{it.label}: the data say {', '.join(f'{x:g}' for x in sorted(v.dropna().unique())[:4])} dBm; "
                           f"the document says {dv:g} dBm (page {from_document['tx_power_dbm'].get('page', '?')})")
                    conflicts.append(msg)
                    it.note += f"; CONFLICT with the document ({dv:g} dBm)"
    elif "tx_power_dbm" in from_document and mode != "fixed_path":
        fdoc = from_document["tx_power_dbm"]
        out["tx_power_dbm"] = float(fdoc["value"])
        it.source, it.status = f"document p. {fdoc.get('page', '?')}", "ok"
        it.note = f"{float(fdoc['value']):g} dBm — \"{str(fdoc.get('quote', ''))[:160]}\""
    elif "tx_power_dbm" in supplied and supplied["tx_power_dbm"] not in (None, "") and mode != "fixed_path":
        out["tx_power_dbm"] = float(supplied["tx_power_dbm"])
        it.source, it.status, it.note = "user-supplied", "ok", f"{float(supplied['tx_power_dbm']):g} dBm"
    elif it.status != "ambiguous":
        it.status = "missing" if it.required else "not needed"
    if mode == "fixed_path":
        it.can_supply = False   # the power steps are the experiment; they must come from the file

    # slot and device (wide files: packet number; mapping typed from the paper)
    if "packet" in d:
        out["slot"] = d["packet"].to_numpy()
        dm = supplied.get("device_map") or {}
        if dm:
            out["device"] = [dm.get(int(k_), f"slot {int(k_)}") for k_ in d["packet"].to_numpy()]
    if "device" not in out:
        dc, _ = _candidates(list(d.columns), ["device", "device_id", "dev_eui", "deveui", "end_device", "ed_id",
                                              "node_eui", "dev_addr", "devaddr"], ())
        if len(dc) == 1:
            out["device"] = d[dc[0]].astype(str).to_numpy()

    # optional descriptors
    for k in ("block", "order", "gateway", "rssi_reg"):
        s = take(k)
        if s is not None and not (k == "rssi_reg" and items["rssi"].column == items[k].column):
            out[k] = _to_seconds(s) if k == "order" else s.to_numpy()
            items[k].status = "ok"
        elif items[k].status != "ambiguous":
            items[k].status = "not needed"

    heights = None
    if gw is not None and np.isscalar(gw.get("alt")) and gw.get("alt") is not None and alt is not None \
            and np.isfinite(alt).any():
        rel = gw["alt"] - float(np.nanmedian(alt.to_numpy(float)))
        heights = {"gateway_m": round(max(1.5, rel + 1.5), 1), "node_m": 1.5,
                   "note": f"gateway {gw['alt']:g} m altitude, nodes median {np.nanmedian(alt.to_numpy(float)):.1f} m; "
                           "nodes assumed 1.5 m above ground"}
    if wide_note:
        dropped["reshaped"] = wide_note
    counts = {"source rows": n_source}
    if wide:
        counts["slots per row"] = len(wide["slots"])
        counts["scheduled slots"] = n_source * len(wide["slots"])
        if n_excluded:
            counts["excluded slots (user)"] = n_excluded
    for k_, v_ in dropped.items():
        if k_ != "reshaped":
            counts[f"set aside: {k_}"] = v_
    if "decoded" in out:
        n_rec, n_ok = len(out), int(np.asarray(out["decoded"]).astype(bool).sum())
        lab = {"exchange": ("exchanges imported", "completed exchanges", "incomplete exchanges"),
               "attempts": ("attempts imported", "received packets", "lost packets"),
               "received": ("records imported", "received packets", None)}.get(outcome, ("records", "with RSSI", "without RSSI"))
        counts[lab[0]] = n_rec
        counts[lab[1]] = n_ok
        if lab[2]:
            counts[lab[2]] = n_rec - n_ok
        if outcome == "exchange" and "location_id" in out:
            per = pd.Series(np.asarray(out["decoded"]).astype(bool)).groupby(np.asarray(out["location_id"])).sum()
            counts["locations"] = int(len(per))
            counts["locations with no completed exchange"] = int((per == 0).sum())
    inter = Intake(mode=mode, items=items, gateway=gw, received_only=received_only, dropped=dropped,
                   heights=heights, conflicts=conflicts, outcome=outcome, counts=counts,
                   wide_issues=wide.get("issues", []))
    if not inter.blocking:
        inter.frame = out
    return inter


def split_configs(frame):
    """Yield ((sf, bw_hz, freq_hz), part) for each radio configuration in an intake frame."""
    keys = [k for k in ("sf", "bw_hz", "freq_hz") if k in frame]
    if not keys:
        yield (None, None, None), frame
        return
    for vals, part in frame.groupby(keys):
        vals = vals if isinstance(vals, tuple) else (vals,)
        cfg = dict(zip(keys, vals))
        yield (cfg.get("sf"), cfg.get("bw_hz"), cfg.get("freq_hz")), part


def config_label(sf, bw, freq=None):
    s = f"SF{int(sf)} {bw / 1e3:g} kHz" if sf is not None and bw is not None else "one configuration"
    return s + (f" {freq / 1e6:g} MHz" if freq is not None and math.isfinite(freq) else "")


OUTCOME_LABEL = {"received": "received packets only (no loss information)",
                 "attempts": "one-way transmission attempts (empty = packet not received)",
                 "exchange": "request-reply exchanges (empty = exchange not completed, uplink or downlink)",
                 "unknown": "not stated"}


def permitted_analyses(intake, chain_status=None):
    """What the imported dataset supports. Returns {analysis: (allowed, reason)}."""
    o = intake.outcome
    chain_ok = chain_status in ("IDENTIFIED", "DECLARED", "RAW_REGISTERS_VERIFIED")
    out = {
        "recorded RSSI/SNR prediction": (o != "unknown", "received or completed records; no chain needed"),
        "one-way loss rate and loss tests": (o == "attempts",
                                             {"attempts": "empty records are lost packets",
                                              "exchange": "an incomplete exchange may be an uplink or downlink loss",
                                              "received": "no lost packets recorded",
                                              "unknown": "outcome not stated"}[o]),
        "exchange-completion prediction": (o == "exchange", "every scheduled slot counts, zero-reply locations included"
                                           if o == "exchange" else "not a request-reply file"),
        "receiver-aware fit": (o != "unknown" and (chain_status is None or chain_ok),
                               "after the reporting chain is established" if chain_status is None
                               else f"chain {chain_status}"),
    }
    return out


def parse_device_map(text):
    """'1,5=A; 2,6=B' or '1-4=frame1; 5-8=frame2' -> {1: 'A', 5: 'A', 2: 'B', 6: 'B'}. Raises ValueError."""
    out = {}
    for part in re.split(r"[;\n]+", text or ""):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"'{part}': write slots=device, e.g. 1,5=A")
        lhs, rhs = part.split("=", 1)
        label = rhs.strip()
        if not label:
            raise ValueError(f"'{part}': device label is empty")
        for tok in lhs.split(","):
            tok = tok.strip()
            m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", tok)
            ks = range(int(m.group(1)), int(m.group(2)) + 1) if m else [int(tok)] if tok.isdigit() else None
            if ks is None:
                raise ValueError(f"'{tok}' is not a slot number or range")
            for k in ks:
                if k in out and out[k] != label:
                    raise ValueError(f"slot {k} is given two devices")
                out[k] = label
    return out


def device_offsets(frame, value="rssi"):
    """
    Offset of each device: median over locations of (device's mean value - mean of all devices at that location),
    from decoded rows at locations where at least two devices reported. Same-location comparison removes the
    propagation; what is left is board offset plus small-scale fading around the location.
    """
    f = frame[frame["decoded"].astype(bool)] if "decoded" in frame else frame
    f = f[np.isfinite(pd.to_numeric(f[value], errors="coerce"))]
    if "device" not in f or "location_id" not in f or f.empty:
        return pd.DataFrame()
    m = f.groupby(["location_id", "device"])[value].mean().unstack()
    m = m[m.notna().sum(axis=1) >= 2]
    if m.empty:
        return pd.DataFrame()
    dev = m.sub(m.mean(axis=1), axis=0)
    out = pd.DataFrame({"device": dev.columns,
                        f"{value} offset, median (dB)": dev.median().to_numpy(),
                        "spread across locations, IQR (dB)": (dev.quantile(0.75) - dev.quantile(0.25)).to_numpy(),
                        "locations": dev.notna().sum().to_numpy(),
                        "packets": f.groupby("device").size().reindex(dev.columns).to_numpy()})
    return out
