"""Read bench run folders as the logger writes them and build one row per attempt.

Accepted files, recognised by content, not by name:
  trigger table      columns trigger_utc and verdict (CSV or tab-separated .txt)
  packet events      columns trigger_utc, U, V, crc_err
  run metadata       JSON with "run" and "thresholds"
  per-attempt CSV    already joined: an input-power column, U and D or decoded
  AWGN readback      columns cn_inchannel_db, block, cell, utc (generator noise read back per cell)
  idle noise         columns kind, block, cell, noise_mean_code (RegRssiValue sampled between packets,
                     RF off and AWGN-only; cell_noise.csv). Returned as info["idle_noise"], with the
                     added noise of each sample joined from the attempts (1.1.0).
Other files (radio_config.jsonl, sentinel_reference.json, ...) are listed and skipped.

Added noise N_ext (dBm, in the receiver channel) is taken, in this order of preference, from:
  1. an N_ext column already in the data;
  2. the AWGN readback: N_ext = P_in - cn_inchannel_db (in-channel C/N logged for the cell);
  3. the cell's C/N setting cn_db, corrected for the generator noise bandwidth when it is given:
     N_ext = P_in - cn_db - 10 log10(B_noise / B_channel).

Several runs may be loaded together. Each attempt keeps a `run` label so it stays traceable.
"""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["part", "trigger_utc", "block", "cell", "trial"]
POWER_NAMES = ["P_in", "rx_input_dbm", "input_dbm", "p_in_dbm", "level_dbm"]


def _read_table(name, data):
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    first = text.split("\n", 1)[0]
    sep = "\t" if first.count("\t") > first.count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=sep)


def _kind(name, data):
    low = name.lower()
    if low.endswith(".json"):
        try:
            obj = json.loads(data)
        except Exception:
            return "other", None
        if isinstance(obj, dict) and "thresholds" in obj and "run" in obj:
            return "metadata", obj
        return "other", None
    if low.endswith(".jsonl"):
        return "other", None
    try:
        df = _read_table(name, data)
    except Exception:
        return "other", None
    cols = set(df.columns)
    if {"trigger_utc", "U", "V", "crc_err"} <= cols:
        return "packets", df
    if {"trigger_utc", "verdict"} <= cols:
        return "triggers", df
    if {"cn_inchannel_db", "block", "cell"} <= cols:
        return "awgn", df
    if {"kind", "block", "cell", "noise_mean_code"} <= cols:
        return "idle", df
    if "U" in cols and (cols & set(POWER_NAMES)) and (cols & {"D", "decoded"}):
        return "attempts", df
    return "other", None


def _fate(att):
    d = np.where(att["U"].isna(), 0, np.where(att["crc_err"].fillna(0) == 1, 2, 3))
    if "verdict" in att:                      # a CRC event with no logged packet line still counts as D=2
        d = np.where((d == 0) & (att["verdict"] == "CRC_ONLY"), 2, d)
    return d


def _assign_run(utc, starts):
    """Label each timestamp with the latest run whose start precedes it; None where impossible."""
    t = pd.to_datetime(utc, utc=True, errors="coerce")
    if not starts or not t.notna().all() or not (t >= starts[0][0]).all():
        return None
    edges = [st.tz_convert(None) if st.tzinfo else st for st, _ in starts]
    idx = np.searchsorted(np.array(edges, dtype="datetime64[ns]"),
                          t.dt.tz_convert(None).to_numpy(dtype="datetime64[ns]"), side="right") - 1
    return [starts[i][1] for i in idx]


def load_run_files(files, noise_bw_hz=None):
    """files: list of (name, bytes). Returns (attempts DataFrame, info dict).
    noise_bw_hz: generator noise bandwidth (Hz), used only when N_ext must be inferred from cn_db."""
    trig, pk, att_ready, metas, skipped, inventory, awgn, idle = [], [], [], [], [], [], [], []
    lib_lines = None
    for name, data in files:
        kind, obj = _kind(name, data)
        inventory.append((name, kind))
        stem = Path(name).stem
        if kind == "triggers":
            trig.append(obj.assign(_file=f"{stem}_{len(trig) + 1}" if trig else stem))
        elif kind == "packets":
            pk.append(obj)
        elif kind == "attempts":
            att_ready.append(obj.assign(run=obj["run"] if "run" in obj else stem))
        elif kind == "metadata":
            metas.append(obj)
        elif kind == "awgn":
            awgn.append(obj)
        elif kind == "idle":
            idle.append(obj)
        else:
            skipped.append(name)

    msgs = []
    runs_meta = {}
    for m in metas:                           # several JSONs of one run (metadata, resume files): keep non-empty values
        cur = runs_meta.setdefault(str(m.get("run")), {})
        cur.update({k: v for k, v in m.items() if v not in (None, "", {}, [])})
    parts = []
    if trig:
        if not pk:
            raise ValueError("Trigger table loaded without packet_events.csv. Both are needed to get U and V.")
        T = pd.concat(trig, ignore_index=True)
        dup = T.duplicated([k for k in KEY if k in T]).sum()
        if dup:
            msgs.append(f"{dup} triggers appear in more than one trigger file (same run loaded twice?). "
                        "Duplicates were dropped.")
            T = T.drop_duplicates([k for k in KEY if k in T])
        P = pd.concat(pk, ignore_index=True)
        key = [k for k in KEY if k in T and k in P]
        lib_cols = [c for c in ["lib", "rssi_x100", "snr_x100"] if c in P]
        if lib_cols and P[lib_cols].notna().any().any():
            # every library-mode line is kept for the firmware-conversion check, even when a trigger has several
            lib_lines = P[key + [c for c in ["U", "V", "crc_err"] if c in P] + lib_cols]
            lib_lines = lib_lines[lib_lines[lib_cols].notna().any(axis=1)].copy()
            per_trig = lib_lines.groupby(key).size()
            if (per_trig > 1).any():
                msgs.append(f"{int((per_trig > 1).sum())} triggers have packet lines from several library modes; "
                            "U, V and the fate come from the first line; all lines are kept for the conversion check.")
        else:
            lib_lines = None
        keep = key + [c for c in ["U", "V", "crc_err", "fei", "lna", "event_utc"] + lib_cols if c in P]
        P = P[keep].drop_duplicates(key)
        A = T.merge(P, on=key, how="left")
        n_pk_unmatched = len(P) - A["U"].notna().sum()
        if n_pk_unmatched > 0:
            msgs.append(f"{n_pk_unmatched} packet rows matched no trigger and were left out.")
        A["D"] = _fate(A)
        if lib_lines is not None:                       # label the library lines with the run, as the attempts
            lib_lines = lib_lines.merge(A[key + ["trigger_utc"] if "trigger_utc" not in key else key].drop_duplicates(),
                                        on=key, how="inner")
        # run label: each trigger belongs to the latest run whose metadata start time precedes it.
        # Without usable start times, fall back to the trigger file, numbered when names repeat.
        starts = []
        for r, m in runs_meta.items():
            try:
                st_ = pd.Timestamp(m.get("started_utc"))
                starts.append((st_.tz_localize("UTC") if st_.tzinfo is None else st_, r))
            except (TypeError, ValueError):
                pass
        starts.sort()
        lab = _assign_run(A["trigger_utc"], starts)
        if lab is not None:
            A["run"] = lab
        else:
            if starts:
                msgs.append("Some triggers predate every run start in the metadata; runs are labelled by file.")
            A["run"] = A["_file"]
        got = A.groupby("run")["U"].apply(lambda u: u.notna().sum())
        for r in got[got == 0].index:
            msgs.append(f"Run {r}: trigger table found but no packet in packet_events.csv matches it. "
                        "Run left out; check that its packet_events.csv is in the folder.")
        A = A[~A["run"].isin(got[got == 0].index)]
        if lib_lines is not None:
            lib_lines = lib_lines.merge(A[key + ["run"]].drop_duplicates(key), on=key, how="inner")
        parts.append(A.drop(columns="_file"))
    elif pk:
        raise ValueError("packet_events.csv loaded without its trigger table. Lost packets (D=0) "
                         "are only known from the trigger table.")
    parts += att_ready
    if not parts:
        seen = "; ".join(f"{n} [{k}]" for n, k in inventory[:40]) or "no files at all"
        raise ValueError("No usable file. Needed: a trigger table (columns trigger_utc, verdict) with "
                         "packet_events.csv (trigger_utc, U, V, crc_err), or a per-attempt CSV with input power, "
                         f"U and D. Files seen: {seen}")
    att = pd.concat(parts, ignore_index=True)
    for c in POWER_NAMES:
        if c in att and "P_in" not in att:
            att = att.rename(columns={c: "P_in"})

    # added noise in the receiver channel (see module docstring for the order of preference)
    if "N_ext" in att:
        att["N_ext_source"] = np.where(pd.to_numeric(att["N_ext"], errors="coerce").notna(), "N_ext column", "none")
    elif "P_in" in att:
        att["N_ext"] = np.nan
        att["N_ext_source"] = "none"
        pin = pd.to_numeric(att["P_in"], errors="coerce")
        if awgn and {"block", "cell"} <= set(att.columns):
            W = pd.concat(awgn, ignore_index=True)
            W["cn_inchannel_db"] = pd.to_numeric(W["cn_inchannel_db"], errors="coerce")
            W = W[W["cn_inchannel_db"].notna()]
            starts = []
            for r, m in runs_meta.items():
                try:
                    st_ = pd.Timestamp(m.get("started_utc"))
                    starts.append((st_.tz_localize("UTC") if st_.tzinfo is None else st_, r))
                except (TypeError, ValueError):
                    pass
            starts.sort()
            key = ["block", "cell"]
            if "utc" in W and "run" in att:
                lab = _assign_run(W["utc"], starts)
                if lab is not None:
                    W["run"] = lab
                    key = ["run", "block", "cell"]
                elif att["run"].nunique() > 1:
                    msgs.append("AWGN readback could not be assigned to runs by time; it is joined on block and "
                                "cell only, which is ambiguous when several runs are loaded.")
            cnm = W.groupby(key)["cn_inchannel_db"].median().rename("_cn_in").reset_index()
            att = att.merge(cnm, on=key, how="left")
            hit = att["_cn_in"].notna()
            att.loc[hit, "N_ext"] = pin[hit.to_numpy()].to_numpy() - att.loc[hit, "_cn_in"].to_numpy()
            att.loc[hit, "N_ext_source"] = "AWGN readback (in-channel C/N)"
            att = att.drop(columns="_cn_in")
            pin = pd.to_numeric(att["P_in"], errors="coerce")
            if hit.any():
                msgs.append(f"{int(hit.sum())} attempts: added noise from the AWGN readback (in-channel C/N).")
        if "cn_db" in att:
            cn = pd.to_numeric(att["cn_db"], errors="coerce")
            need = cn.notna() & att["N_ext"].isna()
            if need.any():
                bw = pd.to_numeric(att["bw_hz"], errors="coerce") if "bw_hz" in att else 125e3
                corr = 0.0 if not noise_bw_hz else 10 * np.log10(float(noise_bw_hz) / bw)
                att.loc[need, "N_ext"] = (pin - cn - corr)[need]
                att.loc[need, "N_ext_source"] = ("cn_db, noise bandwidth " + f"{noise_bw_hz:g} Hz") if noise_bw_hz \
                    else "cn_db, noise bandwidth assumed = channel"
                msgs.append(f"{int(need.sum())} attempts: added noise inferred from the C/N setting (cn_db)"
                            + (f" with generator noise bandwidth {noise_bw_hz:g} Hz." if noise_bw_hz else
                               "; this assumes the generator's noise bandwidth equals the channel bandwidth. "
                               "Give the noise bandwidth, or log the AWGN readback, to remove the assumption."))

    # idle-channel noise samples (RegRssiValue between packets): join each cell's added noise and radio settings
    idle_tab = None
    if idle and {"block", "cell"} <= set(att.columns):
        I = pd.concat(idle, ignore_index=True)
        I["noise_mean_code"] = pd.to_numeric(I["noise_mean_code"], errors="coerce")
        I = I[I["noise_mean_code"].notna()].copy()
        key = ["block", "cell"]
        if "utc" in I and "run" in att:
            st2 = []
            for r, m in runs_meta.items():
                try:
                    st_ = pd.Timestamp(m.get("started_utc"))
                    st2.append((st_.tz_localize("UTC") if st_.tzinfo is None else st_, r))
                except (TypeError, ValueError):
                    pass
            lab = _assign_run(I["utc"], sorted(st2))
            if lab is not None:
                I["run"] = lab
                key = ["run", "block", "cell"]
        cols_ = [c for c in ["N_ext", "sf", "bw_hz"] if c in att and (c == "N_ext" or c not in I)]
        I = I.drop(columns=[c for c in ["N_ext"] if c in I])
        per = att[att["cell"].astype(str) != "-1"].groupby(key)[cols_].agg(
            lambda s: pd.to_numeric(s, errors="coerce").median()).reset_index()
        I = I.merge(per, on=key, how="left")
        off = I["kind"].astype(str).str.upper().str.contains("OFF")
        I["N_ext"] = np.where(off, -np.inf, I["N_ext"])          # generator output off: no added noise
        I["reading_dbm"] = I["noise_mean_code"] - 157.0          # HF port; the mean of the samples, not the median
        idle_tab = I
        msgs.append(f"{len(I)} idle-noise records read ({int(off.sum())} with RF off).")

    # declared thresholds and path loss from metadata; flag disagreement between runs
    thr, pl = {}, {}
    for r, m in runs_meta.items():
        th = m.get("thresholds") or {}
        if not isinstance(th, dict):
            continue
        for sf, v in th.items():
            try:
                sf, v = int(sf), float(v)
            except (TypeError, ValueError):
                continue
            if sf in thr and abs(thr[sf] - float(v)) > 0.05:
                msgs.append(f"Runs disagree on the SF{sf} threshold ({thr[sf]} vs {v}); the first is used.")
            thr.setdefault(sf, v)
        try:
            pl[r] = float(m["path_loss_db"])
        except (KeyError, TypeError, ValueError):
            pass
    units = sorted({m.get("unit") for m in runs_meta.values() if m.get("unit")})
    libs = sorted({m.get("lib") for m in runs_meta.values() if m.get("lib")})
    if len(units) > 1:
        msgs.append(f"Runs come from different units {units}. A calibration describes one receiver; "
                    "load one unit at a time.")
    if libs and libs != ["RAW"]:
        msgs.append(f"Run metadata reports lib {libs}, not RAW. The registers may not be raw.")
    info = {"runs": sorted(att["run"].astype(str).unique()) if "run" in att else [],
            "n_attempts": int(len(att)),
            "fates": att["D"].value_counts().sort_index().to_dict() if "D" in att else {},
            "thresholds": thr, "path_loss_db": pl, "units": units, "libs": libs,
            "metadata": runs_meta, "skipped": skipped, "messages": msgs, "inventory": inventory,
            "library_lines": lib_lines, "idle_noise": idle_tab}
    return att, info


READ_EXT = (".csv", ".txt", ".tsv", ".json")
MAX_BYTES = 300 * 1024 * 1024


def folder_files(path):
    """All candidate files in a folder and its subfolders, as (relative name, bytes)."""
    p = Path(str(path).strip().strip('"'))
    if not p.exists():
        raise ValueError(f"Folder not found: {p}")
    items = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())
    out = []
    for q in items:
        if q.suffix.lower() in READ_EXT and q.stat().st_size <= MAX_BYTES:
            name = q.name if q == p else str(q.relative_to(p)).replace("\\", "/")
            out.append((f"{p.name}/{name}", q.read_bytes()))
    return out


def load_run_paths(paths, noise_bw_hz=None):
    """Same as load_run_files, from folders (searched with subfolders) or single files on disk."""
    files = []
    for p in paths:
        files += folder_files(p)
    return load_run_files(files, noise_bw_hz=noise_bw_hz)
