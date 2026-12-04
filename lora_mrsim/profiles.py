"""
Parameter profiles: a JSON file of overrides applied on top of the default
parameter registry. Profiles let one simulator carry several receivers or
several calibrations (bench unit A, unit B, a field-trained receiver).

Format:
{
  "name": "LILYGO_1 bench Dec 2026",
  "source": "bench_sweep_lilygo1.csv",
  "overrides": {"RSSI_C": -8.2, ...},              # any registry key
  "cal_points": {"SF7_BW125000": {"c": -8.3, "k": 1.9, "gamma_th": -8.0, "w": 0.7, ...}}
}
"""

import json
from dataclasses import replace
from pathlib import Path

from . import params as prm


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def build_table(profile=None, base=prm.SX1276):
    """Registry with a profile applied. Overridden values get tag FIT_user (or USER)."""
    t = dict(base)
    if not profile:
        return t
    src = profile.get("source", "profile")
    for k, v in (profile.get("overrides") or {}).items():
        if k not in t:
            raise KeyError(f"profile overrides unknown parameter {k}")
        if isinstance(t[k].value, tuple) and isinstance(v, list):
            v = tuple(v)
        t[k] = replace(t[k], value=v, tag=profile.get("tag", "USER"), source=src,
                       note=f"profile '{profile.get('name', '')}' (default was {t[k].value})")
    if profile.get("cal_points"):
        merged = dict(t["CAL_POINTS"].value)
        merged.update(profile["cal_points"])
        t["CAL_POINTS"] = replace(t["CAL_POINTS"], value=merged, tag="FIT_user", source=src,
                                  note=f"profile '{profile.get('name', '')}'")
    return t


def save(profile, path):
    Path(path).write_text(json.dumps(to_jsonable(profile), indent=2), encoding="utf-8")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
