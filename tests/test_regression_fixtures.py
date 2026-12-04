"""
Regression fixtures for the importer: counts, outcome labels and permitted analyses, not only loading.

    request_reply_wide.csv              Funchal layout: 12 locations x 8 request-reply slots, 2 with no reply
    received_only_portland_layout.csv   Portland layout: gateway row, coordinate strings, received packets only
    mismatched_numbered_columns.csv     SNR2 without RSSI2, and one row of slot 3 with RSSI but no SNR

The real archives can be checked too: set MRSIM_FUNCHAL_GA_DOWNLINK and MRSIM_PORTLAND to the files' paths.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lora_mrsim import ingest, provenance as pv  # noqa: E402
from lora_mrsim.scoring import split_locations, validate_completion, validate_reported_values  # noqa: E402

FX = ROOT / "tests" / "fixtures"
RADIO = {"sf": 12, "bw_hz": 125e3, "freq_hz": 868.1e6}


def test_request_reply_requires_the_meaning_of_a_blank():
    raw = pd.read_csv(FX / "request_reply_wide.csv", dtype={"ID": str})
    res = ingest.detect(raw, mode="field", supplied=RADIO)
    assert not res.ok and any(i.key == "decoded" for i in res.blocking)        # no default is assumed


def test_request_reply_counts_labels_and_permitted_analyses():
    raw = pd.read_csv(FX / "request_reply_wide.csv", dtype={"ID": str})
    res = ingest.detect(raw, mode="field", supplied={**RADIO, "scope": "exchange"})
    assert res.ok and res.outcome == "exchange"
    c = res.counts
    assert c["source rows"] == 12 and c["scheduled slots"] == 96 and c["exchanges imported"] == 96
    n_done = int(raw[[f"RSSI{k}" for k in range(1, 9)]].notna().sum().sum())
    assert c["completed exchanges"] == n_done and c["incomplete exchanges"] == 96 - n_done
    assert c["locations with no completed exchange"] == 2
    pa = ingest.permitted_analyses(res)
    assert pa["exchange-completion prediction"][0] and not pa["one-way loss rate and loss tests"][0]
    assert "request-reply" in res.provenance()["outcome"]["note"]
    # completion is scored on every slot, zero-reply locations included; values on completed slots only
    tl = split_locations(res.frame, train_fraction=0.5)
    summ, per = validate_completion(res.frame, train_locations=tl)
    assert summ["test_locations_with_no_completion"].iloc[0] == 2 and summ["test_slots"].iloc[0] == 48
    vals, _ = validate_reported_values(res.frame[res.frame["decoded"]], train_locations=tl)
    assert vals["test_rows"].max() < summ["test_slots"].iloc[0]


def test_received_only_layout_with_uncertain_chain():
    raw = pd.read_csv(FX / "received_only_portland_layout.csv")
    res = ingest.detect(raw, mode="field")
    assert res.ok and res.outcome == "received"
    assert res.counts["records imported"] == 90 and res.counts["set aside: gateway rows"] == 1
    pa = ingest.permitted_analyses(res)
    assert pa["recorded RSSI/SNR prediction"][0] and not pa["one-way loss rate and loss tests"][0]
    assert not pa["exchange-completion prediction"][0]
    cert, _ = pv.identify(res.frame, "rssi", "snr", sf=10, freq_hz=913.7e6)
    assert ingest.permitted_analyses(res, cert.status)["receiver-aware fit"][0] == (
        cert.status in ("IDENTIFIED", "DECLARED"))


def test_mismatched_numbered_columns_are_flagged_by_slot():
    raw = pd.read_csv(FX / "mismatched_numbered_columns.csv", dtype={"ID": str})
    res = ingest.detect(raw, mode="field", supplied={**RADIO, "scope": "exchange"})
    blk = {i.key: i.note for i in res.blocking}
    assert "slot_alignment" in blk and "slot 2" in blk["slot_alignment"] and "slot 3" in blk["slot_alignment"]
    res = ingest.detect(raw, mode="field", supplied={**RADIO, "scope": "exchange", "exclude_slots": [2],
                                                      "slots_resolved": True})
    assert res.ok and res.counts["excluded slots (user)"] == 12 and res.counts["exchanges imported"] == 84


@pytest.mark.skipif(not os.environ.get("MRSIM_FUNCHAL_GA_DOWNLINK"), reason="real Funchal file not given")
def test_real_funchal_ga_downlink_counts():
    raw = pd.read_csv(os.environ["MRSIM_FUNCHAL_GA_DOWNLINK"], dtype={"ID": str})
    res = ingest.detect(raw, mode="field", supplied={**RADIO, "scope": "exchange"})
    c = res.counts
    assert (c["scheduled slots"], c["completed exchanges"], c["incomplete exchanges"]) == (9624, 4174, 5450)
    assert c["locations with no completed exchange"] == 457
    assert not ingest.permitted_analyses(res)["one-way loss rate and loss tests"][0]


@pytest.mark.skipif(not os.environ.get("MRSIM_PORTLAND"), reason="real Portland file not given")
def test_real_portland_received_only():
    res = ingest.detect(pd.read_csv(os.environ["MRSIM_PORTLAND"]), mode="field")
    assert res.ok and res.outcome == "received" and res.counts["records imported"] == 3252
    cert, _ = pv.identify(res.frame, "rssi", "snr", sf=10, freq_hz=913.7e6)
    assert cert.status not in ("IDENTIFIED", "DECLARED")
