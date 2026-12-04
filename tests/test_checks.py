"""Run with: python -m pytest tests"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lora_mrsim import checks, conformance as cfm, ingest  # noqa: E402
from lora_mrsim.scoring import validate_reported_values  # noqa: E402


def test_reference_checks_pass():
    r = checks.run_checks()
    assert bool(r["pass"].all()), r[~r["pass"]]


def test_intake_finds_template_columns_and_asks_for_radio_settings():
    raw = pd.read_csv(ROOT / "examples" / "SIMULATED_field_walk_template.csv")
    res = ingest.detect(raw, mode="field")
    assert res.items["rssi"].column == "rssi"
    assert res.items["distance_m"].column == "distance_m"
    assert {i.key for i in res.blocking} == {"sf", "bw_hz", "freq_hz"}
    res = ingest.detect(raw, mode="field", supplied={"sf": 7, "bw_hz": 125e3, "freq_hz": 868.1e6})
    assert res.ok and res.items["sf"].source == "user-supplied"


def test_intake_rejects_implausible_rssi_column():
    raw = pd.DataFrame({"Node ID": range(100, 160), "RSSI (dBm)": [-90.0] * 60, "distance_m": range(10, 70)})
    res = ingest.detect(raw, mode="field", overrides={"rssi": "Node ID"},
                        supplied={"sf": 7, "bw_hz": 125e3, "freq_hz": 868.1e6})
    assert res.items["rssi"].status == "implausible" and not res.ok


def test_intake_distance_from_coordinates_and_gateway_row():
    raw = pd.DataFrame({"Node": ["Gateway", "1", "1", "2"],
                        "Coordinates": ["43.0,-70.0,20", "43.001,-70.0,10", "43.001,-70.0,10", "43.01,-70.0,10"],
                        "RSSI (dBm)": [None, -90, -91, -110], "SNR": [None, 8, 7.5, -5],
                        "Spreading Factor": [None, 10, 10, 10], "Bandwidth (Hz)": [None, 125, 125, 125],
                        "Frequency (Hz)": [None, 868.1e6, 868.1e6, 868.1e6]})
    res = ingest.detect(raw, mode="field")
    assert res.ok and res.received_only
    assert abs(res.frame["distance_m"].iloc[0] - 111.6) < 2


def test_conformance_runs_on_template():
    d = pd.read_csv(ROOT / "examples" / "SIMULATED_field_walk_template.csv")
    rep = cfm.assess(d, mode="field", sf=7, bw_hz=125e3, freq_hz=868e6, chain_status="RAW_REGISTERS_VERIFIED",
                     chain_consistency=1.0, x_col="distance_m", group_col="location_id")
    assert rep.verdict in cfm.VERDICT_TEXT


def test_describe_archived_values_small_dataset():
    d = pd.DataFrame({"location_id": [1, 1, 2, 2, 3, 3], "distance_m": [100, 100, 200, 200, 400, 400],
                      "rssi": [-80, -81, -90, -91, -99, -98]})
    summary, _ = validate_reported_values(d)
    assert {"mean", "distance"} <= set(summary["model"])


def test_descriptor_reader_and_conflict():
    from lora_mrsim import descriptor as dsc
    txt = ("All end devices transmitted with spreading factor 12 at 125 kHz bandwidth on 915.0 MHz. "
           "The transmit power was 14 dBm. The gateway is a Kerlink Wirnet with an SX1301 concentrator running the "
           "UDP packet forwarder. The receiver sensitivity is -137 dBm at SF12 and -123 dBm at SF7.")
    doc = dsc.read_document("d.txt", txt.encode())
    p = dsc.extract(doc)
    assert p["sf"].values == [12] and p["bw_hz"].values == [125e3] and p["freq_hz"].values == [915e6]
    assert "SX1301" in p["receiver_hardware"].values
    raw = pd.DataFrame({"distance_m": [100, 200, 400, 800] * 10, "rssi": [-80, -90, -100, -110] * 10,
                        "SF": 10, "bw": 125, "freq": 915.0})
    res = ingest.detect(raw, mode="field", from_document={"sf": {"value": 12, "page": 1, "quote": "x"}})
    assert res.ok and any("SF12" in c for c in res.conflicts)


def test_calibrated_esp_declaration_round_trip():
    import numpy as np
    from lora_mrsim import provenance as pv
    from lora_mrsim.receiver import SX1276Receiver
    rng = np.random.default_rng(3)
    o = SX1276Receiver().process(rng.uniform(-135, -70, 3000), None, sf=9, driver="RADIOHEAD", rng=rng)
    d = o["D"] == 3
    a, b = -1.7, 1.03
    esp = a + b * pv.esp_from(o["rssi"][d], o["snr"][d])
    df = pd.DataFrame({"rssi": np.round(esp, 2), "snr": o["snr"][d]})
    cert, _ = pv.declare(df, "RADIOHEAD_ESP", "authors' processing note naming RadioHead and ESP a, b",
                         "rssi", "snr", a, b, sf=9)
    assert cert.status == "DECLARED" and cert.consistency > 0.99
    wrong, _ = pv.declare(df, "RADIOHEAD", "authors' processing note naming RadioHead and ESP a, b",
                          "rssi", "snr", a, b, sf=9)
    assert wrong.status == "UNIDENTIFIED"
    R = pv.packet_rssi_from_archive(df["rssi"], df["snr"], "RADIOHEAD_ESP", a, b)
    assert np.nanmax(np.abs(R - (-157 + o["U"][d]))) < 1.0


def test_wide_file_with_gateway_and_node_coordinates():
    raw = pd.DataFrame({
        "ID": [1, 2, 3], "Timestamp": ["26/02/2025-09:04:43", "26/02/2025-09:24:32", "26/02/2025-09:37:25"],
        "Latitude_GA": [32.6586745] * 3, "Longitude_GA": [-16.9241067] * 3,
        "Latitude_ED": [32.6588466, 32.6590024, 32.6690301], "Longitude_ED": [-16.9238966, -16.9241132, -16.9239342],
        "RSSI1": [-48, -48, -96], "RSSI2": [-45, None, -99], "SNR1": [9, 9, -3], "SNR2": [10, None, -6]})
    res = ingest.detect(raw, mode="field", supplied={"sf": 12, "bw_hz": 125e3, "freq_hz": 868.1e6})
    assert not res.ok                                            # an empty cell is not interpreted by default
    res = ingest.detect(raw, mode="field", supplied={"sf": 12, "bw_hz": 125e3, "freq_hz": 868.1e6,
                                                      "scope": "attempts"})
    assert res.ok and len(res.frame) == 6 and res.frame["location_id"].nunique() == 3
    assert res.frame["decoded"].sum() == 5                      # the empty RSSI2 cell is a lost packet
    assert abs(res.frame["distance_m"].max() - 1150) < 30
    assert "reshaped" in res.dropped


def test_authors_steps_and_slot_device_mapping():
    import numpy as np
    from lora_mrsim import provenance as pv
    from lora_mrsim.receiver import SX1276Receiver
    steps = pv.parse_steps("esp\nlinear a=-5 b=0.95\nesp_to_rssi\nround q=1")
    name = pv.custom_chain("RADIOHEAD", steps)
    rng = np.random.default_rng(4)
    o = SX1276Receiver().process(rng.uniform(-135, -70, 3000), None, sf=12, driver="RADIOHEAD", rng=rng)
    d = o["D"] == 3
    arch = pv._apply_steps(o["rssi"][d], np.trunc(o["snr"][d]), steps)
    df = pd.DataFrame({"rssi": arch, "snr": o["snr"][d]})
    cert, _ = pv.declare(df, name, "authors' e-mail listing each processing step", "rssi", "snr", sf=12)
    assert cert.status == "DECLARED" and cert.consistency > 0.99
    # a wrong slope breaks the archive's value lattice and is refused
    wrong_b = pv.custom_chain("RADIOHEAD", pv.parse_steps("esp\nlinear a=-5 b=1.2\nesp_to_rssi\nround q=1"))
    assert pv.declare(df, wrong_b, "authors' e-mail listing each processing step", "rssi", "snr", sf=12)[0].status \
        == "UNIDENTIFIED"
    # a wrong additive offset is absorbed by the register value and passes the form check; it moves the
    # recovered packet RSSI, and with it the noise floor, by the offset error (caught by N1, not by I2)
    wrong_a = pv.custom_chain("RADIOHEAD", pv.parse_steps("esp\nlinear a=5 b=0.95\nesp_to_rssi\nround q=1"))
    shift = np.nanmedian(pv.packet_rssi_from_archive(df.rssi, df.snr, wrong_a)
                         - pv.packet_rssi_from_archive(df.rssi, df.snr, name))
    assert shift < -8
    assert ingest.parse_device_map("1-4=frame1; 5-8=frame2")[6] == "frame2"


def test_new_chains_1_4_2():
    import numpy as np
    from lora_mrsim import provenance as pv
    U = np.array([20.0, 40.0, 60.0]); V = np.array([-20.0, 0.0, 40.0])
    r = pv.CHAINS["DATASHEET_164"]["f"](U, V)
    assert np.allclose(r, [-164 + 20 - 5, -164 + 40 * 16 / 15, -164 + 60 * 16 / 15])
    back = pv.packet_rssi_from_archive(r, V / 4.0, "DATASHEET_164")
    assert np.allclose(back, -164 + U)
    lib = pv.CHAINS["LIBELIUM_SX1272"]["f"](U, np.array([-20.0, 8.0, 40.0]))
    assert lib[0] == -122.0 and lib[1] == -139 + 40           # SNR -5: trunc(-174 + 51 + 6 - 5)
    back = pv.packet_rssi_from_archive(lib, np.array([-5.0, 2.0, 10.0]), "LIBELIUM_SX1272")
    assert np.isnan(back[0]) and back[1] == lib[1]
