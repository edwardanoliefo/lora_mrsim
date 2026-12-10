# lora_mrsim — mechanism-resolved LoRa receiver simulator (SX1276, SX1301, SX1302)

**Version 1.3.0rc1 — experimental preview.** The default receiver is unchanged. The new characterized RFM95 model is opt-in. A version-specific DOI will be assigned upon deposit.

See [EXPERIMENTAL.md](EXPERIMENTAL.md) for usage and limitations.

Predicts what a LoRa receiver **reports** (RSSI, SNR, packet fate), not only the power at its antenna.
SX1276 end-device chains since 1.0.0; SX1301 and SX1302 gateway concentrator laws since 1.2.0.
Any propagation model feeds it. Every receiver parameter carries a provenance tag.

**Install:** Python 3.10 or later, then `pip install -r requirements.txt`. **Tests:** `python -m pytest tests`.
**Licence:** MIT (see `LICENSE`). **Cite:** see `CITATION.cff`; each release has a Zenodo DOI.

This software-only distribution contains fitted profiles and simulated examples, not raw bench records.

## Run

**Graphical interface:** open `run_gui.py` in VS Code and press Run. Your browser opens at http://localhost:8501. Stop it with VS Code's stop button. Tabs:

* **Link explorer** — time on air, 50 % threshold, maximum path loss, RSSI-blind band, range; delivery and reported RSSI against input power and against distance, with the conventional-simulator curves in orange. CSV downloads.
* **What-if** — compare the sidebar scenario with up to three variants (any setting: driver, noise, SF, exponent, temperature, ...), or sweep one setting over a list of values. Table of changes and overlaid curves.
* **Train with real data** — training is refused until the reporting chain of the RSSI is established (see below). (A) calibrate the receiver from a bench sweep CSV: fits c, k, threshold, width and the SNR map per SF/BW, and saves a profile you can select in the sidebar; (B) fit propagation from a field CSV through the receiver and score it against a conventionally calibrated simulator on held-out far locations.
* **Parameters** — every parameter with its provenance tag, including any loaded profile.
* **Theory** — key equations.

**Batch runs:** open `run_simulation.py`, edit the `SETTINGS` block, press Run.

**Bench calibration from run folders:** in the Train tab, select the run folder files together (trigger table,
`packet_events.csv`, `run_metadata.json`; other files are skipped). Several runs of one unit can be loaded at once.
Or open `run_calibration.py`, list the folders in `RUN_FOLDERS`, press Run.
Missing packages (numpy, scipy, pandas, matplotlib) install themselves on first run.
Results go to `outputs/` next to the script. A full default run takes about 30 s.

## Structure

| File | Role |
|---|---|
| `lora_mrsim/params.py` | Every parameter with value, unit, tag (DOC/MEAS/FIT_cond/INTERP/ASSUMED) and source |
| `lora_mrsim/propagation.py` | Path loss (log-distance, Okumura-Hata, free space, or your callable), correlated shadowing, Rayleigh/Nakagami/Rician fading, link budget, external noise |
| `lora_mrsim/receiver.py` | SX1276 chain M_RX: effective noise, LNA state, joint residuals, nested reception D ∈ {0,1,2,3}, RSSI estimator (signal-plus-noise law, k = 1.954), SNR compression and saturation, CFO effects, quantization, AGC state. SX1262 profile from the offsets of the companion model paper |
| `lora_mrsim/drivers.py` | Reporting laws: RAW, DATASHEET, ARDUINO_LORA, RADIOLIB, RADIOHEAD, plus SX1262 RadioLib |
| `lora_mrsim/baseline.py` | Conventional simulator convention (RSSI = P_in, hard sensitivity threshold; ns-3 and datasheet tables) |
| `lora_mrsim/scenarios.py` | level_sweep, noise_sweep, distance_walk, receiver_comparison, network |
| `lora_mrsim/inference.py` | Receiver-aware maximum-likelihood fit of P0, n, σu, fading (Gaussian σz or Nakagami m); naive OLS baseline; cluster bootstrap |
| `lora_mrsim/scoring.py` | Train/test validation of both pipelines: Brier, delivery log-score, RSSI CRPS, bias, 90 % interval coverage |
| `lora_mrsim/checks.py` | Reproduces the anchor values of the companion papers |
| `lora_mrsim/plotting.py` | Figures |
| `lora_mrsim/theory.py` | Closed forms: time on air, threshold, blind band, delivery, survivor RSSI |
| `lora_mrsim/whatif.py` | Scenario evaluation, comparison and sweeps |
| `lora_mrsim/calibrate.py` | Bench calibration from real data (per SF/BW profile) |
| `lora_mrsim/profiles.py` | Load/save parameter profiles (JSON) |
| `app_gui.py`, `run_gui.py` | Graphical interface and its launcher |

## Outputs

* `parameters_provenance.csv` — the parameter table for the paper's appendix.
* `self_check.csv` — 8 anchors (SF7/SF12 thresholds, compression slope, noise-sweep rise, SNR plateau, RadioHead LNA shift, Arduino-LoRa SF11 loss, strong-signal slope). These are consistency checks: the code reproduces the data its parameters came from.
* `scenario_*.csv` — one row per attempt; model columns and `base_*` conventional columns side by side.
* `inference_demo_*` — known-truth recovery. Data come from this simulator, so this shows identifiability, not real-world accuracy.
* `measured_validation_*` — the real test, on your own archive (set `RUN_MEASURED_VALIDATION = True`).

## Measured validation (Funchal)

CSV, one row per attempt, with `location_id`, `distance_m`, `decoded`, `U` (raw packet-RSSI register recovered by the provenance gate) and `rssi` (as archived). Map column names in `SETTINGS["MEASURED"]["COLUMNS"]`. Use `FILTER` to select one gateway and direction. Default split trains on the nearest half of locations and predicts the far half.

Design choice to state in the paper: the conventional pipeline is calibrated on reported RSSI and then applies the datasheet sensitivity threshold. That is how simulators are parameterised from field data. It mixes the reported-RSSI scale with a true-power threshold, which is part of what the comparison exposes.

## Known limitations

1. **Driver laws.** Each law in `drivers.py` is written from the library source as read. RadioHead integer SNR division in particular should be checked against a bit-exact replay on hardware.
2. **RadioLib port offset.** RadioLib's SX1278/SX1276 class uses −157 only for f ≥ 868 MHz and −164 below. At 867.1–867.9 MHz this lowers reported RSSI by 7 dB. Not yet confirmed on hardware.
3. **ASSUMED parameters.** Stage offsets, selection correlation ρ, unit spread, crystal spread, AGC thresholds, CFO scaling below SF12, SX1262 thresholds. Each is listed in `parameters_provenance.csv`. Replace them with measurements where available.
4. **SF8–SF11.** Thresholds and widths are interpolated between SF7 and SF12 anchors (INTERP).
5. **Temperature.** Hooks exist (`NF_TEMP_COEF`, `XTAL_TEMP_COEF`) and are off. They should not be enabled without data.

## Training notes

* A level sweep alone identifies c and the product k·N, not k and N separately. N stays at the profile value unless the CSV includes a noise sweep (`N_ext` column with several levels).
* For a good threshold width, step finely (0.25–0.5 dB) across the last 4 dB before sensitivity, with 30 or more attempts per step.
* Profiles are per SF/BW. A configuration without a calibration falls back to the default model.

## Reporting-chain gate (no training without it)

Archived RSSI is a driver output, sometimes recalibrated downstream. The simulator will not learn from it until
`lora_mrsim/provenance.py` has established what the numbers are. Every training path calls `provenance.require()`
and raises `ProvenanceError` otherwise.

1. **Form of the chain.** Each candidate law (raw/Arduino-LoRa, datasheet, RadioLib at -157 or -164, RadioHead),
   with an optional downstream affine stage, is tested: can it produce every archived (RSSI, SNR) pair from valid
   registers? Chains that pass are ranked by how tightly their value grid fits (log-likelihood). Where grids tie,
   the SNR anchor decides: under the right chain the anchor residual does not trend with SNR.
2. **Offset.** The value grid cannot see whole-dB offsets (a calibration constant, a port offset). The SNR register
   is offset-free, so it anchors absolute input power. A whole-dB offset found this way must be acknowledged, or
   replaced by a documented value (declare).
3. **Breaks.** Offsets that change during a campaign are located along the record order, per group (e.g. gateway):
   fractional steps from the value grid, whole-dB steps from the SNR anchor. The per-segment correction must be
   acknowledged.
4. **Inversion.** Each record gets the set of raw registers it can have come from (`U_lo..U_hi`). The likelihood
   uses that interval, so set-valued inversions are handled exactly.
5. **Certificate.** Status, chain, offsets, segments, evidence and acknowledgements are written to
   `chain_certificate.json` and carried into every fitted result.

Statuses: IDENTIFIED, DECLARED, RAW_REGISTERS_VERIFIED (own firmware) are trainable; AMBIGUOUS,
INSUFFICIENT_RESOLUTION, UNIDENTIFIED are refused. Without an SNR column the chain cannot be confirmed and the
offset cannot be anchored: declare the chain with evidence.

Known limits: an archive rounded to whole dB in both RSSI and SNR can make RadioLib or datasheet chains mimic
RadioHead; supply the carrier frequency so RadioLib's port offset is fixed; whole-dB breaks are located to within
about 1 % of records. Method: the companion archive-provenance paper.

## Libraries

Built in: RAW, DATASHEET, ARDUINO_LORA, RADIOLIB, RADIOHEAD.

- **Compare libraries** (What-if tab, third mode): the same input levels pass through the same receiver for every
  library you tick. It shows reported RSSI against input power, the difference from RAW, and delivery.
- **Add a library** (same tab, "Add or remove a library"): write its reporting law in the raw registers
  (U, V, SNR = V/4, f, PORT; functions trunc, floor, ceil, round, where, minimum, maximum, abs, idiv, shr).
  A saved library goes to `libraries/custom_libraries.json` and appears in the sidebar, the library comparison,
  the reporting-chain check (so archives written by it can be identified) and the batch script.
  A LoRaMac-node template is provided; check every law against a raw-register replay of the library version you used.

## Temperature (what-if)

Sidebar, Environment, "Temperature effect". The link coefficient comes from
Boano, Cattani and Roemer, "Impact of Temperature Variations on the Reliability
of LoRa", SENSORNETS 2018 (doi:10.5220/0006605600390050): reported RSSI against
board temperature, 0-50 degC, SF7, 125 kHz, transmitter and receiver heated
together.

| Preset | Slope (dB/degC) |
|---|---|
| RFM95 (SX1276), link near -60 dBm | -0.073 |
| RFM95 (SX1276), link near -80 dBm | -0.090 |
| SX1272 (Nucleo L073RZ) | -0.111 |

The slope is applied as extra link loss, -slope x (T - 25 degC), in the distance
view and in the link budget. It is not applied to the conducted (input-power)
view, because the paper measured whole links and did not split the effect
between transmitter and receiver. The noise floor was not measured; the separate
noise-figure coefficient stays at 0 unless you enter one. Sweep "temp_c" in the
What-if tab to see range against temperature.

## Coding rate, payload and energy

Always on in the Link explorer and What-if tabs.

**Coding rate.** CR enters twice: time on air (payload symbols scale with 4+CR)
and the payload decode threshold. CR 4/5 and 4/6 only detect errors; 4/7 and
4/8 correct one bit per codeword, and the diagonal interleaver makes one wrong
symbol per block recoverable. The payload-stage threshold is lowered by
`CR_GAIN_DB` (default from the imec/IDLab ns-3 BER fits: 1.24 dB at SF7 to
1.07 dB at SF11 for 4/7; 4/8 set equal; 4/5 and 4/6 zero). The header stage is
unchanged (explicit header is always 4/8). Tag LIT: calibrate with a CR 4/5
against 4/8 threshold sweep and put the result in a profile override.

**Payload RSSI offset.** `PAYLOAD_RSSI_OFFSET_DB` adds the measured short-packet
offset of packet RSSI, relative to the 48/64-byte plateau, from Bucharest run E1
(RFM95_A, 125 kHz): for example 10 bytes reads -1.3 dB (SF7), -3.4 dB (SF9),
-4.6 dB (SF12). Interpolated in log(payload) and SF; held at the end values
outside 10-255 bytes; applied at all bandwidths (only 125 kHz was measured).

**Energy.** TX energy per packet = I_tx(P_tx) x V x time on air, with
`TX_CURRENT_MA` (SX1276 data sheet; -4 dBm point from Cattani et al. 2017) and
`SUPPLY_V`. Energy per delivered packet = TX energy / delivery (retransmit until
delivered). Shown as metrics, in the comparison and sweep tables, and as a plot
against distance. The current at intermediate powers is interpolated and depends
on whether the board uses RFO or PA_BOOST; edit the table for your board.

Calls without `cr` and `payload_bytes` (bench scoring, benchmark scripts) behave
as before: CR 4/5 and no payload offset.

## Conformance with theory

Before any training, `lora_mrsim/conformance.py` compares the dataset with
theoretical calculation, layer by layer, after the reporting chain is established:

| Layer | Theory | Metrics |
|---|---|---|
| Instrument | data-sheet register laws (RSSI = -157 + U, SNR = V/4) | chain established; records reproduced by the chain; missing indicators; strong-signal offset (bench) |
| Near sensitivity | N = -174 + 10log10(BW) + 6 dB; R = 10log10(S + N); data-sheet SNR limits | noise-floor excess; departure from the compression law; decodes below the limit; non-propagation loss |
| Propagation | free space, two-ray or log-distance (field); unit slope against known power (bench, fixed path) | slope or exponent minus theory; residual spread; drift between time blocks |

Each metric is PASS (within the inner tolerance), LEARN (within the outer; the model
learns it as a calibrated term) or OUT. Verdicts: TRAIN, TRAIN_LEARN, ABOVE_FLOOR
(train on groups with median reported SNR above 0 dB), SPLIT (drift; train per block),
REFUSE. Training is refused on SPLIT and REFUSE.

Where it runs:
- **Check a dataset** tab (version 1.2.0): a separate section with its own button. Load a CSV
  (field, fixed path or bench) or bench run files/folders, map the columns, state how the
  reporting chain is known (own raw registers, identify from the data, declared with evidence,
  not established) and the propagation theory, then press "Check dataset". Nothing is trained.
  The tolerances are edited here and apply everywhere.
- Train tab: the same check runs automatically before bench calibration (step A) and field
  training (step 1b); training is blocked on REFUSE and SPLIT.
- `run_calibration.py` and `run_benchmark.py` (`CONFORMANCE_LIMITS`, `REFUSE_NONCONFORMING`).

**Reports** tab (version 1.2.0): every dataset check, bench calibration, field validation,
what-if comparison, sweep and library comparison of the session is collected here. Each can be
downloaded (HTML, JSON, CSV) or removed; "Download combined report" gives one HTML file with a
contents list; "Save all reports" writes every file plus `session_report.html` to a folder.

Default tolerances and the three reference datasets:

| Dataset | Verdict | Main finding |
|---|---|---|
| Bucharest E1 (conducted) | TRAIN_LEARN | reported RSSI 7.7 dB below input at strong signal (calibrated constant); noise floor within 0.8 dB of thermal theory |
| Nsukka wall (fixed path) | TRAIN_LEARN | 9 % losses unexplained by SNR; signal slope 0.56 against transmit power |
| KU Leuven seaside (field) | REFUSE | SF12 exponent 1.06 against two-ray 4 beyond 26 m; SF9 near-range RSSI and noise floor inconsistent |

The seaside data were not used to widen tolerances: their propagation departs from
two-ray theory by more than any mechanism in the model explains.

## Development history

See [CHANGELOG_v130.md](CHANGELOG_v130.md).

## Receiver-specific experimental provenance

- **SX1276/RFM95:** controlled Bucharest measurements by Dragoș Sucitu inform the receiver profiles and the opt-in v1.3 experimental model. The latter characterizes one receiver, not an entire chipset family.
- **SX1301:** the Bonn gateway profile (`profiles/BONN_SX1301_relative_2021.json`) uses the H-BRS `rpp-gateway-verification` dataset (16 March 2021), attributed to Michael Rademacher and colleagues. It is a relative-scale fit at SF7, 125 kHz, using nominal attenuation of 5–55 dB. Absolute input-power calibration and reception thresholds are not established by this profile.
- **SX1302:** the Dragino DLOS8N profiles use Dragoș Sucitu's Bucharest measurements of 20 November 2026 (SF12, 125 kHz). The reference-plane profile uses 20.57 dB measured path loss plus a 0.50 dB estimated pigtail loss; the earlier profile assumes 20.3 dB. These are gateway-specific fits, not universal calibrations.

The Bonn dataset is acknowledged separately from the Bucharest measurements. Fitted profiles are not independent validation of the data used to estimate them. The original Bonn dataset citation and persistent identifier should be confirmed against its source record.

## Acknowledgements

Bench measurements by Dragoș Sucitu (National University of Science and Technology Politehnica Bucharest) informed the
SX1276/RFM95 and SX1302 receiver models. Ana-Maria Drăgulinescu facilitated access to the laboratory. Nikola Jovalekić shared the conducted
bench records of the study by Jovalekić, Drndarević, Pietrosemoli, Darby and Zennaro (Sensors 18(9):2853, 2018,
doi:10.3390/s18092853) and of his doctoral thesis; the `DATASHEET_164` and `LIBELIUM_SX1272` chains were identified
from those records. Those records are not distributed with this package.
## Contact

Questions and bug reports: open an issue at https://github.com/edwardanoliefo/lora_mrsim/issues
or write to Edward C. Anoliefo, edward.anoliefo@unn.edu.ng. or edward.anoliefo@gmail.com
