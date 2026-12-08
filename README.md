# lora_mrsim — mechanism-resolved SX1276 LoRa simulator

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24829685.svg)](https://doi.org/10.5281/zenodo.24829685)

**Release 1.1.0** (7 December 2026). First public release 1.0.0, 4 December 2026. Changes in 1.1.0: see Development history.

**Cite as:** E. C. Anoliefo, *lora_mrsim, a metrology-aware SX1276 LoRa receiver simulator*, version 1.1.0, Zenodo, 2026. doi:10.5281/zenodo.24829685

Predicts what an SX1276 receiver **reports** (RSSI, SNR, packet fate), not only the power at its antenna.
Any propagation model feeds it. Every receiver parameter carries a provenance tag.

**Install:** Python 3.9 or later, then `pip install -r requirements.txt`. **Tests:** `python -m pytest tests`.
**Licence:** MIT (see `LICENSE`). **Cite:** see `CITATION.cff`; each release has a Zenodo DOI.

From 1.1.0 one measured run and its profile are distributed: Bucharest run SNR_CONST
(`data/bench/SNR_CONST_RFM95_A_20261207_140250`, conducted, RFM95_A) and
`profiles/RFM95_A_SNR_CONST_Dec2026.json`. They are used by three of the self-checks and by
`tests/heldout_snr_const.py`. The run was measured by Dragoș Sucitu and is distributed under CC BY 4.0; see `data/bench/README.md` for credit and citation. Other bench data are not distributed. The `examples` folder holds simulated
templates only.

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

### Release 1.1.0: packet-time and idle noise floors (7 December 2026)

Bucharest run SNR_CONST held the generator C/N fixed (0 and -5 dB) and stepped signal and noise together
(in-channel noise -95 to -118 dBm, SF7 to SF12, 6,000 triggers). It showed two noise floors on one unit and one
session. Packet RSSI, packet SNR and decoding all saw a packet-time floor of -109.9 to -110.8 dBm. The idle
register (RegRssiValue between packets) saw -116.4 dBm, the 1.0.0 default. The 1.0.0 model had one floor and so
missed the run by 2.0 dB RMS in reported SNR and 2.0 dB in raw RSSI.

- **Idle floor separate from the packet-time floor** (`receiver.py`, `idle_mean`). A profile may hold
  `idle_floor` and `idle_offset`; the idle register then uses them. Without them the 1.0.0 behaviour is kept.
- **Idle-noise samples read and fitted** (`runio.py`, `calibrate.py`). `cell_noise.csv` is no longer skipped:
  its RF-off and AWGN-only samples (per-cell mean, not median) fit the idle floor and offset.
  The calibration report gives the packet-time floor minus the idle floor per SF.
- **Reception trained from added-noise runs** (`calibrate.py`). Where the noise-free levels do not reach the
  sensitivity slope, the threshold is fitted on effective SNR over every attempt, losses and CRC failures
  included. With one level on the slope, the width is held at its default. With none, the default threshold
  is lowered only if it contradicts levels that decoded, and the report says so.
- **SNR map beyond the fitted range** (`calibrate.py`). 1.0.0 held the last fitted value; a run that stopped
  short of the SNR plateau then predicted a flat SNR above it (error -12.4 dB at SF10, -90.3 dBm on run E3).
  The map now continues with the default shape, joined at the last fitted bin.
- **Profile** `profiles/RFM95_A_SNR_CONST_Dec2026.json` (all blocks) and the run folder in `data/bench`.
- **Held-out test** `tests/heldout_snr_const.py`: fit blocks 1-3, simulate blocks 4-5 (60 cells).
  Reported SNR RMSE 0.19 dB (max 0.44), raw RSSI RMSE 0.14 dB (max 0.40), delivery MAE 0.010 (max 0.13),
  against 2.04 dB, 1.96 dB and 0.033 (max 0.75) for the 1.0.0 defaults.
- **Three self-checks added** (13 in all): reported SNR at SF7, -118 dBm noise, C/N 0 dB (-7.87 dB);
  slope of RSSI + min(SNR, 0) at SF9, C/N -5 dB (1.007); idle register with RF off (-121.1 dBm).
- **Default parameters unchanged.** The packet-time floor moved between sessions (October -116 dBm;
  November and December -110 to -111 dBm) while the idle floor did not. Calibrate per session.

Public release 1.0.0 corresponds to internal development version 1.4.2. The internal versions below
were not released.

### Internal version 1.2.1 fixes

- **Added noise from `cn_db`.** Run loading now derives `N_ext = P_in - C/N` from the trigger
  table's `cn_db` column ('OFF' = no added noise). Before 1.2.1 these attempts were treated as
  noise-free, so a calibration that pooled noise-step runs anchored the noise floor on rows with
  added noise. Recalibrate any profile built from runs with `cn_db` set.
- **Conformance with added noise.** Theory noise is thermal plus the added noise, row by row; the
  noise-floor test uses rows without added noise when there are enough; the compression-law test
  fits one floor per noise level. Pooling noise levels previously inflated both tests.
- **Drift across runs.** Bench drift blocks are now run/block, so offsets between runs show up.
- **ABOVE_FLOOR in bench calibration** now restricts calibration to the kept levels (app and
  `run_calibration.py`), as the verdict states.

### Internal version 1.3.0: PDF reports

Every output can be written as a PDF (landscape A4; reportlab installs itself on first use).

- **App:** each conformance check has "Download conformance report (PDF)". The Reports tab has a
  PDF button per report and "Build combined report (PDF)"; "Save all reports" also writes
  `session_report.pdf`. Link-explorer and what-if figures are included in the reports.
- **`run_simulation.py`:** writes `simulation_report.pdf` (self-check, every scenario with its
  figure and summary, inference demo, measured validation with its conformance check).
  The measured-validation step now runs the conformance check before training; set
  `PROPAGATION_THEORY`, heights or exponent, and `CONFORMANCE_LIMITS` in `SETTINGS["MEASURED"]`.
- **`run_calibration.py`:** writes `calibration_report.pdf` and `conformance_report.pdf`.
- **`run_benchmark.py`:** writes `benchmark_report.pdf` and `conformance_training_data.pdf`.

### Internal version 1.3.1 fixes (from an external review of 1.3.0)

- **Register check reported honestly.** Bench conformance no longer hard-codes the chain. It runs
  the 8-bit range check on U and V (V accepted as 0..255 or signed) and, where library-mode values
  were logged (`lib`, `rssi_x100`, `snr_x100`), compares the conversion with them (0.5 dB RSSI,
  0.25 dB SNR). Without such values the agreement metric is NA and the report says that agreement
  was not tested.
- **Measured added noise preferred.** Run loading takes `N_ext` from the AWGN readback
  (`cn_inchannel_db`, joined by run, block and cell) where it was logged. Otherwise it infers it from
  `cn_db`, corrected by `GENERATOR_NOISE_BW_HZ` (scripts) or the noise-bandwidth box (app) when given.
  The source of each value is kept in `N_ext_source`.
- **ABOVE_FLOOR keeps passing configurations.** Only the configurations that triggered the verdict
  are restricted to their kept levels; the others keep all their levels.
- **Benchmark.** The training set respects ABOVE_FLOOR; calibration receives `N_ext`; lora_mrsim
  predictions receive the cell's added noise; attempts with added noise are scored in separate test
  sets (the other simulators have no input for added noise); the charitable constants are fitted on
  quiet attempts only. E1 results are unchanged (all its cells are quiet).

### Internal version 1.3.2 fixes

- **Library columns survive run loading.** `lib`, `rssi_x100` and `snr_x100` are kept when packet events
  are joined to triggers. When a trigger has lines from several library modes, U, V and the fate come
  from the first line, and every line is kept (`info["library_lines"]`) for the firmware-conversion
  check in the conformance report (app, `run_calibration.py`, `run_benchmark.py`).
- **Benchmark uses each cell's bandwidth and carrier** (`bw_hz`, `freq_hz` columns), with
  `DEFAULT_BW_HZ` and `DEFAULT_FREQ_HZ` in SETTINGS only for data without them. Charitable constants
  are fitted per SF and bandwidth. Simulators whose published tables cover 125 kHz only report
  "not modelled" at other bandwidths. E1 results are unchanged.

### Internal version 1.3.3

In Train → Field data, choose **Predict recorded RSSI and SNR** to benchmark archived values without a reporting-chain certificate. Supply a CSV with location IDs, distances in metres, and RSSI or SNR. Indicate if it contains all attempts and map the decoded flag if needed. The benchmark compares a log-distance regression with a training-mean baseline on received packets at held-out locations. Locations with identical ordered reported values stay in the same split. Scores and predictions are available in Reports.

### Internal version 1.3.4: dataset intake

**Automatic first.** Every CSV loaded in 'Check a dataset' or 'Train → Field data' passes through one intake
(`lora_mrsim/ingest.py`). Columns are matched loosely: case, spacing and units in brackets do not matter
(`RSSI (dBm)`, `Spreading Factor`, `Bandwidth (Hz)`, `Frequency (Hz)` are all found). Values are parsed:
`SF10` or `SF10BW125` gives SF10; a bandwidth of 1000 or less is read as kHz; 868.1 is read as MHz.
Where there is no distance column, distance is computed from coordinates (one "lat,lon,alt" column, or
separate latitude, longitude and altitude columns) and the gateway position; a row labelled "gateway" with
no RSSI is taken as the gateway position and set aside. Where there is no decoded flag and every row has
RSSI, the file is read as received packets only, and the loss tests report NA.

**Never the first column.** A column is accepted only if it passes a plausibility test (RSSI −160 to +10 dBm,
SNR −35 to +35 dB, distance 0.1 m to 300 km, SF 6–12, bandwidth 7.8–500 kHz, carrier 137–1020 MHz).
Two matching columns, or one column matching two measured items, is 'ambiguous'.

**Asked only on failure.** The 'Missing information' panel opens only for items detection could not settle,
and lists only those items: SF, bandwidth or carrier for the whole file; the gateway position; which rows the
file holds; the transmit power. Measured values (RSSI, SNR, receiver input power) and the transmit-power steps
of a fixed-path test cannot be typed by hand: choose the right column under 'Detected columns'. A typed
value never overrides a column that exists. Typed values are labelled **user-supplied** in the conformance
report (PDF, HTML, JSON), with every other input's column and source.

**Reporting chain.** When the chain cannot be identified from the data, the app asks for the receiver model
and the evidence. A typed answer gives DECLARED and nothing higher; it never gives IDENTIFIED or
RAW_REGISTERS_VERIFIED.

**One configuration at a time.** Conformance is assessed per (SF, bandwidth, carrier). In Train → Field data,
a file with several configurations asks which one to check and train; the chain check, conformance check and
training then use that configuration only, with its own carrier frequency.

**Archived values (describe only).** The 1.3.3 benchmark moved to 'Check a dataset' → archived values. It fits
no receiver or propagation model in the simulator and trains nothing; the gate and the conformance check do
not apply. Changes: locations are split by location only (identical ordered records at different locations are
reported, not merged); duplicates are removed by location, order and value; each configuration is fitted
separately; the training count rounds up and needs two training distances; a third predictor, 'floor_aware',
clips the log-distance line at a fitted reporting floor, and the report notes when held-out values sit at it.

### Internal version 1.3.5

A declared reporting chain needs both the receiver model and the evidence. 'Check dataset' stays disabled until
both are filled. In 1.3.4 an incomplete declaration ran as UNIDENTIFIED while the report listed the chain as
user-supplied; the report now records the chain only as it was actually used.

### Internal version 1.3.6

**Propagation theories.** The conformance check offers free space, two-ray, log-distance, dual slope,
Okumura-Hata (urban, suburban, open) and 3GPP TR 38.901 UMa, UMi street canyon and RMa, each with and without
line of sight. The theory's exponent is the slope of its path loss over the distances of the fitted packets.
Antenna heights are suggested from the file's altitudes when it has a gateway position (nodes assumed 1.5 m above
ground). Choose the theory from the site before running the check, not after.

**Three new instrument checks** (each refuses when out of tolerance):
- I5: decoded packets at the lowest reported RSSI with SNR >= +3 dB (clipped RSSI log or floor offset);
- I6: locations whose ordered RSSI/SNR records repeat another location's (duplicated files);
- I7: weakest decoded SNR (1st percentile) against the declared SF's limit (wrong SF, pooled SFs).

Their tolerances were set on clean simulations (seed 99) and the real archives, before the round-2
fault-injection test (`tests/fault_injection.py`, seed 2027). Rows with missing RSSI are left out of chain
identification and scored by I3.

### Internal version 1.3.7: accompanying paper or data descriptor

In 'Check a dataset' and 'Train → Field data' you can attach the dataset's paper or data descriptor (PDF, TXT, MD
or HTML) next to the CSV. The reader (`lora_mrsim/descriptor.py`) uses fixed patterns, not a language model, so the
same document always gives the same proposals. It looks for spreading factor, bandwidth, carrier, transmit power,
coding rate, radio hardware, firmware and antenna heights, and shows each with its page and sentence. Sentences
about LoRa in general, regulation or other work are skipped.

- Nothing is applied until you accept it. A value found in several forms is offered as a choice, with "don't use"
  as the default.
- Data columns always win. Order of precedence: column, then document, then typed value. A column that disagrees
  with the document is reported as a conflict in every report.
- Hardware and firmware named in the document prefill a declared reporting chain, with the quoted sentence, page,
  file name, DOI and SHA-256 as evidence. A declared chain stays DECLARED.
- A scanned PDF has no extractable text; the app says so and asks instead.

Test: `tests/descriptor_extraction_test.py` plants known values in synthetic descriptors with distracting
sentences. On phrasing written after the reader was finished (second held-out set, 200 documents, a quarter as
PDF), every item was either proposed correctly or offered as a choice that includes the correct value; no single
wrong value was proposed and nothing was missed.

### Internal version 1.3.8: calibrated ESP archives

Some archives store ESP (estimated signal power, ESP = RSSI + SNR - 10log10(1 + 10^(SNR/10))) instead of packet
RSSI, often calibrated as a + b x ESP. Every reporting chain now has an 'ESP from ...' form (for example 'ESP from
RadioHead RH_RF95'). Declare it in 'Check a dataset' (Reporting chain: Declared with evidence, then the chain form
and the calibration offset a and slope b) or in 'Train → Field data' (Declare with evidence). The check verifies
that the declared form with a and b reproduces at least 95 % of the archived values; a wrong form or wrong a, b is
refused. The archive is then returned to packet RSSI on the register scale for the near-sensitivity tests. ESP
forms are declared only: identification from the data does not try them.

Intake finds a column named ESP (or 'estimated signal power') when no RSSI column exists, and notes that it must be
declared with an ESP form. For RadioHead chains, the theoretical noise floor of the check is shifted by the
measured LNA-boost-off offset (-5.1 dB). Identified chains other than the plain offset form are also returned to
packet RSSI before the near-sensitivity tests.

### Internal version 1.3.9: wide archives (Funchal layout)

Archives that store one row per location with numbered packet columns (RSSI1..RSSIn, SNR1..SNRn, or ESP1..ESPn)
are reshaped automatically to one row per packet. The row's ID column (or the row number) becomes the location;
the timestamp plus the packet number becomes the record order. Gateway and node coordinates in separate columns
(Latitude_GA / Longitude_GA and Latitude_ED / Longitude_ED, or gw_lat / node_lat and similar) give the distance
for every row, with per-row gateway positions where the gateway moved. An empty RSSI cell is read as a lost packet
unless you say the file holds received packets only. Timestamps such as 26/02/2025-09:04:43 are read day first.

### Internal version 1.4.0: layout recipes and user-declared processing

Everything specific to one archive is now an input, not code.

- **Empty cells.** For files where an empty RSSI cell is possible, you say what it means: packet not received,
  two-way request-reply exchange not completed (as in Funchal), or nothing (received packets only). For a
  request-reply file the checks and training use completed exchanges only, because an empty slot cannot say which
  direction failed.
- **Slot-to-device mapping.** For wide files, type which device sent each numbered packet column, from the paper:
  `1,5=A; 2,6=B; 3,7=C; 4,8=D` or `1-4=frame1; 5-8=frame2`. The report lists each device's offset from a
  same-location comparison, where propagation cancels.
- **The authors' processing steps.** Under a declared chain choose 'Custom: firmware chain + the authors'
  processing steps', pick the firmware chain the steps start from, and type the steps in the authors' order, for
  example `esp`, `linear a=.. b=..` or `inverse a=.. b=..`, `esp_to_rssi`, `round q=1` (also `offset c=..`).
  A preview shows what the steps make of typical chain outputs, so a wrong direction or sign shows at once. The
  check verifies that the steps reproduce the archive and undoes them before the noise-floor tests. What it can and
  cannot see: a wrong slope b breaks the archive's value grid and is refused; a wrong additive offset a is absorbed
  by the register value and passes the form check, but moves the recovered noise floor by the same amount, which the
  noise-floor test flags; an ESP step that is missing or extra may not be detectable when b is close to 1. Type the
  steps exactly as the authors give them.
- **Layout recipe.** Every choice for a file (columns, empty-cell meaning, mapping, typed values, declared chain and
  steps, propagation theory) is saved under the file's SHA-256 in `recipes/` and reloads by itself when the same
  file is opened. Download it and publish it with the paper; load someone else's recipe to read the archive the
  same way.

### Internal version 1.4.1: the importer shows its interpretation before any fit

- **No default for an empty record.** When the file has empty RSSI records and no decoded flag, you must say what
  they mean: received packets only, one-way transmission attempts, or request-reply exchanges. The choice goes into
  every report and decides which analyses are permitted. A request-reply file gives no one-way loss rate.
- **Interpretation panel.** Before the check or a fit, the app shows the counts (source rows, scheduled slots,
  imported, completed, incomplete, set aside, excluded, locations with no completed exchange), the outcome label and
  the permitted analyses. 'Check dataset', 'Describe archived values' and training stay disabled until you tick
  that you have checked it; the tick resets whenever the interpretation changes.
- **Numbered columns must line up.** Before reshaping, RSSIk is matched with SNRk. A slot number present for one and
  not the other, or rows where one value of a slot is blank and the other is not, are flagged by slot. You exclude
  slots or confirm that you have reviewed them; the counts show what was excluded.
- **Declared chain, stage by stage.** Receiver hardware, firmware conversion, calibration steps and export
  processing are separate fields, each with its own evidence. The report shows which stages are documented and
  whether record-level agreement was tested (and its result). Without a documented firmware conversion the chain is
  declared but not verified; prediction of the recorded values stays available.
- **Exchange-completion scoring.** For request-reply files, 'archived values' also fits and scores completion on
  every scheduled slot, zero-reply locations included, with the same location split as the RSSI/SNR scores (which
  use completed slots only).
- **Regression fixtures** (`tests/fixtures`, `tests/test_regression_fixtures.py`): a request-reply wide file, a
  received-only file in the Portland layout, and a file with mismatched numbered columns. The tests check counts,
  outcome labels and permitted analyses. Set MRSIM_FUNCHAL_GA_DOWNLINK and MRSIM_PORTLAND to run the same checks on
  the real files (Funchal GA downlink: 9,624 slots, 4,174 completed, 5,450 incomplete, 457 locations without reply).

### Internal version 1.4.2: two more reporting chains

- `DATASHEET_164`: the data-sheet law on the SX1276 low-frequency port (433-525 MHz), constant -164. Identified on the
  Jovalekic ODT 434 MHz set (100 % of records reproduced).
- `LIBELIUM_SX1272`: the Libelium SX1272 library. Below 0 dB SNR the stored "RSSI" is computed from SNR,
  trunc(-174 + 10log10(BW) + 6 + SNR), so it holds no power information; at SNR >= 0 it is -139 + U. Declared on the
  Jovalekic Libelium set it reproduces 100 % of records. The conversion to the register scale returns NaN for the
  SNR-derived records, so they never enter a floor or slope fit.
- Fix: `identify` no longer stops with `IndexError` when a fractional segment holds no records.
- `tests/compare_calibrations.py` (SETTINGS block) compares bench calibrations and published coefficients on one
  register scale: slope against input power, offset at -90 and -100 dBm, and the noise floor.

## Acknowledgements

Bench measurements by Dragoș Sucitu (National University of Science and Technology Politehnica Bucharest) informed the
receiver model. Ana-Maria Drăgulinescu facilitated access to the laboratory. Nikola Jovalekić shared the conducted
bench records of the study by Jovalekić, Drndarević, Pietrosemoli, Darby and Zennaro (Sensors 18(9):2853, 2018,
doi:10.3390/s18092853) and of his doctoral thesis; the `DATASHEET_164` and `LIBELIUM_SX1272` chains were identified
from those records. Those records are not distributed with this package.
## Contact

Questions and bug reports: open an issue at https://github.com/edwardanoliefo/lora_mrsim/issues
or write to Edward C. Anoliefo, edward.anoliefo@unn.edu.ng. or edward.anoliefo@gmail.com
