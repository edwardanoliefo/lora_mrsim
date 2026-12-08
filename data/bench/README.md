# Bench data: run SNR_CONST

**Measured by:** Dragoș Sucitu (Rohde & Schwarz Romania; AIoT-Xplorer Lab, National University of Science and
Technology Politehnica Bucharest), ORCID 0009-0001-2188-6125.
**Measurement design and analysis:** Edward C. Anoliefo (University of Nigeria, Nsukka).
**Laboratory access:** Ana-Maria Drăgulinescu (Politehnica Bucharest).

**Licence:** CC BY 4.0 (the data in this folder). The code of the repository remains under the MIT licence.

**If you use these data, cite:** D. Sucitu and E. C. Anoliefo, *SX1276 (RFM95) constant-C/N conducted
bench run SNR_CONST*, in E. C. Anoliefo, lora_mrsim version 1.1.0, Zenodo, 2026.

## Run

| Item | Value |
|---|---|
| Folder | `SNR_CONST_RFM95_A_20261207_140250` |
| Date | 7 December 2026 (UTC 12:02 to 14:40) |
| Generator | Rohde & Schwarz SMBV100B, LoRa signal plus AWGN (1 MHz system bandwidth) |
| Receiver | HopeRF RFM95W (SX1276), unit RFM95_A, raw-register firmware CONFIG_RX_RAW_5.0 |
| Path | conducted, 20.30 dB measured by power-sensor substitution (14 Oct 2026) |
| Radio | 868 MHz, 125 kHz, CR 4/5, 16-byte payload, SF7 to SF12 |
| Design | in-channel AWGN -95, -105, -110, -114, -118 dBm at C/N 0 and -5 dB; 60 cells; 5 randomised blocks of 20 triggers |
| Outcome | 6,000 triggers: 5,704 valid, 142 CRC failures, 154 no packet; sentinel -90.3 dBm read -99 dBm (SD 0.12 dB, 70 frames) |

## Files

| File | Content |
|---|---|
| `trigger_windows.csv` | one row per trigger, with verdict |
| `packet_events.csv` | one row per received packet: raw registers U (PktRssiValue), V (PktSnrValue), CRC flag |
| `awgn_readback.csv` | generator carrier and noise power read back per cell |
| `cell_noise.csv` | RegRssiValue sampled between packets, RF off and AWGN only |
| `run_metadata.json`, `radio_config.jsonl` | run settings, receiver register read-back |
| `receiver_serial.jsonl` | raw serial log |
| `bench_record.csv` | bench record as filled on the day |
