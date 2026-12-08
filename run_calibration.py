"""Calibrate the SX1276 receiver model from bench run folders. Edit SETTINGS, then press Run.

Each entry in RUN_FOLDERS is a run folder as the logger writes it (trigger table, packet_events.csv,
run_metadata.json, ...). List several folders of the same unit to calibrate from all of them together.
"""
# ============================== SETTINGS ==============================
RUN_FOLDERS = [
    r"C:\Users\new\LORA\BENCH\E1",
]
PROFILE_NAME = "RFM95_A bench"
USE_DECLARED_THRESHOLDS = True      # used only where the sweep does not reach the sensitivity slope
OUTPUT_DIR = "calibration_output"   # created next to this script
CONFORMANCE_LIMITS = {}             # override tolerances, e.g. {"I4_strong_signal_offset": (2.0, 12.0)}; {} = defaults
REFUSE_NONCONFORMING = True         # stop when the conformance verdict is REFUSE or SPLIT
GENERATOR_NOISE_BW_HZ = None        # AWGN bandwidth on the generator (Hz); used only if a run adds noise and
                                    # no AWGN readback (cn_inchannel_db) was logged. None = equal to channel
# =====================================================================
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lora_mrsim.runio import load_run_paths
from lora_mrsim.calibrate import calibrate_bench
from lora_mrsim import profiles, conformance

att, info = load_run_paths(RUN_FOLDERS, noise_bw_hz=GENERATOR_NOISE_BW_HZ)
print(f"{info['n_attempts']} attempts, runs {info['runs']}, fates {info['fates']}")
for m in info["messages"]:
    print("WARNING:", m)
out = HERE / OUTPUT_DIR
out.mkdir(exist_ok=True)
crep = conformance.assess_bench(att, limits=CONFORMANCE_LIMITS or None, name=PROFILE_NAME,
                                library_lines=info.get("library_lines"))
crep.to_html(out / "conformance_report.html"); crep.to_json(out / "conformance_report.json")
crep.to_pdf(out / "conformance_report.pdf")
print(f"Conformance with theory: {crep.verdict}. {conformance.VERDICT_TEXT[crep.verdict]}")
for r in crep.reasons:
    print("  -", r)
if REFUSE_NONCONFORMING and not crep.trainable:
    raise SystemExit(f"Calibration stopped. See {OUTPUT_DIR}/conformance_report.html")
if crep.verdict == "ABOVE_FLOOR":
    att = att[conformance.keep_mask_bench(att, crep)]
    print(f"ABOVE_FLOOR: calibrating on {len(att)} attempts at the kept levels only.")
cols = [c for c in ["P_in", "D", "U", "V", "N_ext", "sf", "bw_hz"] if c in att]
prof, rep = calibrate_bench(att[cols], use_D=True, name=PROFILE_NAME, source="runs " + ", ".join(info["runs"]),
                            known_thresholds=info["thresholds"] if USE_DECLARED_THRESHOLDS else None,
                            idle_noise=info.get("idle_noise"))
if info["units"]:
    prof["unit"] = ", ".join(info["units"])
if info["path_loss_db"]:
    prof["path_loss_db"] = info["path_loss_db"]
att.to_csv(out / "attempts_joined.csv", index=False)
rep.to_csv(out / "calibration_report.csv", index=False)
profiles.save(prof, HERE / "profiles" / f"{PROFILE_NAME.replace(' ', '_')}.json")
print(rep.round(3).to_string(index=False))
import lora_mrsim
from lora_mrsim import reports
items = {"conformance": reports.item("Conformance with theory", "conformance", conformance=crep),
         "calibration": reports.item(f"Bench calibration: {PROFILE_NAME}", "table", df=rep,
                                     text="Runs: " + ", ".join(info["runs"]))}
reports.report_pdf(items, title=f"Calibration report: {PROFILE_NAME}", version=lora_mrsim.__version__,
                   path=out / "calibration_report.pdf")
print(f"Profile saved to profiles/{PROFILE_NAME.replace(' ', '_')}.json; joined attempts and reports "
      f"(calibration_report.pdf, conformance_report.pdf) in {OUTPUT_DIR}/")
