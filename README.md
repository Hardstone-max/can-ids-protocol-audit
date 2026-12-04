# Evaluation code and archived scores — protocol-resolved audit of benign-derived CAN intrusion detection

This repository accompanies the manuscript **“Benign-Derived Priors for CAN Intrusion Detection: A Protocol-Resolved Audit of Gates, Transfer, and Physical-Bus Rules”** (IEEE Sensors Journal submission, 2026).

It contains the evaluation scripts and the archived result files that back the numbers reported in the paper. It is **not** a detector package and **not** a dataset release.

---

## What is (and is not) here

| Included | Not included |
|---|---|
| Evaluation, replay and audit scripts (`code/`, `code/analysis/`) | Raw CAN datasets (Car-Hacking, OTIDS, ROAD) — available from their original publishers |
| Archived result files: JSON/CSV summaries, markdown reports (`out/`) | Trained model binaries and large intermediate arrays (`*.joblib`, `*.npy`, `*.npz`) |
| Evidence index, decision log, A4 version ledger (`docs/`) | Firmware binaries (available from the corresponding author on reasonable request) |
| Verifier scripts used to check that numbers did not drift | Any deployment claim: nothing here was measured as an end-to-end vehicle system |

## Environment

- Python **3.11**
- Core: `numpy`, `pandas`, `scikit-learn`, `pyarrow`, `matplotlib`
- Optional (needed only for specific parts): `torch` (independent CNN scores), `python-can` + `pyocd` + `pyserial` (physical-bus replay/flashing scripts), `python-docx`, `joblib`

```bash
pip install -r requirements.txt
```

## Data layout expected by the scripts

Paths are defined once in `code/common_lean.py`:

```python
WORKSPACE = r'E:\SCI\CAN_IDS\workspace'                        # helper modules (prior_features.py)
CH        = r'E:\SCI\CAN_IDS\datasets\car_hacking_parquet'
OT        = r'E:\SCI\CAN_IDS\datasets\otids_parquet'
RD        = r'E:\SCI\CAN_IDS\datasets\road_parquet'
_OUT      = ...                                                # where outputs are written
```

To run on your own copy, edit those constants only. A copy of the helper module `prior_features.py` is shipped in `code/vendor/`; point `WORKSPACE` at that folder (or at your own copy of the module) to resolve the imports.

The parquet files are expected to have the columns `ts` (timestamp, s), `id` (CAN identifier), `d0`–`d7` (payload bytes), `label`.

## Script map (script → archived output → manuscript item)

| Script | Output | Used for |
|---|---|---|
| `code/a0_repro.py` | `out/a0/cascade_repro.json`, `out/a0/table3_archive_check.json` | archived cascade reproduction and archive checks behind the PTQ table |
| `code/a1_intact.py` | `out/a1/a1_intact.json`, `out/a1/a1_summary.csv` | intact-stream gate/RF comparison (main count/novel-ID gate table) |
| `code/a2_ptq.py` | `out/a2/a2_ptq.json` | layer-aligned simulated INT8 quantization (CNN table) |
| `code/a3_baselines.py` | `out/a3/a3_baselines.json` | matched-baseline comparisons for the CNN path |
| `code/a4_transfer.py` | `out/a4/a4_transfer.json`, `out/a4/a4_table.csv` | source-calibrated and target-calibrated CH→OTIDS transfer (transfer table) |
| `code/a6_resources.py` | `out/a6/a6_resources.json` | static resource ledger (flash/RAM/bss) |
| `code/a8_nonempty.py` | `out/a8/a8_verify_output.txt` | empty-bucket accounting of the legacy filtered-stream pool |
| `code/b0_rule_design.py`, `code/b0b_dev_sweep.py` | `out/b0/*.json` | byte-rule family and deviation-threshold design scans |
| `code/b1_build.py`, `code/b1_build_minmax.py`, `code/b1c_build_minmax70.py` | `out/b1/b1_build*.json` | firmware/profile builds used for the physical-bus replays |
| `code/b1_replay.py`, `code/b1_alarm_profile.py`, `code/b1_drift.py`, `code/b1_summary.py` | `out/b1/*.json`, `out/b1/b1_summary.csv` | physical-bus replay counts, alarm profile and benign-diagnostic figure |
| `code/b2_pick.py` | `out/b2/b2_windows.json` | selection of the replayed excerpts |
| `code/b3_build.py`, `code/b3_run.py` | `out/b3/b3_result.json` | cross-MCU negative control (F103 profile with a changed byte bound) |
| `code/analysis/c1_curve.py` | `out/c1_curve/` | threshold-tightening sensitivity scan |
| `code/analysis/c2_mcnemar.py` | `out/c2_mcnemar/` | paired decisions and the nominal two-sided binomial p |
| `code/analysis/c2_knobs.py` | `out/c2_knobs/knobs.csv` | two-knob threshold/prior scan |
| `code/analysis/c3_gate_ablation.py` | `out/c3_gate_ablation/` | gate ablations |
| `code/analysis/c3_road_loco.py` | `out/c3_road/` | leave-one-capture-out ROAD folds |
| `code/analysis/c4_a4_purge.py` | `out/c4_a4purge/` | whole-second boundary-purge sensitivity for transfer |
| `code/analysis/c4_hoto_purge.py` | `out/c4_hoto/` | boundary-purge sensitivity for the temporal normal holdout |
| `code/analysis/c4_verify_majority.py` | `out/c4_majority/` | majority-relabelling check |
| `code/analysis/c4_*_indices.py`, `code/analysis/c4_a2_manifest.py` | `out/c4_indices/` | index/manifest consistency checks |
| `code/check_numbers_unchanged.py`, `code/audit_numbers.py`, `code/verify_archive.py`, `code/recheck_determinism.py`, `code/make_evidence_index.py` | — | verification utilities (do not produce reported numbers) |

## Reproducibility notes

- The scripts were run on the authors' machine with the dataset parquet files above; absolute paths are hardcoded in `common_lean.py` for archival integrity rather than portability.
- Archived result files in `out/` are the exact files referenced in `docs/证据索引_20261109.md` (evidence index with byte sizes and SHA-256 prefixes).
- `docs/裁决_数字校验口径_20261111.md` records how numbers were compared across versions; `code/check_numbers_unchanged.py` implements that check and was used to confirm that text revision did not change any reported number.
- Hardware scripts (`b1_*`, `b3_*`, flashing `.cmd` files) require the corresponding MCU, CAN adapter and firmware images; they are included for transparency, not for one-command reproduction.

## Licence and citation

Code is released under the MIT licence (see `LICENSE`). The archived scores and reports are provided for verification of the published results.

If you use this code, please cite the manuscript (and, once available, the archived release DOI recorded in `CITATION.cff`).
