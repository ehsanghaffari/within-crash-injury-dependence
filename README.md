# Within-crash injury dependence and aggregation bias in crash severity prediction

Research code for marginal-preserving dependence modeling using Pennsylvania crash records (2016–2025).

## Usage

1. Install the dependencies: `python -m pip install -r requirements.txt`.
2. Obtain CRASH, PERSON, VEHICLE and ROADWAY tables from [PennDOT](https://experience.arcgis.com/experience/51809b06e7b140208a4ed6fbad964990/page/Statewide). Set `PENNDOT_DATA_DIR` and `PENNDOT_OUTPUT_DIR` to absolute paths.
3. Run the stages from their own directories, using the same Python environment throughout:

| Stage | Command |
|---|---|
| 01 | `RUN_PHASE_0_AUDIT.cmd` |
| 02 | `python run_pilot.py`, followed by `RUN_RECOVERY.cmd --source-run PATH` for the original numerical-recovery workflow |
| 03 | `RUN_STEP5.cmd --source-run PATH` |
| 04 | `RUN_STEP6_ABC.cmd --source-run PATH --step5-run PATH` |
| 05 | `RUN_STEP6_FINAL.cmd --source-run PATH --step5-run PATH --step6-run PATH` |
| 06 | `RUN_2023.cmd --source-run PATH --step5-run PATH --step6-run PATH --final-run PATH` |
| 07 | `RUN_FINAL_6FG.cmd --source-run PATH --step5-run PATH --step6-run PATH --final-run PATH` |

Replace `PATH` with the corresponding local run directory. Later stages require the original compatible fitted checkpoints, cached evaluations and recorded fingerprints; they are not a verified fresh-data retraining workflow. No raw records or trained models are distributed. Load only trusted local checkpoints. The optional external-transfer code was not used in the reported study.

Essential protocol files and machine-readable integrity checks are retained alongside their corresponding executable stages. See `protocol/PUBLIC_RELEASE_HASHES.json` for documentation-only changes. A full-data rerun of this release has not been verified.

MIT License.
