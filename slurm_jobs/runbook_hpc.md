# HPC Runbook (CSC Roihu)

Run every command from the repository root on `roihu-cpu`. Tick each box only after the stated output exists. Details: [README.md](README.md), [roihu_cheatsheet.md](roihu_cheatsheet.md).

## 1. Stage-2 Confirmatory Simulation (`S18`–`S21b`, `R = 1,000`, `B = 2,000`) — Pending

- [ ] Set scheduler account and partition
  ```bash
  export SBATCH_ACCOUNT=project_2019570 SBATCH_PARTITION=small
  ```
- [ ] Check remaining CPU BU (`csc-projects`)
- [ ] Verify Stage-2 script inventory
  ```bash
  uv run pytest tests/test_stage2_slurm_inventory.py -q
  ```
- [ ] Preview submission (submits nothing)
  ```bash
  bash slurm_jobs/submit_05_stage2_simulation.sh --approve --dry-run
  ```
- [ ] Submit all 7 jobs (or append scenario substrings, e.g. `s18 s21`; rerun after timeout to resume)
  ```bash
  bash slurm_jobs/submit_05_stage2_simulation.sh --approve
  ```
- [ ] Monitor jobs and logs
  ```bash
  squeue --me
  tail -f Results_manuscript_ml/slurm_logs/<job-name>-<jobid>.out
  ```
- [ ] Check CPU efficiency and BU cost after first completion (`seff <jobid>`)

Tick each scenario when `Results_manuscript_ml/validation_stage2/<scenario>/run_provenance_simulation_calibration.json` exists:

- [ ] `s18_glycerol_closure_pre_snv`
- [ ] `s18b_glycerol_pre_snv_subtracted`
- [ ] `s19_bimodal_acquisition_regime_omitted`
- [ ] `s19b_bimodal_acquisition_regime_modeled`
- [ ] `s20_nonmonotone_block_drift_consecutive_pairs`
- [ ] `s21_intermittent_contiguous_batch_artifact`
- [ ] `s21b_intermittent_batch_artifact_screened`

- [ ] Merge all 7 scenario reports into `Results_manuscript_ml/validation_stage2_merged/`
  ```bash
  uv run python slurm_jobs/merge_stage2_simulation_reports.py
  ```
- [ ] Confirm merged outputs exist: `simulation_calibration_report.csv`, `simulation_scenarios_summary.csv`, `merge_manifest.json`, `run_provenance_validation_stage2.json`
- [ ] Sync `Results_manuscript_ml/validation_stage2_merged/` to local workspace, switch `build_figures.py` and `build_results.py` from `validation_stage2_dev/` to `validation_stage2_merged/`, and rebuild manuscript PDFs

## 2. Stage-1 Simulation and Cohort (`01`–`04`) — Completed (2026-11-28)

Reference commands for locked `config/manuscript_ml.yaml` (`SHA-256 39aef823...`):

- [x] Simulation preflight: `bash slurm_jobs/preflight.sh --scope simulation --skip-audit --require-scheduler`
- [x] Stage-1 simulations (`S01`–`S17` + MDE): `bash slurm_jobs/submit_02_simulation.sh`
- [x] Merge Stage-1 reports: `uv run python slurm_jobs/merge_simulation_reports.py` (`Results_manuscript_ml/validation_merged/`)
- [x] Data store build: `uv run scripts/manage_data_store.py prepare`
- [x] Cohort preflight: `bash slurm_jobs/preflight.sh --scope cohort --audit --require-scheduler`
- [x] Cohort jobs (`01`, `03`, `04`): `bash slurm_jobs/submit_cohort.sh --approve` (`readiness_review/`, `cohort_primary_point/`, `cohort_primary_bootstrap/`, `cohort_sensitivity/`)
