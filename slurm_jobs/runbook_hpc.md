# HPC runbook

Checklist for the manuscript ML campaign on Roihu. Run every command from the
repository root on `roihu-cpu`. Tick a box only when the expected files exist.
Background and troubleshooting: [README.md](README.md).

## 1. Setup

- [x] Export the scheduler settings (or add them to `~/.bashrc`)

  ```bash
  export SBATCH_ACCOUNT=project_2019570 SBATCH_PARTITION=small
  ```

- [x] Budget is sufficient: `csc-projects` (CPU BU remaining)
- [x] Preflight passes

  ```bash
  bash slurm_jobs/preflight.sh --scope simulation --skip-audit --require-scheduler
  ```

## 2. Simulation

- [x] Submit (skips jobs already running or finished; rerun after timeouts)

  ```bash
  bash slurm_jobs/submit_02_simulation.sh --dry-run
  bash slurm_jobs/submit_02_simulation.sh          # all; or: ... 05 11  (selected)
  ```

- [x] Monitor: `squeue --me` and `tail -f Results_manuscript_ml/slurm_logs/<name>-<jobid>.out`

Expected files: `validation/<scenario>/simulation_scenarios_summary.csv` and
`simulation_calibration_report.csv`; for 18,
`validation/mde_signal_curve/simulation_mde_curve.csv`.

- [x] 01 `linear_biological_signal`
- [x] 02 `no_association_reference`
- [x] 03 `nonlinear_proxy_linear_covariates`
- [x] 04 `nonlinear_proxy_quadratic_covariates`
- [x] 05 `systematic_ab_shift_and_label_drift`
- [x] 06 `formula_linked_friedewald_ldl`
- [x] 07 `anchor_correlation_none`
- [x] 08 `anchor_correlation_high`
- [x] 09 `qc_map_dropout`
- [x] 10 `ablation_no_technical_covariates`
- [x] 11 `high_dim_technical_nuisance`
- [x] 12 `strong_shared_preparation`
- [x] 13 `correlated_ab_sample_errors`
- [x] 14 `unequal_ab_sample_errors`
- [x] 15 `nonlinear_spectral_signal`
- [x] 16 `correlated_within_sample_maps`
- [x] 17 `covariate_missingness`
- [x] 18 MDE curve

- [x] After the first jobs finish, check cost and efficiency: `seff <jobid>`
  (expect ≥80% CPU efficiency, billed on CPU, ~14 BU per scenario;
  checked 2026-11-28: 93–95% for scenarios 02 and 18, 70% for the 16-core
  scenario 01 run)
- [x] Merge reports → `Results_manuscript_ml/validation_merged/`

  ```bash
  uv run python slurm_jobs/merge_simulation_reports.py
  ```

## 3. Cohort

Do not start until outcome analysis is authorized.

- [x] Rebuild and strict-validate the store (done 2026-11-28: 1452 files,
  147 subjects, strict validation passed). Repeat only if the raw data,
  clinical metadata or preprocessing code change:

  ```bash
  uv run scripts/manage_data_store.py prepare
  ```

- [x] Cohort preflight reported `ready_for_cohort_evaluation=true` (2026-11-28)

  ```bash
  bash slurm_jobs/preflight.sh --scope cohort --audit --require-scheduler
  ```

- [x] Submit (audit first, outcome jobs run `afterok`)

  ```bash
  bash slurm_jobs/submit_cohort.sh --approve --dry-run
  bash slurm_jobs/submit_cohort.sh --approve
  ```

  Per stage instead: `submit_01_readiness.sh`, then
  `submit_03_cohort_primary.sh --approve` and
  `submit_04_cohort_sensitivity.sh --approve`.

- [x] Readiness audit → `readiness_review/`
- [x] Primary point estimate → `cohort_primary_point/`
- [x] Primary bootstrap interval → `cohort_primary_bootstrap/`
- [x] Sensitivity and secondary endpoints → `cohort_sensitivity/`

Completed 2026-11-28, jobs 3527538–3527541, all `COMPLETED` (exit 0, empty `.err`).
Bootstrap interval used 2000 draws. Wall times were 6–40 s, so the per-job
CPU efficiency is low (3–31%) and the requested 128 CPUs / 240 GB are
oversized for this cohort; reduce them in the `.sbatch` files for any rerun.
