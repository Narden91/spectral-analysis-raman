# Manuscript ML Slurm Jobs

One `.sbatch` script per experiment for CSC Roihu (`roihu-cpu`). Do not submit `manuscript_ml/run_all.py`.

- Checkbox runbook: [runbook_hpc.md](runbook_hpc.md)
- Roihu command reference: [roihu_cheatsheet.md](roihu_cheatsheet.md)
- Local CLI reference: [manuscript_ml/runbook.md](../manuscript_ml/runbook.md)

Creating or submitting scripts does **not** authorize clinical-outcome runs.

## Launchers

| Stage | Config | Launcher | Output under `Results_manuscript_ml/` |
|---|---|---|---|
| 01 | `config/manuscript_ml.yaml` | `bash slurm_jobs/submit_01_readiness.sh` | `readiness_review/` |
| 02 | `config/manuscript_ml.yaml` | `bash slurm_jobs/submit_02_simulation.sh [NN ...]` | `validation/<scenario>/` -> `validation_merged/` |
| 03 | `config/manuscript_ml.yaml` | `bash slurm_jobs/submit_03_cohort_primary.sh --approve` | `cohort_primary_point/`, `cohort_primary_bootstrap/` |
| 04 | `config/manuscript_ml.yaml` | `bash slurm_jobs/submit_04_cohort_sensitivity.sh --approve` | `cohort_sensitivity/` |
| 01->03+04 | `config/manuscript_ml.yaml` | `bash slurm_jobs/submit_cohort.sh --approve` | All cohort stages (`afterok`) |
| 05 | `config/manuscript_ml_stage2.yaml` | `bash slurm_jobs/submit_05_stage2_simulation.sh --approve [token ...]` | `validation_stage2/<scenario>/` -> `validation_stage2_merged/` |

Every launcher accepts `--dry-run` (preview only) and `--force` (rerun completed directories), skips jobs already queued or running, and skips directories that already hold `run_provenance_*.json`.

Set account and partition before submission (`MS_ML_ACCOUNT` and `MS_ML_PARTITION` override `SBATCH_*`):

```bash
export SBATCH_ACCOUNT=project_2019570 SBATCH_PARTITION=small
```

Run from the repository root so `$SLURM_SUBMIT_DIR/slurm_jobs/env.sh` and `Results_manuscript_ml/slurm_logs/` resolve.

## Merge and Inventory Checks

- Stage-1 merge: `uv run python slurm_jobs/merge_simulation_reports.py` (skips the MDE single-setting calibration CSV; `--allow-partial` for mid-campaign checks).
- Stage-2 merge: `uv run python slurm_jobs/merge_stage2_simulation_reports.py` (combines `S18`–`S21b` and writes `run_provenance_validation_stage2.json`).
- Inventory checks: `uv run python slurm_jobs/check_job_inventory.py` and `uv run pytest tests/test_slurm_job_inventory.py tests/test_stage2_slurm_inventory.py -q`.
- All `.sh` and `.sbatch` files must keep Unix LF endings (enforced by `.gitattributes` and tests).

## Resources, Billing, and Resume

| Jobs | CPUs | Memory | Wall time |
|---|---:|---:|---:|
| `01_readiness_audit` | 2 | 16G | 0:30 |
| `02_simulation_01`..`17` | 32 | 32G | 4:00 |
| `02_simulation_18_mde_signal_curve` | 32 | 32G | 8:00 |
| `03_cohort_primary_point_estimate` | 16 | 30G | 4:00 |
| `03_cohort_primary_bootstrap_interval` | 128 | 240G | 12:00 |
| `04_cohort_sensitivity_and_secondary_endpoints` | 128 | 240G | 48:00 |
| `05_stage2_simulation_s18`..`s21b` | 32 | 32G | 4:00 |

- On `small`, Roihu bills `max(0.75 * cores, 0.375 * GiB)` BU/hour on allocated resources; keep memory `<= 2 GiB/core`.
- Stage-1 cohort jobs (`03`, `04`) finished in 6–40 s on 2026-11-28; lower CPUs and memory before any rerun.
- Simulation scripts pass `--resume`, `--no-gpu`, and 1 BLAS thread per `joblib` worker (`env.sh`). Resubmitting after a timeout resumes from checkpoints; changing core count does not change per-replicate seeds.

## Common Errors

| Symptom | Cause and fix |
|---|---|
| `env.sh: No such file or directory` | Run launcher from repository root |
| `AssocMaxSubmitJobLimit` | Export `SBATCH_ACCOUNT=project_2019570` |
| Instant failure with empty logs | Create `Results_manuscript_ml/slurm_logs/` or use the submit launcher |
| `OUT_OF_MEMORY` | Increase `--mem` or lower `--cpus-per-task` in the `.sbatch` file |
| `$'\r': command not found` | Convert script to Unix LF endings |
