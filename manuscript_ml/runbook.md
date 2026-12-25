# Manuscript ML Experiment Runbook

Updated 25 December 2026. Active design: [docs/research_design.md](../docs/research_design.md). Manuscript: [ml_paper/main.tex](../ml_paper/main.tex). Cluster checklist: [slurm_jobs/runbook_hpc.md](../slurm_jobs/runbook_hpc.md).

Core math lives in [src/analysis/paired_lipid/](../src/analysis/paired_lipid/). Locked Stage-1 settings live in [config/manuscript_ml.yaml](../config/manuscript_ml.yaml) (`SHA-256 39aef823...`); Stage-2 empirical-pathology settings (`S18`–`S21b`) live in [config/manuscript_ml_stage2.yaml](../config/manuscript_ml_stage2.yaml). Every runner records `run_provenance_<stage>.json`.

## Current Status

- **Stage 1 (completed 28 Nov 2026):** Locked `N = 92` (`88` paired, `4` single-sample, `180` samples) cohort evaluation (`Results_manuscript_ml/cohort_primary_bootstrap/`, `cohort_sensitivity/`) and 17-scenario confirmatory calibration (`R = 1,000, B = 2,000, n_test = 25,000`, `validation_merged/`) are finished and untouched.
- **Track 1 (completed 25 Dec 2026):** Outcome-free pre-analytical diagnostics (`scripts/analyze_paired_glycerol_diagnostics.py` -> `Results_manuscript_ml/glycerol_diagnostics/`), Axiomatic Design matrices (`ml_paper/artifacts/axiomatic_design/`), and local `S18`–`S21b` development calibration (`R = 256, B = 250`, `validation_stage2_dev/`) are complete.
- **Pending:** Confirmatory `R = 1,000` Roihu run for `S18`–`S21b` (see [slurm_jobs/runbook_hpc.md](../slurm_jobs/runbook_hpc.md)) and optional Track-2 clinical-outcome tasks (see [ml_paper/tasks.md](../ml_paper/tasks.md)).
- **Recorded limits:** Clinical lipid/platelet units, assay type, fasting, draw timing, `FP`/`SS` hardware settings, `1721 cm^-1` origin, `block 200--250` sex skew cause, and independently repeated `A`/`B` stages remain `unverified`.

## Local CLI Commands

### 1. Readiness Check (Outcome-Free)

```powershell
uv run python manuscript_ml/audit_readiness.py --output-dir Results_manuscript_ml/readiness_review
```

Rebuild Schema v5 stores first if store checks fail: `uv run python scripts/manage_data_store.py prepare --force`.

### 2. Outcome-Free Glycerol and Batch Diagnostics

```powershell
uv run python scripts/analyze_paired_glycerol_diagnostics.py
```

Reads only allowlisted non-outcome linkage and demographic columns and writes aggregate-only summaries to `Results_manuscript_ml/glycerol_diagnostics/`.

### 3. Simulation and Coverage Calibration

Quick development smoke check (does not establish coverage):

```powershell
uv run python manuscript_ml/run_simulation_calibration.py --quick --output-dir Results_manuscript_ml/synthetic_smoke
```

Stage-2 local development calibration (`S18`–`S21b`, `R = 256, B = 250`, compact grid):

```powershell
uv run python manuscript_ml/run_simulation_calibration.py --config config/manuscript_ml_stage2.yaml --calibrate-all-scenarios --scenario-reps 256 --calibration-reps 256 --bootstraps 250 --participants 92 --n-test-participants 25000 --interval-method studentized_t --seed-set development --no-gpu --n-jobs -1 --resume --output-dir Results_manuscript_ml/validation_stage2_dev
```

Confirmatory `R = 1,000, B = 2,000` (`--cohort-grid --seed-set validation`) runs on CSC Roihu via [slurm_jobs/runbook_hpc.md](../slurm_jobs/runbook_hpc.md). Multi-replicate calibration defaults to parallel CPU LAPACK (`--no-gpu`, 1 BLAS thread per worker) with exact fp64 math.

### 4. Stage-1 Cohort Evaluation (Locked — Requires `--approve-cohort-evaluation`)

```powershell
uv run python manuscript_ml/run_primary_evaluation.py --cohort --approve-cohort-evaluation --bootstraps 0 --output-dir Results_manuscript_ml/cohort_primary_point
uv run python manuscript_ml/run_primary_evaluation.py --cohort --approve-cohort-evaluation --bootstraps 2000 --output-dir Results_manuscript_ml/cohort_primary_bootstrap
uv run python manuscript_ml/run_sensitivity_and_secondary.py --cohort --approve-cohort-evaluation --bootstraps 2000 --output-dir Results_manuscript_ml/cohort_sensitivity
```

Keep participant-level CSVs (`nested_held_out_predictions.csv`) and identifiers local.

### 5. Manuscript Figures, Tables, and PDFs

```powershell
.venv\Scripts\python.exe ml_paper\artifacts\build_results.py
Set-Location ml_paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex
```

`build_results.py` runs `build_figures.py`, verifies saved predictions and bootstrap bounds, writes `ml_paper/artifacts/results_audit.json` and `figure_manifest.json`, and updates inline tables in `main.tex` and `supplementary.tex` without fitting models. Standalone fragment generation (`manuscript_ml/build_manuscript_artifacts.py`) refuses non-cohort outputs unless `--allow-synthetic-preview` is passed.
