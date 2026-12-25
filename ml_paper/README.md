# ML Paper Authoring Directory (`ml_paper/`)

This directory holds the Track-1 manuscript ([main.tex](main.tex)), supplement ([supplementary.tex](supplementary.tex)), bibliography ([references.bib](references.bib)), deterministic figure and table builders ([artifacts/](artifacts/)), and source-linked cohort documentation ([cohort_and_acquisition_description.md](cohort_and_acquisition_description.md)).

- Active research design: [docs/research_design.md](../docs/research_design.md)
- Local CLI runbook: [manuscript_ml/runbook.md](../manuscript_ml/runbook.md)
- Cluster HPC checkbox runbook: [slurm_jobs/runbook_hpc.md](../slurm_jobs/runbook_hpc.md)
- Open unimplemented plan & tasks: [plan.md](plan.md), [tasks.md](tasks.md)

## Rebuild Commands

Run from the repository root:

```powershell
.venv\Scripts\python.exe ml_paper\artifacts\build_results.py
Set-Location ml_paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex
```

To rebuild figures alone:

```powershell
.venv\Scripts\python.exe ml_paper\artifacts\build_figures.py
```

`build_results.py` checks seven saved model MSE/MAE summaries against `nested_held_out_predictions.csv`, reconstructs the three bootstrap ranges, verifies merged Stage-1 reports and Track-1 summaries, updates inline aggregate tables (`Tab. 3`, `Tab. S1`–`S24`), calls `build_figures.py` (28 PDFs total, including `architecture_overview.pdf` compiled from `figures/architecture_overview.tex` and `s18_s21_diagnostics.pdf`), and writes input fingerprints to [results_audit.json](artifacts/results_audit.json) and [figure_manifest.json](artifacts/figure_manifest.json). It fits no models and exports no participant rows.

## Artifact Map

| Manuscript Element | Source Script / Config | Saved Artifact |
|---|---|---|
| Section 2.1 (Eligibility & linkage) | [audit_readiness.py](../manuscript_ml/audit_readiness.py), [run_primary_evaluation.py](../manuscript_ml/run_primary_evaluation.py) | `Results_manuscript_ml/readiness_review/`, `eligibility_and_split_manifest.json` |
| Section 2.4 / 3.2 / 3.4 / 3.5 / 3.7 & `Tab. S20`–`S23` | [analyze_paired_glycerol_diagnostics.py](../scripts/analyze_paired_glycerol_diagnostics.py) | `Results_manuscript_ml/glycerol_diagnostics/*.{json,csv}` |
| Section 3.8 & `Tab. S1`–`S3`, `S18`–`S19` (`S01`–`S17` + MDE) | [run_simulation_calibration.py](../manuscript_ml/run_simulation_calibration.py), [config/manuscript_ml.yaml](../config/manuscript_ml.yaml) | `Results_manuscript_ml/validation_merged/*.csv` |
| Section 3.8 & `Tab. S24` (`S18`–`S21b` dev; Roihu `R=1,000` pending) | [run_simulation_calibration.py](../manuscript_ml/run_simulation_calibration.py), [config/manuscript_ml_stage2.yaml](../config/manuscript_ml_stage2.yaml) | `Results_manuscript_ml/validation_stage2_dev/*.csv`, `slurm_jobs/05_stage2_*` |
| Section 3.3–3.6 & `Tab. 3`, `Tab. S4`–`S17` | [run_primary_evaluation.py](../manuscript_ml/run_primary_evaluation.py), [run_sensitivity_and_secondary.py](../manuscript_ml/run_sensitivity_and_secondary.py) | `Results_manuscript_ml/cohort_primary_bootstrap/`, `cohort_sensitivity/` |
| Architecture figure & plots (28 PDFs) | [build_figures.py](artifacts/build_figures.py), [architecture_overview.tex](figures/architecture_overview.tex) | `ml_paper/figures/*.pdf`, [figure_manifest.json](artifacts/figure_manifest.json) |

## Governance and Current Status (25 December 2026)

- **Locked Stage-1 primary result:** `config/manuscript_ml.yaml` (`SHA-256 39aef823...`) and `src/raman_bands.py` remain untouched. Paired representation MSE is `1.0509` vs `0.9699` covariates (`+8.35%`, $\widehat{\Delta} = -0.0810$, range `[-0.4944, 0.0025]`); `15/17` primary and `17/17` comparator coverage checks pass (`0` dataset failures). Cohort ranges stay descriptive.
- **Track-1 additions:** Deterministic outcome-free glycerol, `FP`/`SS`, `block 200--250`, and `1721 cm^-1` run diagnostics; `S18`–`S21b` pre-analytical artifact simulations (`R = 256, B = 250`); unified single approach figure (`architecture_overview.pdf`), `s18_s21_diagnostics.pdf`, and matrix-recolored plots via local `GLYCEROL_BAND_META`; updated `Tab. S20`–`S24`. (Archived design-matrix JSONs remain locally in [artifacts/axiomatic_design/](artifacts/axiomatic_design/).)
- **Authorship & declarations:** 7 authors (`Emanuele Nardone, Nikita Belko, Hanna Maltanava, Olga Neustroeva, Agnieszka Słowik, Tarja Malm, Polina Kuzhir`) with `Declarations` in `main.tex` and 15-author `nardone2026companion` in `references.bib`.
- **Open items (tracked in [plan.md](plan.md) and [tasks.md](tasks.md)):** CSC Roihu `R = 1,000` run for `S18`–`S21b`, final target journal choice, public code repository URL, optional Track-2 clinical runs (`T10`–`T14`), and `unverified` source metadata (`FP`/`SS` hardware settings, `1721 cm^-1` origin, `block 200--250` sex skew cause, independently repeated `A`/`B` stages, `UFC8010` rinsing/blanks, cohort NTA counts, Hg-free C–H glycerol reference, clinical lipid/platelet units, assay, fasting, and timing).
- Detailed verification history (10 Nov, 28 Nov, 24 Dec, 25 Dec 2026) is recorded in [AGENT_LEARNINGS.md](../AGENT_LEARNINGS.md).
