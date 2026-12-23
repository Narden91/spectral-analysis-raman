# ML Paper Authoring Directory (`ml_paper/`)

This directory contains the completed results manuscript, source-linked cohort and experimental descriptions extracted from [spectra_manuscript/archive/original_submission/main.tex](../spectra_manuscript/archive/original_submission/main.tex), and reconciled methodological specifications from [docs/research_design.md](../docs/research_design.md) and [data/clinical_master_notes.md](../data/clinical_master_notes.md).

## Contents

1. [cohort_and_acquisition_description.md](cohort_and_acquisition_description.md):
   - Extracted wet-lab, instrument, preprocessing, and cohort parameters from [spectra_manuscript/archive/original_submission/main.tex](../spectra_manuscript/archive/original_submission/main.tex).
   - Explicit reconciliation of discrepancies between the earlier manuscript text and the verified standalone clinical master ([data/clinical_master.csv](../data/clinical_master.csv)).
2. [main.tex](main.tex):
   - LaTeX results manuscript structured for biomedical data science / computational biology venues (*IEEE Journal of Biomedical and Health Informatics* or *PLOS Computational Biology*).
   - Includes the cohort description, frozen preprocessing and 21-band window tables, paired representation equations, participant-level evaluation, and populated aggregate result tables. The retrospective study does not establish incremental LDL-C prediction; two primary coverage gates fail.
3. [references.bib](references.bib):
   - Consolidated BibTeX database combining the experimental/clinical citations from `spectra_manuscript` with the primary methodological and lipid-prediction citations from `docs/research_design.md`.

## Mapping `manuscript_ml/` Outputs to Manuscript Sections

| Manuscript Element | Source Script in `manuscript_ml/` | Output Artifact |
|---|---|---|
| Section 2.1 (Cohort Eligibility & Linkage) | [audit_readiness.py](../manuscript_ml/audit_readiness.py), [run_primary_evaluation.py](../manuscript_ml/run_primary_evaluation.py) | `readiness_manifest.json`, `eligibility_and_split_manifest.json` |
| Section 3.1 / scenario & calibration tables (Synthetic Calibration, Stress Regimes & MDE Curve) | [run_simulation_calibration.py](../manuscript_ml/run_simulation_calibration.py) | `simulation_scenarios_summary.csv`, `simulation_calibration_report.csv`, `simulation_mde_curve.csv` |
| Section 3.2 / prediction table (Primary Held-Out LDL-C Comparison) | [run_primary_evaluation.py](../manuscript_ml/run_primary_evaluation.py) | `comparator_errors_and_differences.csv`, `fold_selected_settings.csv`, `eligibility_and_split_manifest.json`, `bootstrap_draws.npz` |
| Section 3.3 (Repeatability $\mathrm{ICC}(A,1)$, Discriminability, Subspace Stability & Spectral Weights) | [run_primary_evaluation.py](../manuscript_ml/run_primary_evaluation.py) | `baseline_repeatability_report.csv`, `subspace_principal_angles.csv`, `fold_spectral_weights.csv` |
| Section 3.4 (Sensitivity Analyses, Secondary Lipid/Platelet Endpoints & Continuous Anchor Associations) | [run_sensitivity_and_secondary.py](../manuscript_ml/run_sensitivity_and_secondary.py) | `covariate_and_subset_sensitivity.csv`, `outer_partition_seed_sensitivity.csv`, `secondary_endpoints_summary.csv`, `anchor_associations_continuous.csv` |
| Section 4 (Discussion and Limitations) | [audit_readiness.py](../manuscript_ml/audit_readiness.py) | `limitations_table.csv` |
| Deterministic LaTeX Tables & Diagnostic Figures | [build_manuscript_artifacts.py](../manuscript_ml/build_manuscript_artifacts.py) | `tables/*.tex`, `figures/*.png`, `artifact_build_manifest.json` |


## Computational Notes

- Code lives in the [src/analysis/paired_lipid/](../src/analysis/paired_lipid/) package; settings live in [config/manuscript_ml.yaml](../config/manuscript_ml.yaml). Every stage writes `run_provenance_<stage>.json` (config and hash, git commit and diff hash when dirty, package versions, locked 21-band registry, frozen spectral grid bounds, and data identity).
- The batched bootstrap engine matches a fully sequential refit to <= 1e-8 on CPU and on GPU with exact fp64 eigensolvers (including per-draw weighted out-of-fold loss-difference SDs used by `studentized_t`). Two engine bugs were fixed on 8 November 2026: the outer refit regularized with tr(W) instead of tr(T), and the default mixed-precision GPU eigensolver changed every bootstrap draw (up to 3e-2). Earlier bootstrap outputs are invalid.
- Calibration coverage is measured against the expected held-out risk difference, estimated by scoring each replicate's fitted outer-fold models on one independent synthetic test cohort (`n_test_participants = 25,000` in `config/manuscript_ml.yaml`). Earlier calibration reports used the mean of the point estimates as the target (bias identically 0) and are invalid. Only `--seed-set validation` gives a confirmatory gate result.
- Secondary endpoints use the primary population and outer folds; a missing endpoint value gets weight 0 in training and test. Continuous anchor summaries use 2,000 participant-level resamples, per-anchor covariate preprocessing, explicit `target_role` tags, and per-fold partial-correlation summaries.
- Experiment datasets are memoized per argument set by `resolve_experiment_dataset` in [manuscript_ml/__init__.py](../manuscript_ml/__init__.py), with read-only NumPy arrays and active-versus-disk store manifest-hash verification. The cohort path requires `--approve-cohort-evaluation` on every call. Use `clear_dataset_cache()` to force a reload.
- The validation campaign is complete as of 28 November 2026; 15/17 primary coverage checks and 17/17 comparator checks pass. On 20 November 2026 (RTX 5080 Laptop GPU, exact fp64), the updated CheFSI GPU engine ran 2,000 real-spectra dummy-outcome bootstrap draws in 10.19 s (2.83 GiB peak pool, max discrepancy 2.2e-14 vs sequential refits across 21 draws). Multi-replicate synthetic calibration auto-routes to parallel CPU LAPACK `dsyevr` (`8.66 s/rep` on 16 CPU cores for 2,000 draws on `compact_grid=False`) with atomic chunked checkpointing (`--resume`), `--cohort-grid`, `--n-test-participants`, `--interval-method`, `--run-mde-curve`, and `--scenarios` batching.
- On 20 November 2026, development diagnostics across the 10 legacy scenarios at `n=92` (`compact_grid=True`) identified right-tail undercoverage of the raw percentile bootstrap on `nonlinear_proxy_linear_covariates` (`85.4%`, driven by fourth-order skewness and mean--SD coupling) and conservative overcoverage on `ci_95_vs_comparator` (`100%`, ~`2.1x` SD ratio from $N_{\text{eff}} \approx n/2$ estimation-error doubling). The default uncertainty estimator was revised to the centered full-procedure studentized participant-multiplicity bootstrap-$t$ (`calibration.interval_method: studentized_t`, retaining raw percentile intervals alongside it), the synthetic suite was expanded to 17 scenarios (10 core/legacy plus 7 stress regimes) with a pre-specified MDE signal grid (`[0.0, 0.25, 0.5, 0.75, 1.0]`), and `calibration.n_test_participants` was unified at `25,000`. The completed 1,000-repetition cohort-grid validation results supersede development evidence for coverage assessment; two primary checks fail the declared gate. See [the design limitation](../docs/research_design.md#participant-divisions-and-uncertainty).
- The 21-band table reproduces the inclusive software-registry windows. Their earlier cohort use does not establish independent feature provenance. New data-derived bands would be a separate exploratory change.
- Readiness counts (`92/88/4/180`, exact clinical dictionary parity, Schema v5 store join) are verified by `audit_readiness.py` without evaluating clinical outcomes; `build_manuscript_artifacts.py` refuses to populate cohort tables from non-cohort runs unless `--allow-synthetic-preview` is passed.

## Targeted citation audit, 10 November 2026

Reconciled entries against the existing earlier-paper bibliography and the primary records below. Citation keys remain unchanged. This is a targeted metadata audit, not a systematic literature review or verification of every protocol detail.

| Key | Verified correction and source |
|---|---|
| `silveira2017` | Correct title and author list: [PubMed record](https://pubmed.ncbi.nlm.nih.gov/28271376/). |
| `bonizzi2025` | Correct title, first author Arianna Bonizzi, and volume 278: [author-deposited article](https://air.unimi.it/retrieve/ca92e45a-8f16-488e-a43d-a9c20e5c2c40/Exploring-breast-cancer-related-biochemical-changes-in-c_2025_Biosensors-and.pdf). |
| `deccwiek2025` | Restore the clinical genetics study in Scientific Reports, 15:31136: [publisher article](https://www.nature.com/articles/s41598-025-14789-0.pdf). It supplies parent-cohort context, not prior Raman findings. |
| `liu2025` | Restore the review in Biosensors and Bioelectronics, 270:116970: [publisher record](https://doi.org/10.1016/j.bios.2024.116970). |
| `koster2021` | Restore the title, authors and Nanoscale publication: [publisher record](https://doi.org/10.1039/D1NR03334D). |
| `lucien2023` | Restore MIBlood-EV in Journal of Extracellular Vesicles, 12:12385: [publisher record](https://doi.org/10.1002/jev2.12385). A reporting guideline does not establish retrospective protocol compliance. |
| `bracht2024` | Restore the SEC-column study in Extracellular Vesicles and Circulating Nucleic Acids, 5:497-508: [publisher article](https://www.oaepublish.com/articles/evcna.2024.34). |
| `gualerzi2019` | Restore author names from the earlier-paper bibliography; article identity checked against [publisher text](https://doi.org/10.1080/20013078.2019.1568780). |
| `koo2017erratum` | Correct the title to Erratum and remove attributed authors: [PubMed record lists no authors](https://pubmed.ncbi.nlm.nih.gov/29276468/). |

## Saved results review, 28 November 2026

The saved 28 November 2026 evaluation is complete: 92 participants (88 paired, four single-sample), 17 calibration scenarios with 1,000 repetitions and 2,000 bootstrap draws on the cohort grid, 51 scenario-performance rows, and five signal-grid settings. The paired model does not establish incremental LDL-C prediction: MSE is 1.0509 versus 0.9699 for covariates and 1.0070 for the inner-selected comparator. Primary difference is -0.0810 (8.35% increased error), with descriptive studentized range [-0.4944, 0.0025]; the comparator difference is -0.0439 with range [-0.1557, 0.1054]. Two primary calibration scenarios fail the declared gate (nonlinear proxy with linear adjustment; unequal A/B errors), each with coverage 0.935 and Wilson lower bound 0.918. All comparator gates pass and all dataset failure rates are zero. Cohort resampling ranges remain descriptive.

Paired spectral ICCs range from 0.509 to 0.861, versus full-prediction ICCs 0.888 to 0.973. Learned subspaces vary across folds; additional locked partitions reverse the estimated prediction difference twice. Small descriptive HDL-C and triglyceride gains do not replace the primary result. All anchor correlations change sign across folds. No particle-source or clinical-use claim is supported.

[main.pdf](main.pdf) contains the populated manuscript, seven figures, and complete aggregate reporting tables in the appendix. [manuscript_overview.md](manuscript_overview.md) records the interpretation and remaining measurement decisions. The protocol and runbook describe the pre-evaluation design; this dated result review supersedes their pending-evaluation status without changing the fixed analysis.

Rebuild from the repository root using the existing environment:

```powershell
.venv/Scripts/python.exe manuscript_ml/build_manuscript_artifacts.py --input-dir Results_manuscript_ml --calibration-dir Results_manuscript_ml/validation_merged --primary-dir Results_manuscript_ml/cohort_primary_bootstrap --sensitivity-dir Results_manuscript_ml/cohort_sensitivity --output-dir ml_paper/artifacts
.venv/Scripts/python.exe ml_paper/artifacts/build_results.py
Set-Location ml_paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The second command checks saved predictions locally, reconstructs the three bootstrap ranges, checks merged simulation reports, and updates the inline aggregate tables in [main.tex](main.tex) and [supplementary.tex](supplementary.tex). It also calls [build_figures.py](artifacts/build_figures.py) to render 24 single-panel PDF figures, which the manuscript groups with `subfigure`. It fits no models. The spectral figures read aggregate summaries written by [export_spectral_summaries.py](artifacts/export_spectral_summaries.py). [results_audit.json](artifacts/results_audit.json) and [figure_manifest.json](artifacts/figure_manifest.json) record input fingerprints. Patient-level predictions and identifiers stay in their original private result directories. Figures, CSVs, and PDFs are ignored by the existing repository rules and remain local artifacts; no publication or Git write was performed.

For a reporting-only rebuild, the second command and LaTeX compilation are sufficient. The first command is needed only when rebuilding the legacy fragments. To rebuild figures alone:

```powershell
.venv/Scripts/python.exe ml_paper/artifacts/build_figures.py
```

## Manuscript revision and integrity checks, 28 November 2026

The revision uses the existing evaluated results. The title now describes the comparison without implying demonstrated stability. The Introduction states two research questions in connected prose; Methods separate participant weighting, representation fitting, selection, uncertainty, and repeat agreement. Software identifiers and execution provenance are retained in the reproducibility appendix. The Discussion distinguishes known simulated-factor recovery from biological interpretation. The conclusion retains the unsuccessful primary comparison and descriptive uncertainty. No endpoint, cohort criterion, estimator, or analysis setting was changed.

The figure set contains primary model errors and contrast ranges, all-scenario coverage, simulated agreement/factor recovery/target differences, paired-model repeat agreement and scale, both sensitivity contrasts, signal-strength detection, and separate spectral-block coefficient profiles. The latter two figures are in the appendix. All 17 simulation scenarios are retained. Fold identifiers remain 0–4. Segment lengths between metrics do not represent uncertainty; simulation target error bars represent Monte Carlo estimation error; cohort ranges remain descriptive. FigureSpec is intended for structured diagrams and was not used to render these data plots.

The independent numerical review checked aggregate errors, percentages, partition signs, anchor summaries, principal angles, bootstrap endpoints, and computational settings against the saved sources. The current configuration fingerprint matches recorded execution provenance. Existing independent engineering checks provide implementation evidence; this revision does not repeat raw-data evaluation or numerical benchmarks. Reporting checks do not independently reconstruct the modified execution source tree.

All 19 bibliography entries were checked against primary journal, publisher, or author records. One author name was corrected: Zeyi Wang in [Bridgeford et al.](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1009279). Verified DOIs were added for [Friedewald et al.](https://academic.oup.com/clinchem/article-abstract/18/6/499/5676160), [Hurlbert](https://esajournals.onlinelibrary.wiley.com/doi/10.2307/1942661), and [Lazic](https://link.springer.com/article/10.1186/1471-2202-11-5). The MISEV2023 [correction](https://isevjournals.onlinelibrary.wiley.com/doi/10.1002/jev2.12451) adds a consortium member and does not change the cited guidance. IEEE full text was unavailable; the Green et al. metadata were checked against a coauthor's [Stanford record](https://cap.stanford.edu/profiles/frdActionServlet?choiceId=printerprofile&profileId=48173&profileversion=full). This is a reference-identity and targeted claim check, not complete full-text certification. Cross-validation references motivate the uncertainty problem; they do not validate this study's bootstrap procedure.

| Research failure-mode check | Evidence and limit |
|---|---|
| Implementation error | No new error identified in the checked settings and aggregate calculations. Independent numerical evidence remains in the dated engineering records; no new raw-data reproduction was performed. |
| Fabricated citation | No fabricated entry identified among 19 references; restricted publisher access limits complete full-text checking. |
| Invented result | Checked numerical claims agree with saved summaries and manifests. |
| Shortcut reliance | Nonlinear proxies and technical-error scenarios are reported; retrospective cohort adaptation remains a limitation. |
| Error described as discovery | No such claim identified; simulation recovery is explicitly distinguished from measured biological recovery. |
| Methods mismatch | Computational settings agree with saved provenance; laboratory and clinical metadata remain source-limited. |
| Fixed framing despite contrary evidence | The unsuccessful LDL-C result and all failed coverage checks remain visible; no favorable endpoint or partition replaces them. |

### Author decisions required before submission

- Choose a journal and apply its current template and submission requirements. The PDF is a general research preprint; it does not claim compliance with either candidate venue.
- Confirm lipid and platelet units, direct versus calculated LDL-C, fasting status, and collection timing relative to the spectral preparation.
- Identify which preparation and acquisition stages were repeated independently for samples A and B, and document acquisition sessions if available.
- Reconcile the four-person byline with the additional named contributors. No authors or contributions were added or removed by the revision.
- Supply the competing-interests declaration, public software release location, and clinical/spectral data-access conditions. These cannot be inferred from repository contents.

The failed primary coverage requirement is a reported scientific limitation, not a wording defect that can be removed. This draft must not be labeled fully verified or submission-ready until the source and author decisions above are resolved. Final author approval and venue-specific preparation remain separate from this local revision.

### Completed revision checks

- The reporting builder verified seven saved model MSE/MAE summaries, reconstructed three bootstrap ranges, and checked all merged simulation summaries. No models were fitted.
- A repeated figure build produced 21 byte-identical PDF/SVG/PNG exports from nine unchanged source fingerprints. Export timestamps and SVG element identifiers are fixed for reproducibility with the installed rendering environment.
- All 19 citation keys and 24 cross-reference targets resolve. Displayed equations match the original source exactly. Caption sign conventions were checked against the baseline-minus-model definition; apply this check whenever a contrast label changes.
- Repository wording checks and `ruff check` passed for both reporting builders. The section-statistics check reports a 134-word abstract under the assumed 250-word cap. Its conference-list/roadmap and conclusion-length flags were reviewed; these do not require adding repetitive text to this journal-style draft.
- `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` produced the 38-page PDF without overfull boxes, unresolved references, or table-splitting errors. Small underfull spacing notices remain; rendered figures and representative table pages were inspected. Line numbering applies to the main text, and dense appendix tables begin only when enough vertical space remains.
- The numerical reconstruction record and figure manifest reflect the revised sources. Results checks establish internal reporting consistency, not independent raw-data reproduction or confirmed assay metadata.
