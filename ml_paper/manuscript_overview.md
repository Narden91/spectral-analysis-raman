# Manuscript Overview: Paired Raman Representations for Circulating Lipid Prediction in Ischemic Stroke

**Draft manuscript:** [main.tex](main.tex) ([supplementary.tex](supplementary.tex))  
**Active research design:** [docs/research_design.md](../docs/research_design.md)  
**Experiment runbook:** [manuscript_ml/runbook.md](../manuscript_ml/runbook.md)  
**Target venue candidates (Track 1):** *Analytical Chemistry* / *Analytica Chimica Acta* / *Chemometrics and Intelligent Laboratory Systems* (Track-2 candidates: *IEEE Journal of Biomedical and Health Informatics* / *PLOS Computational Biology*)  
**Status (25 December 2026):** Locked Stage-1 simulation validation and cohort evaluation (`config/manuscript_ml.yaml`, `SHA-256 39aef823...`) remain untouched as primary (`+8.35%` LDL-C MSE; `15/17` primary and `17/17` comparator coverage criteria met). Track-1 outcome-free diagnostics (`Results_manuscript_ml/glycerol_diagnostics/`), Axiomatic Design coupling analysis (`ml_paper/artifacts/axiomatic_design/`), `S18`–`S21b` development runs (`R=256, B=250`), updated figures (including `architecture_overview.pdf`), and `supplementary.pdf` (`Tab. S20`–`S25`) are compiled.

**Revision status (25 December 2026):** The manuscript reframes the negative Stage-1 LDL-C result around the repeatability--closure--batch trap, formal Axiomatic Design decoupling, biological repeatability rescue on stored `area_summary_bc` spectra, and `S18`–`S21b` empirical-pathology modeling. Declarations and `nardone2026companion` (15 authors) are reconciled; unresolved `T02`–`T03` operator, wet-lab, and clinical records stay explicitly labeled `unverified`, `R=1,000` confirmatory runs for `S18`–`S21b` remain pending CSC Roihu execution, and Track-2 clinical-outcome sensitivity runs (`T10`–`T14`) remain unexecuted. See [README.md](README.md).

---

## 1. Goal of the Manuscript

The manuscript tests one primary research question:

> **Can a low-dimensional linear Raman representation learned from paired technical samples improve held-out LDL-C prediction for unseen eligible acute ischemic stroke participants compared with a locked clinical/technical covariate model and established spectral methods?**

### Intended Contribution and Scope

- **Biological target:** Information in the retained, normalized Raman spectral shape of size-exclusion-chromatography (SEC) plasma extracellular-vesicle (EV)-enriched fractions that predicts a recorded circulating lipid measurement (LDL-C).
- **Computational target:** A leak-free, repeat-aware evaluation of predictive improvement and technical-repeat agreement that prevents pseudoreplication and separates spectral repeatability from shared clinical covariates.
- **Methodological boundary:** The paired generalized eigensolver adapts the established signal-to-noise / noise-fraction family. The first contribution is a rigorous repeat-aware evaluation in this preparation and cohort; a separate methodological claim requires demonstrating a reproducible advantage over established spectral comparators selected strictly inside training folds.
- **What the study cannot claim:** Predictions reflect relative normalized spectral shape under this protocol. Even a positive predictive result cannot identify contributing particle classes (EVs vs co-isolated lipoproteins or residual platelet material), quantify absolute lipid or EV concentration, establish brain origin, prove conditional independence failure, or claim clinical diagnostic utility.

---

## 2. Cohort, Data Hierarchy, and Locked Preprocessing

### Cohort and Verified Linkage

- **Source study:** Prospective IBioStroke acute ischemic stroke cohort ("Comprehensive Stroke Center", University Hospital in Krakow; ethical approval no. `1072.6120.118.2020`).
- **Eligibility check (verified 9 and 20 November 2026):** Of `97` stroke participants with raw spectral folders, `5` are excluded for `SEX_FOLDER_CONFLICT` (never silently relinked), leaving `92` identity-verified stroke participants (`88` with two eligible technical samples and `4` with one = `180` eligible technical samples; two participants lost one sample because pixel QC rejected two of three C–H maps).
- **Controls:** Excluded from the primary model (`50` controls lack recorded clinical lipid panels and have only one technical sample per participant).
- **Repeat meaning & pre-analytical structure:** Investigator confirmation identifies paired technical samples (`A` and `B`) as technical replicates from a single blood collection, not longitudinal visits (exact wet-lab stages independently repeated remain `unverified`). Track-1 outcome-free diagnostics show median unsubtracted glycerol shares of `92.66%` (FP) and `88.92%` (C–H), bimodal acquisition modes (`73` `FP` vs `107` `SS`, `2.10x` glycerol shift, `1` mixed `SS->FP` pair), `84/88` consecutive sample pairs, sex-skewed `block 200--250` (`41` samples, `85.37%` `SS`, `sex_female r = -0.5207`), and `1721 cm^-1` contiguous runs (`42/180` samples, `23/92` participants, `z = -4.630, p = 3.66e-6`, `ICC = 0.946` raw).

### Four-Level Measurement Hierarchy and Locked Spectral Grids

Measurements preserve the hierarchy `participant -> technical sample (A, B) -> map (2–3 maps) -> retained pixel`, aggregated by median across retained pixels within each map and then median across eligible maps per block (requiring at least two retained maps per block; three-map-complete is evaluated as a sensitivity subset):

| Spectral block | Locked grid (`1 cm⁻¹` step) | Channels | Baseline / smoothing | Block normalization |
|---|---|---:|---|---|
| Fingerprint (`1300`) | `734–1788 cm⁻¹` | `1,055` | arPLS ($\lambda = 10^6$), Savitzky–Golay (order 2, 7 ch) | Standard Normal Variate (SNV) |
| C–H stretching (`2850`) | `2451–3197 cm⁻¹` | `747` | arPLS ($\lambda = 10^6$), Savitzky–Golay (order 2, 9 ch) | Trapezoidal area |

Pixel-level screening enforces minimum SD `1.0`, saturation ceiling `65,000`, spatial-neighbor cosmic-ray repair ($z > 8$), SNR $\ge 5$, and at least `4` retained pixels per map.

---

## 3. How It Has Been Done (Methodology and Software Sequence)

### Primary Outcome Contrast and Model Family

The primary contrast is the participant-weighted difference in held-out LDL-C squared error between the locked covariate-only ridge baseline and the paired representation plus covariates:

$$
\widehat{\Delta} = \sum_{i=1}^{n} \tilde{\mu}_i \left[(y_i - \widehat{y}_{C,i})^2 - (y_i - \widehat{y}_{C+Z,i})^2\right]
$$

Positive values favor adding spectra. All models share identical participant folds, equal participant population weights $w_{is} = \mu_i / (N_{\text{eff}} m_i)$, and training-only preprocessing (median imputation, missingness indicators, constant-column screening, standardization, and MFA block scaling by $1/\sqrt{\lambda_1^{(b)}}$):

1. **`covariate_ridge` (primary baseline):** Ridge regression on locked clinical/technical covariates (`age_years`, `sex_female`, `statin`, and participant-mean parsed `sample_label_trend` as a declared nuisance proxy). In the locked Stage-1 evaluation, `FP` (`73` samples, median glycerol $\alpha = 0.5842$) and `SS` (`107` samples, median $\alpha = 1.2256$, `2.10x` glycerol shift; `52 SS->SS`, `35 FP->FP`, `1` mixed `SS->FP` pair) were pooled; Track-1 diagnostics isolate and quantify this `2.10x` shift and mixed-pair effect without modifying Stage-1 inputs.
2. **`fixed_band_ridge` (comparator):** Covariates plus mean intensities across `21` locked Raman band windows.
3. **`pca_ridge` (comparator):** Covariates plus top $k \in \{5, 10, 15\}$ weighted MFA-PCA coordinates without pair-disagreement weighting.
4. **`pls_regression` (comparator):** Multiplicity-weighted NIPALS PLS regression ($1\text{--}5$ components) directly on standardized covariates and participant-average block-scaled spectra.
5. **`paired_linear_ridge` (proposed primary spectral procedure):** Uses paired training participants to form uncentered within-pair disagreement $W$ (penalizing both random disagreement and systematic $A/B$ shifts) and between-participant covariance $T$, solves $T v_j = \rho_j (W + \lambda \tau I_k) v_j$ ($\tau = \operatorname{tr}(T)/k$, $\lambda \in \{0.001, 0.01, 0.1, 1, 10\}$), retains $r \in \{1, 2, 3\}$ directions, and fits downstream ridge ($\alpha \in \{10^{-3}, \dots, 10^3\}$).
6. **`strongest_comparator`:** Within each outer fold, selects whichever established comparator (`fixed_band_ridge`, `pca_ridge`, or `pls_regression`) achieved the lowest inner validation MSE, refits it on the outer training fold, and compares its outer errors directly against `paired_linear_ridge`.
7. **`band_paired_ridge` (secondary ablation):** Applies the paired eigensolver to standardized 21-band features, reusing the selected $(\lambda, r, \alpha)$ without extra outer selection.

### Validation, Uncertainty, Repeatability, and Sensitivity

- **Nested participant splits:** Locked `5`-fold outer / `3`-fold inner cross-validation stratified by pair availability (`primary_seed = 42`, deterministic tie-breaking favoring smaller $r$, smaller $k$, larger $\lambda$, larger $\alpha$). All samples and maps of a participant stay in the same fold.
- **Uncertainty intervals:** Centered full-procedure studentized participant-multiplicity bootstrap-$t$ (`2,000` complete refits keeping original fold memberships fixed, carrying multiplicity through preprocessing, moments, inner selection, and outer scoring, with raw percentile limits and Maritz–Jarrett bound Monte Carlo SEs recorded alongside). If any resample fails to yield the locked contrast or has degenerate dispersion ($\hat{s} \le 10^{-12}$), the dataset interval is marked failed rather than dropping draws.
- **Repeatability and subspace stability:** Computed strictly within each outer fold (never pooled across folds) for both full predictions and isolated spectral contributions $s_{is} = \widehat{\beta}_Z^\top \tilde{z}_{is}$: two-way mixed-effects single-measure absolute-agreement $\mathrm{ICC}(A,1)$, ANOVA mean squares, $\mathrm{SD}(s)$, spectral variance share, paired RMSD, Bridgeford discriminability, bidirectional global and local top-1 retrieval, metric-orthonormal fold principal angles ($\theta_1\text{--}\theta_3$), and 1,802-channel effective spectral weights.
- **Sensitivity and secondary analyses:** Five covariate presets (`primary`, `no_label_trend`, `quadratic_label_trend`, `quadratic_age_and_label`, `pre_event_risk_factors`), four subset modes (`all_eligible`, `paired_only`, `single_sample`, `three_map_complete`), three additional outer partition seeds (`101, 202, 303`), three secondary outcomes (`hdl_mmol_l`, `triglycerides_mmol_l`, `plt_10e9_l`, each re-tuned inside inner CV with zero weight on missing outcomes), and continuous exploratory anchor partial correlations (`2,000` resamples, no categorical source assignments).

### Reproducible Software Implementation

- **Core math package:** [src/analysis/paired_lipid/](../src/analysis/paired_lipid/) implements both an independent sequential primal reference engine and an exact-fp64 vectorized CPU/GPU batched Schur engine (`_backend.py`, `_gram_cache.py`, `_eigensolvers.py`, `_batched_models.py`, `batched.py`, `models.py`, `nested_cv.py`, `metrics.py`, `synthetic.py`, `calibration.py`, `cohort.py`). In Track 1, `synthetic.py` adds opt-in `S18`–`S21b` empirical-pathology flags while leaving `S01`–`S17` bit-identical (`0.0` max diff).
- **Locked settings and staged runners:** [config/manuscript_ml.yaml](../config/manuscript_ml.yaml) locks all Stage-1 grids, seeds, readiness counts, and `17` simulated scenarios; [config/manuscript_ml_stage2.yaml](../config/manuscript_ml_stage2.yaml) defines the seven `S18`–`S21b` empirical-pathology scenarios. Staged CLIs in [manuscript_ml/](../manuscript_ml/) run readiness checking (`audit_readiness.py`), simulation and calibration (`run_simulation_calibration.py`), primary evaluation (`run_primary_evaluation.py`), sensitivity/secondary/anchor analyses (`run_sensitivity_and_secondary.py`), end-to-end execution (`run_all.py`), and deterministic LaTeX table/figure generation (`build_manuscript_artifacts.py`).
- **Track-1 diagnostics, Axiomatic Design, and figures:** [scripts/analyze_paired_glycerol_diagnostics.py](../scripts/analyze_paired_glycerol_diagnostics.py) exports aggregate outcome-free diagnostics to `Results_manuscript_ml/glycerol_diagnostics/`; [ml_paper/artifacts/axiomatic_design/](artifacts/axiomatic_design/) stores the `dm_analyze.py` Stage-1 `COUPLED` and Stage-2 `DECOUPLED` models (`dm_results.json`); [ml_paper/artifacts/build_figures.py](artifacts/build_figures.py) renders 27 matplotlib PDFs plus verifies `architecture_overview.pdf` (28 total PDFs); [ml_paper/artifacts/build_results.py](artifacts/build_results.py) updates Stage-1 tables and Track-1 `Tab. S20`–`S25` in [supplementary.tex](supplementary.tex).
- **Governance guards:** Every stage records `run_provenance_<stage>.json` (config hash, git commit/diff hash, package versions, band registry, store manifest). Real-cohort stages fail closed without `--approve-cohort-evaluation` and verified readiness counts; `scripts/analyze_paired_glycerol_diagnostics.py` enforces an explicit non-outcome column allowlist; the artifact builder refuses non-cohort outputs unless `--allow-synthetic-preview` is passed.

---

## 4. Completed Study Results (Stage 1 + Track 1 Diagnostics)

The locked Stage-1 evaluation (`Results_manuscript_ml/cohort_primary_bootstrap/`, `validation_merged/`) is intact: 92 participants (88 paired, four single-sample), 17 calibration scenarios with 1,000 repetitions and 2,000 bootstrap draws on the cohort grid, 51 scenario-performance rows, and five signal-grid settings. The paired model does not establish incremental LDL-C prediction: MSE is 1.0509 versus 0.9699 for covariates and 1.0070 for the inner-selected comparator. Primary difference is -0.0810 (8.35% increased error), with descriptive studentized range [-0.4944, 0.0025]; the comparator difference is -0.0439 with range [-0.1557, 0.1054]. Two primary calibration scenarios fail the declared criterion (nonlinear proxy with linear adjustment; unequal A/B errors), each with coverage 0.935 and Wilson lower bound 0.918. All comparator criteria pass and all dataset failure rates are zero. Cohort resampling ranges remain descriptive.

Paired spectral ICCs range from 0.509 to 0.861, versus full-prediction ICCs 0.888 to 0.973. Learned subspaces vary across folds; additional locked partitions reverse the estimated prediction difference twice. Small descriptive HDL-C and triglyceride gains do not replace the primary result and remain unadjusted for `FP`/`SS` shifts, `block 200--250` sex skew, or nonlinear covariate proxies. All anchor correlations change sign across folds. No particle-source or clinical-use claim is supported.

Track-1 outcome-free diagnostics explain all five outer folds (`Results_manuscript_ml/glycerol_diagnostics/`): Folds 0, 1, and 3 lock onto the `1721 cm^-1` contiguous-run batch artifact (`|cos| = 0.742, 0.908, 0.765`, participant runs `z = -4.630, p = 3.66e-6`, `ICC = 0.946` raw), while Folds 2 and 4 lock onto the glycerol-dilution closure dipole (`|cos| = 0.991, 0.927`, C--H `R^2 = 0.996`). Fixed-band ridge (`0.9452` MSE, `slope = -4.510`) suffered joint-$\alpha$ mean shrinkage (`alpha = 1000` in 4/5 folds), while unpenalized retrieval on the 10 glycerol/phosphate windows plus `1721` alone (`top1 = 0.153`) outperformed all 21 windows (`0.148`). Pre-SNV glycerol subtraction (`R_lab_QE`, `358 ch`) rescues `SS->SS` repeatability (`PC1 ICC 0.327 -> 0.538`, `trW/trT 1.070 -> 0.722`) and `FP->FP` (`0.772 -> 0.861`), `5x5` hotspot weighting raises `1658 SNR > 5` from `69.4%` to `89.4%`, and clean `1299/1658` reaches `ICC = 0.685` in Hi-Bio pairs. Formal Axiomatic Design classifies Stage 1 as `COUPLED` (`2` blocks, `3` break edges, weight `8.0`) and Stage 2 as `DECOUPLED` (`0` blocks, `0` edges). Development runs of `S18`–`S21b` (`R=256, B=250`, `validation_stage2_dev/`) reproduce closure/batch collapse and decoupled recovery with `0.0` interval failures (`R=1,000` Roihu scripts prepared under `slurm_jobs/05_stage2_*`).

The [aggregate record](artifacts/results_audit.json) logs checks of seven model MSE/MAE summaries, three reconstructed bootstrap ranges, merged-report equality against selected scenario sources, and all Track-1 summary figures (`Tab. S20`–`S25`). It exports no participant rows. Run provenance records modified worktrees; the source checkout and laboratory assays were not independently reconstructed.

Unresolved `T02`–`T03` items (clinical units, direct vs calculated LDL-C, fasting and collection timing, statin reference time, independently repeated stages, `FP`/`SS` hardware settings, `1721` origin, `block 200--250` sex skew cause, `UFC8010` pre-rinsing/blanks, NTA counts, and Hg-free C--H glycerol reference) stay explicitly labeled `unverified`. Track-2 clinical-outcome Stage-2 evaluation (`T10`–`T14`) remains unexecuted pending separate approval.

---

## 5. Decision Criteria and Key Limitations

### Interpretation Rules for the Completed Evaluation

- **Supported primary improvement:** Requires a positive $\widehat{\Delta}$ and a calibrated 95% interval excluding zero. An interval spanning zero is inconclusive, not proof of absence or equivalence.
- **Methodological advantage claim:** Additionally requires a reproducible advantage over `strongest_comparator` selected strictly inside inner validation. If a simpler baseline performs comparably, retain the simpler method and withdraw any new-method claim.
- **No outcome switching:** If LDL-C prediction is unsupported or inconclusive, report the result and limitations as locked without changing outcomes, preprocessing, or cohort definitions to rescue the claim.

### Structural Study Limitations

1. **Retrospective design:** Earlier exploratory analyses preceded this locked protocol; nested CV controls internal model-selection bias but cannot erase prior researcher familiarity with the cohort.
2. **Normalized shape vs mass/concentration:** SNV and area normalization remove absolute intensity scale.
3. **Co-isolation (MISEV2023):** SEC isolates lipoproteins and plasma proteins alongside EVs; clinical platelet count does not measure residual platelet material in the fraction.
4. **Shared artefacts and transportability:** Repeatability measures only independently repeated stages; random participant splits provide internal validation only, not new-session or external-center generalization.
5. **Sample size (`N = 92`) and laboratory metadata:** Modest participant count limits detection of small predictive gains, and unrecorded fasting/assay timing or calculated LDL-C formulas restrict biological attribution.

---

## 6. Key Files Map

| File / directory | Role |
|---|---|
| [docs/research_design.md](../docs/research_design.md) | Locked scientific design, equations, acceptance criteria, literature review, and Track-1 status note |
| [ml_paper/main.tex](main.tex) & [ml_paper/supplementary.tex](supplementary.tex) | Manuscript and Supplement LaTeX sources (`Tab. S1`–`S25`, `architecture_overview.pdf`, Track-1 figures) |
| [ml_paper/cohort_and_acquisition_description.md](cohort_and_acquisition_description.md) | Reconciled wet-lab, instrument, preprocessing, 21-window status, and cohort metadata |
| [config/manuscript_ml.yaml](../config/manuscript_ml.yaml) & [config/manuscript_ml_stage2.yaml](../config/manuscript_ml_stage2.yaml) | Locked Stage-1 grids/scenarios (`39aef823`) and Stage-2 `S18`–`S21b` empirical-pathology scenarios |
| [scripts/analyze_paired_glycerol_diagnostics.py](../scripts/analyze_paired_glycerol_diagnostics.py) | Deterministic outcome-free diagnostics (`Results_manuscript_ml/glycerol_diagnostics/`) |
| [ml_paper/artifacts/axiomatic_design/](artifacts/axiomatic_design/) | Verified Stage-1 `COUPLED` and Stage-2 `DECOUPLED` Axiomatic Design JSONs (`dm_results.json`) |
| [manuscript_ml/runbook.md](../manuscript_ml/runbook.md) | Stage-by-stage CLI commands, runtime budgets, and reporting rules |
| [src/analysis/paired_lipid/](../src/analysis/paired_lipid/) | Core statistical, spectral, batched CPU/GPU, and calibration library |
| [AGENT_LEARNINGS.md](../AGENT_LEARNINGS.md) | Dated evidence snapshot, retired-idea history, and verified engineering benchmarks |
