# Detailed plan: measurement hierarchy and nuisance learning in Raman machine learning

**Short version:** [ml_hierarchy_one_pager.md](ml_hierarchy_one_pager.md). **Task list:** [../TASKS.md](../TASKS.md).

**Working title:** *How much Raman machine-learning accuracy comes from the measurement hierarchy, and can technical replicates teach a model to ignore it?*

## 1. Background

### 1.1 The general problem

Raman spectra have a nested structure. One participant gives one or more samples. Each sample gives several maps, and each map gives many pixel spectra. Pixel spectra from the same map are very similar. Spectra from the same session share instrument drift.

If the train and test sets contain spectra from the same participant, sample or session, the score is too high. The model can recognise the participant or the session. Many published Raman models do not report participant-level or session-level splits. Thus the real size of this error is not known.

### 1.2 Evidence from our cohort

| Result | Value | Source |
|---|---|---|
| Cohort size | 92 eligible stroke participants (88 with samples A and B), 50 controls; 147 participants with spectra | `data/preprocessed/manifest.json`, `ml_paper/` |
| Data volume | 726 maps; 17,725 (fingerprint) and 17,201 (C–H) retained pixel spectra | Store manifest |
| Stroke versus control, PLS-DA | Balanced accuracy 0.655, AUC 0.711 (95% CI 0.550–0.823) | `spectra_manuscript/archive/original_submission/main.tex` |
| Sex-only model | Balanced accuracy 0.668, AUC 0.634 | Same source |
| LDL-C, paired spectral model | MSE 1.051 versus 0.970 for covariates only; no gain | `ml_paper/main.tex` |
| Repeatability of the spectral part | ICC 0.509–0.861 per fold; learned directions change between folds | `ml_paper/main.tex` |
| Clinical scores (MoCA, age) | No feature passed multiple-test correction | `spectra_manuscript/archive/original_submission/main.tex` |

These results show three facts. Technical and demographic variation is large. The clinical signal is weak. A sample of 92–147 participants is too small to show the benefit of a new model.

### 1.3 Consequence for the study design

The main evidence must come from many public datasets. Our cohort is a case study. It has two features that most public datasets do not have: true technical replicates and a documented confounder (sex).

## 2. Research questions

1. **RQ1 (Part A).** How much does model accuracy fall when the split keeps each map, sample, participant or session in one fold?
2. **RQ2 (Part A).** How much of the outcome signal can a model get from nuisance information only (session, sample label, sex)?
3. **RQ3 (Part B).** Does a nuisance model learned from replicate pairs increase accuracy on held-out participants and sessions?
4. **RQ4 (Part B).** Does a nuisance model learned on one dataset help on a different dataset?

## 3. Hypotheses and success criteria

| Hypothesis | Success criterion | If it fails |
|---|---|---|
| H1: Spectrum-level splits give higher scores than participant-level splits. | The drop is above zero in most datasets (paired Wilcoxon test across datasets). | Report a small drop. This result is still useful. |
| H2: Nuisance-only probes score above chance. | Probe AUC is above chance in datasets with session or sample IDs. | Report the probes as negative controls. |
| H3: Learned nuisance augmentation helps. | It beats physics-based augmentation and Tikhonov regularisation on participant-held-out splits across datasets. | Report Part B as a negative result in the Part A paper. Do not change the protocol. |
| H4: Learned nuisance transfers. | The gain stays above zero when the nuisance model comes from another dataset. | Report the method as dataset-specific. |

A gain in linear models only does not count for H3. For a linear model, Gaussian noise augmentation is equal to Tikhonov regularisation (Bishop, 1995).

## 4. Data

### 4.1 Public datasets

- **RamanBench / `raman-data`:** 74 datasets, about 326,000 spectra, with a public leaderboard. We must find which datasets have participant, sample, batch or day IDs.
- **Other open data, still to check:** HCC serum SERS (144 participants, 3 replicates each), bacteria-ID (Ho et al.), Lyme disease (Zenodo), and COVID-19 serum (used by RamanNet).
- **Selection rule:** Keep a dataset only if it has at least one group level above the single spectrum and a licence that permits research use. Part B needs datasets with true replicates.
- **Minimum:** At least 8 usable datasets. If fewer are available, Part A becomes one section of a Part B paper.

The RamanBench stroke serum SERS dataset uses a different material and method. Thus it is a related task, not external validation of our cohort.

### 4.2 Our cohort

We read the cohort only through `src.data_preparation.loaders`. We do not change the preprocessing or the frozen grids (734–1788 and 2451–3197 cm⁻¹). Thus no store rebuild is necessary.

## 5. Method

### 5.1 Part A: measure the problem

1. **Split types.** Random spectrum, map held out, sample held out, participant held out, and batch or day held out (where IDs exist). All spectra of a held-out group stay in the same fold.
2. **Main measure.** The *inflation curve*: the score with a random-spectrum split minus the score with each stricter split. We use balanced accuracy and AUC for classification, and RMSE for regression.
3. **Nuisance probes.**
   - Probe 1 predicts the batch, day or sample label from the spectra.
   - Probe 2 predicts the outcome from nuisance and demographic variables only.
4. **Shortcut ratio.** The outcome-model score divided by the best nuisance-only score, with the same split.
5. **Models.** PLS-DA or PLS regression, ridge or logistic regression, random forest, a 1D convolutional network (RamanNet type), TabPFN on the 21 band features, and a self-supervised Raman encoder (pretrained, if the weights are public).

### 5.2 Part B: learn the nuisance from replicates

1. **Residuals.** For each dataset with replicates, calculate the differences inside a group: sample A minus sample B, map minus map in one sample, and pixel minus map median. Keep each level separate.
2. **Linear nuisance model.** Fit a low-rank Gaussian model with a shrinkage covariance. This model is the reference.
3. **Nonlinear nuisance model.** Fit a conditional variational autoencoder (VAE) on the residuals. Use a small diffusion model only if the VAE fails the checks in step 5.
4. **Training.**
   - Add samples from the nuisance model to the training spectra (augmentation).
   - Add a consistency loss: the prediction must not change between a spectrum and its augmented copy.
   - Tune the augmentation strength and the loss weight inside the training folds only.
5. **Checks of the nuisance model.**
   - With simulated spectra of known nuisance covariance, the model must recover that covariance.
   - On held-out real replicate pairs, the sampled differences must match the real differences (covariance and a two-sample MMD test).
6. **Transfer.** Fit the nuisance model on dataset X. Train and test the task model on dataset Y.
7. **Comparators.**
   - No augmentation.
   - Physics-based augmentation: baseline drift, Gaussian noise, wavenumber shift and cosmic spikes.
   - Tikhonov regularisation with the replicate covariance.
   - The existing paired eigensolver.
   - CORAL and group DRO.

### 5.3 Evaluation rules

- Write and date the protocol before any outcome score is calculated.
- Do all tuning, scaling and threshold selection inside the inner grouped folds.
- Before the real run, replace all outcomes with seeded random values on the real spectra. All scores must stay at chance level; a higher score shows a leak.
- Calculate uncertainty with a participant-level bootstrap and fixed folds. Across datasets, use a paired Wilcoxon test. Repeated folds are descriptive, not independent replications.
- Record the configuration hash, code version, package versions and dataset manifests for each run.

### 5.4 Cohort case study

1. Test tasks with known signal first: re-identification of a participant across samples A and B, sample label, and sex.
2. Then test stroke versus control in women only (45 stroke, 40 control).
3. Keep the LDL-C result as locked. Do not tune any model for LDL-C.

## 6. Expected results

- **Part A:** a measurable drop in accuracy from spectrum-level splits to participant-level splits, and nuisance probes above chance in datasets with session IDs. These results are useful also if the effect is small.
- **Part B:** an uncertain result. A positive result gives a new, simple method for Raman data. A negative result is reported in the Part A paper.
- **Cohort:** a clear example of how replicates and a known confounder change the interpretation of Raman classification scores.

## 7. Novelty and closest work

Novelty is not confirmed yet. Phase 1 of the task list checks it.

| Work | Relation to this plan |
|---|---|
| [arXiv 2606.27096](https://arxiv.org/abs/2606.27096) (2026 preprint) | Replicate-held-out bacterial Raman classification. Covers part of Part A. Read first. |
| [arXiv 2601.16107](https://arxiv.org/html/2601.16107v1) (2026 preprint) | Benchmark of deep models on open Raman datasets. Check whether it uses grouped splits. |
| [RamanBench / raman-data](https://pypi.org/project/raman-data/) | Possible data source and leaderboard. |
| [RSPTE](https://research.google/pubs/raman-spectroscopy-pre-trained-encoder-a-self-supervised-learning-approach-for-data-efficient-domain-independent-spectroscopy-analysis/), [SMAE](https://arxiv.org/abs/2504.16130) | Self-supervised Raman encoders. These are baselines, not competitors. |
| Bishop (1995), *Neural Computation* 7(1) | Shows that noise training equals Tikhonov regularisation. Explains why a linear gain is not a method gain. |

Our earlier, stopped idea 07 (see `AGENT_LEARNINGS.md`) used replicate pairs to learn a representation for participant identity. Part B is different: it learns the nuisance distribution and moves it to other tasks and datasets.

## 8. Risks and limits

| Risk or limit | Action |
|---|---|
| Too few public datasets with group IDs | Stop point in Phase 2; reduce Part A to one section. |
| The idea is already published | Stop point in Phase 1; change the scope. |
| Replicate pairs show only the independently repeated preparation steps | State this limit; shared preparation effects stay invisible. |
| Small cohort | Use the cohort as a case study only, with internal validation. |
| Long compute runs | Ask for approval before any run longer than 5 minutes. |

The study makes no diagnostic, biological or clinical claims.

## 9. Resources and decisions

- **New software:** PyTorch (Part B), `tabpfn` (baseline) and `raman-data` (datasets). These need approval. Without them, Part B is limited to linear models.
- **Code location:** a new folder `benchmark_ml/` with `config/benchmark_ml.yaml`, separate from `scripts/run_eda.py`.
- **Cohort use:** approval is necessary to use the cohort spectra and outcomes in a computer-science paper.
- **Compute:** a local GPU is available (CUDA, used for the earlier study).

## 10. Schedule (estimate, to agree)

| Phase | Content | Estimate |
|---|---|---|
| 1–3 | Literature, dataset list, locked protocol | 1 month |
| 4–6 | Part A code, dummy-outcome check, Part A runs | 1.5 months |
| 7–8 | Part B code and runs | 2 months |
| 9 | Figures and paper | 1 month |

## 11. Deliverables

1. A dated protocol (`docs/benchmark_ml_protocol.md`).
2. Tested code in `benchmark_ml/` with data adapters for each public dataset.
3. Result tables and figures: inflation curves, shortcut ratios, Part B gains, a transfer matrix and the cohort case study.
4. A paper draft for the selected target.
