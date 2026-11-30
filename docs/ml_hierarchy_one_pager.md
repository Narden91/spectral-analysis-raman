# Measurement hierarchy and nuisance learning in Raman machine learning

**Proposal summary for the supervisor meeting.** Detailed plan: [ml_hierarchy_plan.md](ml_hierarchy_plan.md).

## Background

Many Raman machine-learning papers report high accuracy. Often, the train and test sets contain spectra from the same person, sample or session. The model can then recognise the person or the session, not the disease. Few studies measure how large this effect is.

Our own data show the problem. Each participant has a four-level structure: participant, technical sample (A and B), map, and pixel. Our results so far are:

- **Stroke versus control.** PLS-DA reached balanced accuracy 0.655 (AUC 0.711). A model with sex only reached 0.668 (AUC 0.634).
- **LDL-C prediction.** Spectra did not improve on covariates (MSE 1.051 versus 0.970).
- **Repeatability.** Spectral agreement between samples A and B was moderate (ICC 0.51–0.86).

So technical and demographic variation is large, and the true clinical signal is weak. With 92–147 participants, a new model cannot show a benefit on this cohort alone.

## Idea

We use public Raman datasets as the main evidence and our cohort as a case study. The paper has two parts:

1. **Part A: measure the problem.** How much does accuracy fall when the split keeps each map, sample, participant or session in one fold? How much can a model predict from the session, the sample label or sex alone?
2. **Part B: a method to reduce the problem.** We learn the distribution of technical variation from replicate pairs (A minus B, map minus map). We then add this learned variation to the training spectra and train the model to give the same prediction with and without it. We also test if the variation learned on one dataset helps on a different dataset.

## Method

- **Data.** Public datasets with participant, batch or day IDs, from the RamanBench collection (74 datasets, about 326,000 spectra) and other open sources. Our cohort adds 147 participants, 726 maps, about 17,700 pixel spectra per region, and 88 replicate pairs.
- **Models.** PLS, ridge, random forest, a 1D convolutional network, TabPFN, and a self-supervised Raman encoder.
- **Part B comparators.** No augmentation, physics-based augmentation (baseline drift, noise, wavenumber shift), Tikhonov regularisation, CORAL and group DRO.
- **Rules.** We write and date the protocol before we look at any result. All tuning stays inside the training folds. We first run the full code with random dummy outcomes on the real spectra, and every score must stay at chance level.

## Expected results

- **Part A.** We expect a measurable drop in accuracy from spectrum-level splits to participant-level splits. We also expect session and sample-label probes to score above chance. Both results are reportable, also if the drop is small.
- **Part B.** The method succeeds only if it beats physics-based augmentation and Tikhonov regularisation on participant-held-out splits. If it fails, we report it as a negative result in the Part A paper.
- **Cohort.** We test known-signal tasks first: re-identification of a participant across samples A and B, sample label, and sex. Then we test stroke versus control in women only (45 stroke, 40 control). The locked LDL-C result stays unchanged.

## Limits

Replicate pairs show only the preparation steps that were repeated independently. Shared preparation effects stay invisible. The cohort results are internal validation only, and the study makes no diagnostic or biological claims.

## Questions for the supervisor

1. Can the cohort spectra and the listed outcomes appear in a computer-science paper?
2. Can we add PyTorch and TabPFN to the project?
3. Which target fits best: NeurIPS Datasets and Benchmarks, TMLR, ML4H or Pattern Recognition?

**Schedule (estimate, to agree).** Literature, datasets and protocol: 1 month. Part A: 1.5 months. Part B: 2 months. Writing: 1 month.
