# Does Raman spectral shape track systemic inflammation after ischemic stroke?

**Exploratory research note · 12 December 2026.** The [active LDL-C design](research_design.md) remains unchanged.
This note includes an outcome-free spatial pilot. No clinical association or predictive performance was estimated.

## The question worth testing

Among people with ischemic stroke, do Raman spectra of plasma fractions enriched in extracellular vesicles (EVs) improve prediction of circulating C-reactive protein (CRP)?
Test whether spectra add information beyond recorded stroke severity, sampling times and clinical characteristics.
Ask whether the spectral contribution also agrees across two technical samples from the same blood draw.

The scientific aim is to learn what variation the isolated fraction retains from circulating blood.
A routine CRP assay already measures the clinical target. A Raman substitute would need a separate clinical justification.
The strongest finding here would be a repeatable relationship that survives checks for sampling time, treatment, lipid composition and preparation effects.
One draw per person supports a comparison between people. It cannot show how an individual's chemistry changed after stroke.

## Why start with CRP?

CRP offers a continuous, independently recorded measure of systemic inflammation with broad coverage in this cohort.
It also poses a useful challenge. A model could predict CRP through other proteins or lipids that vary with inflammation.
Which explanation fits the evidence matters more than which algorithm wins.

| Published observation | Consequence for this study |
|---|---|
| A [serial stroke study](https://pubmed.ncbi.nlm.nih.gov/15961109/) measured CRP, fibrinogen and leukocytes at ten time points. Their trajectories differed. CRP and fibrinogen also correlated with neurological severity. | Keep the three measurements separate. Include admission severity and draw time in the comparison. Avoid a combined inflammation score. |
| A [Raman study of 40 plasma samples](https://pubmed.ncbi.nlm.nih.gov/19768224/) estimated CRP with partial least squares regression. | Whole plasma provides a precedent. Fractionation and normalization change what the instrument measures here. Direct CRP detection remains unproven. |
| A [plasma study of proteins on EV surfaces](https://pubmed.ncbi.nlm.nih.gov/34520123/) identified fibrinogen alpha chain, complement proteins and apolipoproteins among shared surface proteins. | Proteins attached to vesicles could contribute alongside material that separates with them. Spectral agreement cannot distinguish these sources. |
| A [comparison of isolation methods](https://pubmed.ncbi.nlm.nih.gov/41936559/) found differences in protein profiles and Raman spectra. The authors measured albumin and apolipoproteins to assess purity. | Record preparation details. If matched material exists, measure these proteins in the isolated fraction before assigning a molecular source. |
| A [prospective thrombolysis study](https://pubmed.ncbi.nlm.nih.gov/40518695/) found more fibrinogen depletion after alteplase than tenecteplase at two and 24 hours. | Verify drug and timing before interpreting fibrinogen. A binary treatment flag cannot capture this difference. |

These studies support the question. None establishes that these spectra measure brain inflammation, vesicle cargo or a stroke-specific response.
The literature search was targeted. It does not establish priority for a publication claim.

## What the cohort can support

The 12 December 2026 check counted numeric entries in the private clinical master among matched stroke records without the recorded sex-folder conflict.
It did not inspect associations, verify assays or rebuild the spectral cohort.

| Measurement | Numeric entries | Proposed role |
|---|---:|---|
| CRP | 92 of 92 | Primary target, conditional on assay and timing checks |
| White blood cell count (WBC) | 92 of 92 | Secondary comparison with a cellular measure |
| Fibrinogen | 88 of 92 | Secondary comparison with a protein involved in inflammation and coagulation |
| Admission National Institutes of Health Stroke Scale (NIHSS) score | 92 of 92 | Baseline measure of stroke severity |
| Intravenous thrombolysis and mechanical thrombectomy | 92 of 92 each | Establish treatment sequence relative to each draw |

The [acquisition notes](../ml_paper/cohort_and_acquisition_description.md) report 88 paired participants and four with one eligible sample after quality checks.
The [saved LDL-C results](../AGENT_LEARNINGS.md#2026-11-28-saved-manuscript-ml-study-results) show why agreement alone is insufficient.
Paired spectral contributions showed some agreement, yet the model increased mean squared error relative to clinical covariates.
That result says nothing directly about CRP.

The [earlier proposals](../AGENT_LEARNINGS.md#compact-history-of-all-earlier-ideas) identified difficulties with broad clinical attribution and unequal measurement counts.
The new completeness check supports a narrower comparison with one target. It does not resolve molecular attribution or justify a new statistical method.

## Resolve these questions before fitting a model

1. **Which blood draws correspond?** Link the Raman source draw and laboratory draws to stroke onset, admission and treatment.
   Prefer measurements from the same draw. For separate draws, agree on a clinically defensible time window before inspecting associations.
   Record the time difference and any intervening treatment. Onset-to-admission time cannot substitute for draw time.
   If timing remains unknown, limit the question to association with recorded CRP and drop claims about acute response.
2. **What did the laboratory report?** Confirm units, assay type, reporting precision, lower limits and any substitutions for values below detection.
   The [clinical master builder](../scripts/build_clinical_master.py) marks units as assumed and flags fibrinogen below 1 for review.
   Resolve flagged values against source records. Do not silently rescale them or replace censored CRP readings with zero.
3. **Which patients contribute?** Reconcile identity flags, sample retention and laboratory eligibility before choosing splits.
   Report exclusions and missingness by reason. Keep participants without fibrinogen in the CRP analysis.
   Check for infection near collection and prior inflammatory disease if records permit. Document unavailable information.
4. **Which steps were repeated?** Establish whether samples share isolation, concentration, deposition, drying or instrument session.
   Agreement only covers independently repeated steps. Shared preparation can produce repeatable artifacts.
   Check whether acquisition dates or preparation groups coincide with clinical sampling periods. Sample numbers alone cannot establish sessions.

**Decision before analysis.** If the assay coding remains ambiguous, pause CRP modelling.
If treatment timing remains unresolved for fibrinogen, omit the coagulation interpretation.
Record each decision before examining spectral associations. Keep the primary target fixed if secondary findings look stronger.

## Can particle abundance alone explain a Raman gain?

An [Oxford stroke study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5531255/) linked particle counts to CRP after ultracentrifugation. Our study uses size exclusion, so the preparations differ.
A [vascular study](https://pubmed.ncbi.nlm.nih.gov/26891844/) found that its high-sensitivity assay missed particle-bound CRP. Treat clinical CRP as a systemic marker.

**Feasibility on 12 December 2026.** The [clinical builder](../scripts/build_clinical_master.py#L102) supplies collection dates only for controls. Admission time cannot establish treatment order.
The [acquisition notes](../ml_paper/cohort_and_acquisition_description.md#L48) describe three nanoparticle tracking analysis (NTA) videos per sample.
The 12 December 2026 follow-up covered both processed stores, the clinical master, archived spreadsheets and raw Raman headers.
No linked NTA count or dilution field appeared in the inspected sources. The protocol alone cannot establish that the video exports still exist.
None of the 92 matched stroke records had a usable collection date. The registry records onset to admission only.
With these files, study association with recorded CRP after assay verification. Leave particle abundance and acute treatment response unresolved.
Seek video-level concentrations, dilution factors, sample links and draw times. Check whether NTA and Raman used the same preparation.

Keep the primary comparison below. If counts exist, compare four models on identical participants and folds.
Fit the clinical reference alone, then add counts alone, Raman alone and both together.
Compare the combined model against each single addition to measure the information each contributes beyond the other.
If counts are unavailable, report only the clinical comparison and leave the abundance question open.

### Why noisy counts matter

In a 12 December 2026 simulation, only true abundance P connected a spectral score S to a laboratory target Y.
Draw independent standard normal arrays P, X, E and Z with NumPy `default_rng(20261212).standard_normal((4, 10000, 92))`.
Set S = 0.8P + 0.6X, Y = 0.5P + √0.75 Z and measured count C = √r P + √(1 − r) E.
For each cohort, compare ordinary least squares with an intercept using C alone versus C and S. Leave one participant out at a time.
Adding S reduced mean squared error in 16.24%, 42.73% and 86.13% of cohorts at count reliabilities r of 1, 0.8 and 0.5, respectively.
These are illustrative frequencies of positive gains under assumed correlations. They estimate neither patient performance nor statistical significance.

Raman can improve prediction simply by measuring abundance a second way. Compare single-video and averaged counts with identical folds.
Video agreement misses shared dilution and preparation errors. Vary assumed count reliability before interpreting any remaining gain as evidence about composition.

## A small, testable analysis

### Primary comparison

Use the natural logarithm of CRP in a confirmed common unit if all readings are positive and uncensored.
If reporting limits affect observations, specify and test a model for censored values before proceeding.
Avoid a data-dependent offset or a high-versus-low split.

Compare two ridge regression models on the same held-out participants.

| Model | Inputs | Question |
|---|---|---|
| Clinical and technical reference | Age, sex, admission NIHSS and documented technical factors with adequate overlap. Include draw timing and prior treatment only if verified. | How accurately can the measured context predict CRP? |
| Reference plus Raman | The same variables plus normalized mean spectra from both regions | Does spectral shape reduce error for unseen participants? |

Use a separate penalty for the spectral block so many correlated channels do not dictate clinical shrinkage.
Include a zero spectral contribution among the tuning choices. Give the reference model the same clinical tuning options.
Specify a small penalty grid and a fixed split seed before fitting. Treat partial least squares as a secondary comparator.

Follow the [documented preprocessing](preprocessing.md) for the fingerprint region (734–1788 cm⁻¹) and C–H region (2451–3197 cm⁻¹).
The first uses standard normal variate scaling. The second uses area normalization.
Consequently, a change in relative spectral shape cannot establish a change in absolute protein mass or particle concentration.
Average retained pixels within maps, maps within samples and samples within participants. Give each participant equal weight.

Use five outer folds and four inner folds as a proposed starting point, subject to eligibility and session counts.
Keep every map, sample and resampled copy of a participant together.
Fit imputation, scaling, any feature selection and model tuning using training participants alone within each split.
If verified sessions allow it, repeat the comparison with entire sessions held out.
If clinical groups and sessions do not overlap, describe that limitation explicitly.

For each participant, subtract the squared prediction error of the Raman model from that of the reference model.
Average these paired differences. A positive value means Raman reduced mean squared error on the log scale.
Also report both absolute errors, the distribution of participant contributions and sensitivity to influential observations.
Define the smallest worthwhile reduction before examining results, using assay precision and the intended scientific interpretation.

### Can the same spectral information survive a second measurement?

For each held-out pair, apply the same fitted model separately to each sample.
Compare only the spectral terms in the two predictions. Shared clinical values can make full predictions agree even when spectral contributions differ.
Report the mean paired difference, root mean squared difference and between-person spread within each fold.
Near-zero spectral terms can agree trivially. Show their magnitude alongside the error reduction.
Repeat the prediction comparison with one sample per participant chosen by a fixed rule independent of CRP.

### Distinguish competing explanations

| Follow-up comparison | Interpretation if the gain falls substantially |
|---|---|
| Add circulating lipid measurements to both models on identical participants. | The original association may share information with lipid composition. This comparison cannot identify the particles responsible. |
| Add WBC to both models as a separate sensitivity analysis. | The spectrum may carry information shared with circulating leukocytes. This changes the question to information beyond WBC. |
| Compare samples collected before treatment, where timing and sample size permit. | Treatment or selection into treatment may explain part of the original association. Report how the population changed. |
| Hold out acquisition sessions or compare against a model with map counts and quality measures alone. | Acquisition or sample retention may account for the apparent benefit. |
| Compare the fingerprint and C–H regions separately with the same splits. | A loss after omitting one region identifies dependence on that region. It cannot identify a molecule. |

Use the CRP model's held-out spectral term for both WBC and fibrinogen. Do not retrain the score for either target.
Estimate associations within each fold after clinical adjustment. Report the direction and uncertainty separately for each marker.
Use only participants with the relevant measurement. Compare CRP results on that same subset to reveal changes from missingness.
These are secondary, same-cohort checks. Neither provides independent replication or proves coagulation activation.

### Uncertainty and model complexity

Before interpreting intervals, simulate the observed participant and repeat counts under several conditions.
Include no extra spectral information, weak shared information, nonlinear effects of severity, unequal repeat noise and session drift.
Check how often the full procedure reports improvement when none exists and how often it detects a worthwhile gain.
If the study cannot distinguish those cases, report a feasibility result and estimate the independent sample size needed for replication.

Resample participants and refit the entire model comparison for candidate uncertainty intervals.
Check interval coverage in those simulations. The [previous calibration results](../AGENT_LEARNINGS.md#2026-11-28-saved-manuscript-ml-study-results) caution against assuming adequate coverage.
Treat intervals as descriptive if calibration fails. Repeated folds do not create independent observations.
Keep one primary comparison. Report all secondary comparisons and use Holm adjustment if testing the two secondary markers formally.

## Optional spatial experiment

Does local organization across the dried droplet add information beyond the distribution of pixel spectra?
The [acquisition notes](../ml_paper/cohort_and_acquisition_description.md) describe three 5 × 5 maps per sample and region before quality exclusions.
**Spatial feasibility on 12 December 2026.** The following checks cover both study groups before clinical eligibility filters.
All 36,300 [parsed pixel records](preprocessing.md) matched quality records by measurement, region and pixel index.
All 1,452 maps had 25 distinct positions on a regular 5 × 5 grid.
The 34,926 retained pixels from 1,438 valid maps covered both normalized arrays exactly once by region and row index.
Of those maps, 1,222 retained all 40 horizontal and vertical edges. Five retained no edges.
Define neighbors on the original grid before applying the retention mask. Reindexing after exclusions could connect pixels across gaps.

The median coordinate step was 5 on each axis. Raw headers identify X and Y without a confirmed length unit.
The [acquisition notes](../ml_paper/cohort_and_acquisition_description.md#L73) describe a 1 µm step. Report adjacency in grid steps until instrument metadata resolve the scale.
For each comparison, use identical eligible maps for the mean, dispersion and spatial models. Report any change in participant coverage.
A [droplet spectroscopy study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7926873/) found position-dependent chemical redistribution during drying.
Even a reproducible spatial effect could reflect deposition.

1. Start with the mean spectrum. Add within-map dispersion of normalized pixel spectra.
2. Add the mean squared spectral distance between immediate horizontal and vertical neighbors, divided by two.
   Use observed neighbors only. Report valid edge counts and mark maps without usable edges as missing.
3. Shuffle complete pixel spectra among retained positions within each map. Preserve the mask, map membership and pixel distribution.
   Repeat the entire comparison with prespecified random seeds. Check whether real coordinates outperform shuffled layouts.
4. Check agreement across technical samples and sensitivity to map coverage, drying position and session.
   Treat shuffling as a diagnostic because the acquisition process may make pixel positions nonexchangeable.

Only pursue deep learning if simpler features show repeatable value and sufficient independent training data become available.
One candidate is a small one-dimensional convolutional encoder trained to reconstruct masked spectral intervals.
Train it exclusively on training participants, then compare fixed embeddings with ridge regression under the same splits.
Pixel count cannot substitute for participant count.

### Spatial pilot on 12 December 2026

The private clinical master supplied identity fields only. Parsed coordinates and normalized spectra supplied the measurements.
Of 1,079 accepted stroke maps, five lacked retained neighbors. Require at least two usable maps per region per sample for these comparisons.
This left 1,058 maps from 178 samples, 91 participants and 87 technical pairs. The spatial subset loses one participant relative to the original 92.
Requiring 25 retained pixels per map left 817 maps, 142 samples, 79 participants and 63 pairs.

For each map, let D be the mean sample variance across channels and H the mean squared neighbor difference across channels divided by two.
Under uniform position shuffling, the expected H equals D. Define smoothness as 1 − H/D, then average equally across maps, samples and participants.
Shuffle spectra within each retained mask 999 times using NumPy seed 20261212 and sorted measurement identifiers.
The table gives mean smoothness, the central 95% of shuffled means and single-sample absolute-agreement intraclass correlations (ICC) for technical pairs.

| Region and subset | Mean smoothness | Shuffled means | Positive scores | D ICC | H ICC | Smoothness ICC (bootstrap range) |
|---|---:|---:|---:|---:|---:|---:|
| Fingerprint, usable | 7.10% | −0.58% to 0.58% | 86/91 | 0.599 | 0.578 | 0.537 (0.225 to 0.759) |
| C–H, usable | 3.22% | −1.11% to 1.12% | 59/91 | 0.192 | 0.115 | 0.140 (−0.144 to 0.423) |
| Fingerprint, complete | 8.20% | −0.66% to 0.67% | 75/79 | 0.231 | 0.226 | 0.562 (0.250 to 0.743) |
| C–H, complete | 3.26% | −1.17% to 1.17% | 55/79 | −0.003 | −0.005 | 0.320 (0.086 to 0.526) |

Order samples by recorded label as text. Bootstrap paired participants 3,000 times with seed 20261213. Treat percentile ranges as descriptive.
On complete maps, consecutive pixel indices connected Y neighbors. Fingerprint smoothness was similar along X and Y (8.31% and 8.09%).
C–H smoothness differed by direction (2.25% and 4.28%). Check acquisition order before attributing this difference to chemistry.
Prioritize fingerprint smoothness for exploratory follow-up. Complete maps change the population, and shared drying effects could reproduce across samples.
These results describe spectral organization only. Keep the primary CRP comparison unchanged.

## What the results could support

| Observation | Defensible conclusion and next step |
|---|---|
| CRP prediction improves, spectral terms agree and technical checks support the result. | Report a candidate CRP-associated footprint in this preparation. Test the fixed model in an independent cohort with aligned draws. |
| CRP improves but technical samples disagree or a few participants drive the gain. | Investigate measurement sensitivity and influential observations. Avoid a patient-level biomarker claim. |
| Only the spatial comparison improves. | Report an exploratory observation. Repeat it with controlled deposition and predefined sampling positions before interpreting biology. |
| Spectral terms agree but prediction does not improve. | Report repeatability and the range of gains compatible with the data. Avoid claiming absence of inflammatory information. |
| Fibrinogen or WBC alone appears promising. | Retain the CRP result. Test the secondary observation in new participants before promoting it to a primary claim. |

The most informative additional evidence would pair circulating assays with independent measurements in the same isolated fractions.
Prioritize CRP, fibrinogen, albumin and apolipoproteins A1 and B if matched material and appropriate assays exist.
Compare each protein across paired plasma and fraction measurements with appropriate controls for recovery and concentration.
Particle origin and stroke specificity would still require separate evidence.
