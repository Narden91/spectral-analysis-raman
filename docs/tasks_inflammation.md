# Raman inflammation follow-up tasks

**12 December 2026 · Exploratory work plan.** Start with Tasks 1–5. Use spectral measurements and technical metadata only.
The first decision is whether any local spectral pattern repeats across samples after accounting for pixel order, missing pixels and preparation effects.
Tasks 6–8 depend on that evidence. Task 9 starts with a record of the existing results.

This checklist accompanies the [inflammation proposal](raman_inflammation.md) and [clinical results](raman_inflammation_results.md).
The [active LDL-C design](research_design.md) remains unchanged. Keep its cohort, models and claims separate.

## Evidence to preserve

The [spatial pilot](raman_inflammation.md#spatial-pilot-on-12-december-2026) and [prediction comparison](raman_inflammation_results.md#main-comparison) used private data.
The figures below are saved aggregates from 12 December 2026. Use them as reproduction checks.

| Analysis | Participants | Technical pairs | Samples | Maps |
|---|---:|---:|---:|---:|
| Recorded C-reactive protein (CRP) | 92 | 88 | 180 | 1,071 |
| Maps with usable neighbors | 91 | 87 | 178 | 1,058 |
| Complete maps | 79 | 63 | 142 | 817 |

- [x] Compare spectra with the clinical reference for log recorded CRP. Mean squared error rose from 1.041309 to 1.047218.
- [x] Check spatial features on the same 91 participants. Dispersion alone with mean spectra and clinical variables gave 1.017941.
- [x] Add neighbor differences or smoothness separately. Errors rose to 1.038295 and 1.083185, respectively.
- [x] Check repeatability. Fingerprint smoothness averaged 7.10%, with positive values in 86 of 91 participants. Its intraclass correlation coefficient (ICC) was 0.537.
- [x] Check complete maps. Fingerprint smoothness averaged 8.20% with ICC 0.562. C–H smoothness had ICC 0.140 on usable maps and 0.320 on complete maps.
- [x] Record unresolved measurement limits. Draw times, assay reporting limits, particle counts and independent preparation stages remain unverified.

These results justify a measurement study. They do not establish an inflammatory signature, molecular identity or clinical utility.
Preserve the unfavorable CRP comparisons in any manuscript that discusses clinical prediction.

## Before Task 1

- [ ] Record local input fingerprints, software versions, seeds, eligibility rules and code revision. Keep identifiers and participant results private.
- [ ] Use the verified stroke identity rules. Read only linkage fields for Tasks 1–5. The existing `clinical()` function also loads laboratory measurements.
- [ ] Review [map construction](../scripts/raman_inflammation.py#L69) and [aggregation](../scripts/raman_inflammation.py#L107). Reuse the participant, sample and map hierarchy.
- [ ] Follow the [preprocessing specification](preprocessing.md). Use normalized fingerprint spectra at 734–1788 cm⁻¹ and C–H spectra at 2451–3197 cm⁻¹.
- [ ] Map each pixel to its original grid position before applying quality exclusions. Verify unique position and array-row keys within each region.
- [ ] Reconcile 1,079 accepted stroke maps before sample eligibility. Five maps lack retained neighbors. Record further exclusions by rule.
- [ ] Require at least two qualifying maps per region per sample. Each complete map has 25 retained pixels.
- [ ] Average maps equally within samples and samples equally within participants. Report participant counts for every comparison.
- [ ] Write aggregate tables through [the shared I/O utilities](../src/analysis/io_utils.py). All output names below are proposed deliverables.

**Stop and reconcile** any mismatch in counts, sample links, grid positions or spectral row indices before computing new profiles.
Do not infer physical distance from coordinate values. The recorded median step is 5, while the acquisition description gives 1 µm.

## Milestone 1 · Which spectral features repeat?

### Task 1 · Locate spatial organization by wavenumber

**Question.** Does a narrow spectral interval explain much of the fingerprint pattern, or does the pattern span many channels?

- [ ] Within each map, define E as unordered horizontal and vertical pairs one grid step apart. Count each pair once.
- [ ] For each wavenumber ν, calculate D(ν), the sample variance of retained pixel intensities with denominator n − 1.
- [ ] Calculate H(ν) as the sum of squared intensity differences over E divided by twice the number of edges.
- [ ] Calculate S(ν) = 1 − H(ν)/D(ν). Mark undefined scores missing. Count zero-variance channels and maps without edges separately.
- [ ] Plot D, H and S together. A large ratio in a low-variance channel can mislead. Flag channels sensitive to numerical precision.
- [ ] Reconstruct whole-region smoothness as 1 − ΣH(ν)/ΣD(ν) within each map. An unweighted average of channel scores changes the statistic.
- [ ] Measure each interval's contribution using Σ[D(ν) − H(ν)] over the interval divided by whole-region ΣD(ν).
- [ ] Preserve negative contributions. Include remaining channels so disjoint intervals sum to the original whole-region score.
- [ ] Shuffle whole pixel spectra within each retained mask 999 times using seed 20261212 and sorted measurement identifiers.
- [ ] Use the same position permutation across channels. Keep the two regions separate unless their physical alignment is verified.
- [ ] Resample participants with all their maps and samples together. Use 3,000 draws and seed 20261213 for descriptive percentile ranges.
- [ ] Show support counts along the axis. Describe pointwise ranges as exploratory. Reserve simultaneous claims for a checked multiplicity procedure.

**Deliverables.** Produce `channel_profiles.csv` and a two-region plot of dispersion, neighbor difference, smoothness and shuffled references.
**Check.** Recover the whole-region pilot to reported precision. Verify 40 edges on a complete 5 × 5 grid.
Check that a constant map has undefined smoothness and that an excluded middle pixel never creates a new edge.

### Task 2 · Determine the spatial scale

**Requires Task 1.** Start with both full regions. Treat intervals discovered in Task 1 as exploratory.

- [ ] Group distinct retained pixel pairs by squared grid distance Δx² + Δy². Retain the number of pairs at each distance.
- [ ] Estimate semivariance as half the mean squared difference at each distance. For a region, average over its channels.
- [ ] Plot both semivariance and semivariance divided by within-map dispersion. Omit unsupported distances and report their coverage.
- [ ] Compare distance one with distance two along each axis on maps supporting both. Summarize within-map contrasts before participant averaging.
- [ ] Plot complete and incomplete maps separately. Repeat with identical participants and samples when comparing masks.
- [ ] Compare curves with the Task 1 shuffles. Retain the original geometry and quality mask for every draw.
- [ ] Inspect long distances for sparse support. Avoid estimating a physical correlation length from a 5 × 5 grid with uncertain units.

**Deliverables.** Produce `distance_profiles.csv` and directional variograms with participant counts and pair counts.
**Check.** Distance-one semivariance must equal Task 1 H for the same map. A complete grid has 300 unordered distinct pairs across all distances.

### Task 3 · Test technical explanations

**Requires Tasks 1–2.** On complete maps, Y neighbors followed consecutive pixel indices. Instrument order still needs confirmation.
The pilot found X/Y smoothness of 8.31%/8.09% for fingerprint and 2.25%/4.28% for C–H.

| Check | Action | What changes the interpretation |
|---|---|---|
| Direction | Compare X and Y within the same maps. Repeat using X edges only. | A pattern confined to Y remains compatible with sequential acquisition. |
| Order | Recover scan direction, acquisition sequence and timestamps where available. Check for alternating row direction. | If index order and geometry coincide, the data may not separate their effects. |
| Restricted shuffles | Permute whole Y-directed columns on complete maps. Preserve within-column order and compare X smoothness. | This tests cross-column organization conditional on the retained sequences. It cannot remove shared drying effects. |
| Quality | Relate map scores to retained count, signal-to-noise ratio, baseline slope and repair fraction. Summarize within participants. | A strong quality dependence limits biological interpretation. |
| Preparation | Recover droplet position, substrate, independent isolation steps and session labels where possible. | Shared preparation restricts the stages covered by agreement estimates. |
| Preprocessing | Check dependence on correction burden, normalization diagnostics and low-variance channels. Keep the established normalized basis. | A feature confined to heavily corrected pixels needs a technical explanation. |

- [ ] On complete maps, enumerate the 120 column orders for a direct check of the restricted shuffle calculation.
- [ ] Keep incomplete maps out of that diagnostic unless the permutation preserves their exact mask. Report the resulting population.
- [ ] Use simulation examples with a uniform map, a directional trend and a local patch. Verify which contrasts distinguish these cases.
- [ ] Treat both shuffle designs as diagnostics unless exchangeability is defensible. Report contradictory results alongside favorable ones.
- [ ] Keep sample labels distinct from verified processing sessions. Do not assign causal interpretations to sample number.

**Deliverables.** Produce `technical_checks.csv`, directional plots and a table of known and missing acquisition metadata.
**Decision.** If spatial and acquisition effects remain inseparable, report the measured pattern as protocol-dependent. Defer molecular attribution.

### Task 4 · Separate participant, sample and map variation

**Requires Tasks 1 and 3.** Determine whether the same people retain their relative scores when the technical sample changes.

- [ ] For pixel-level intensity summaries, fit a random-intercept model with samples nested within participants and maps nested within samples.
- [ ] Model within-map spatial dependence or evaluate uncertainty by resampling whole participants. Report which approach each estimate uses.
- [ ] For map-level D, H and S, estimate participant and nested sample components with residual variation between maps.
- [ ] Do not add a separate pixel residual to a single map-level score. One score per map cannot identify both residual components.
- [ ] Report variance components on the fitted scale, model convergence, boundary estimates and participant counts. Flag unstable fits.
- [ ] Use paired samples for direct agreement. Keep single-sample participants in descriptive summaries where eligible.
- [ ] Compare the variance model with observed paired differences. Report the mean difference, root mean squared difference and between-person spread.
- [ ] Preserve the distinction between reproducibility of a single sample and precision after averaging two samples.

**Deliverables.** Produce `variance_components.csv` and a variance plot by region and feature.
**Check.** Recover known components in simulated nested data. Include unequal counts, a zero participant component and shared sample effects.
If a component cannot be identified, report the limitation and retain direct agreement estimates.

### Task 5 · Evaluate band-level agreement and selection effects

**Requires Tasks 1–4.** Prioritize fingerprint smoothness. Use C–H as a separate comparison because its directional pattern differs.

- [ ] Pin candidate windows before inspecting their agreement. Record whether each came from prior work or this cohort.
- [ ] The working windows below come from the planning discussion. Treat them as exploratory, with neutral wavenumber labels.
- [ ] Use inclusive bounds in cm⁻¹. Keep windows fixed across subsets. Report all candidates, including unstable or negative scores.

| Region | Candidate windows (cm⁻¹) |
|---|---|
| Fingerprint | 780–810, 1000–1010, 1120–1160, 1240–1300, 1430–1470, 1510–1535, 1640–1680, 1700–1750 |
| C–H | 2850–2950 |

- [ ] Compute band D and H by averaging channel values within each band. Form band S before aggregating maps.
- [ ] Estimate two-way mixed, single-measure, absolute-agreement ICC using fixed technical positions in text label order.
- [ ] Keep zero and negative ICC estimates. Report descriptive participant bootstrap ranges and counts of non-estimable draws.
- [ ] Separate population selection from pixel retention using the comparisons below. Match both samples within each pair.

| Comparison | Keep fixed | Change |
|---|---|---|
| A. All eligible pairs | Original usable-map rules | Establish the 87-pair reference |
| B. Common pairs | Usable-map summaries | Restrict to the same 63 pairs that qualify with complete maps |
| C. Complete maps | Participants and sample labels from B | Use only complete maps in those samples |
| D. Equal map counts | Common pairs and samples | Repeat with two eligible maps per region, selected without clinical labels |

Compare A with B to describe participant selection. Compare B with C to describe the change in contributing maps.
For D, enumerate eligible two-map choices where feasible and report the spread across choices.
Neither comparison isolates the effect of deleting an individual pixel. Report changes in support alongside changes in agreement.

**Deliverables.** Produce `band_agreement.csv`, paired difference plots and a full interval-by-subset comparison.
**Check.** Reproduce the pilot ICCs before interpreting bands. Report changes in absolute error even when ICC rises.

## Decision after Task 5

Complete a one-page evidence table before choosing any new model. Include repeatability, technical sensitivity, effect magnitude, uncertainty and missing metadata.

| Evidence | Next action |
|---|---|
| Whole-region summaries fail reproduction | Reconcile processing, geometry and eligibility. Stop downstream comparisons until resolved. |
| Spatial structure appears only along acquisition order or under particular quality masks | Focus the report on measurement limitations. Seek controlled repeat acquisitions. |
| Structure repeats across directions and matched subsets, but localized bands remain unstable | Retain whole-region summaries. Skip chemical decomposition. |
| Localized structure repeats and survives technical checks | Consider Task 6. Keep molecular labels provisional until independent measurements support them. |
| No useful repeatability survives | Report the negative result and close this exploratory branch. |

Before ranking features, specify what paired error is acceptable for the intended measurement use.
If no defensible tolerance exists, present continuous estimates and uncertainty. Avoid selecting an ICC threshold from the observed rankings.

## Conditional follow-up

### Task 6 · Compare interpretable spectral representations

**Start only after localized repeatability survives Task 5.** The [idea history](../AGENT_LEARNINGS.md#compact-history-of-all-earlier-ideas) records the limits of reference-free decomposition.
The current whole-region result alone does not meet those conditions.

- [ ] Compare simple band summaries and principal component analysis with one justified alternative, such as a smooth functional representation.
- [ ] Set the component budget and selection metric before fitting. Use participant-separated training and evaluation throughout.
- [ ] Compare reconstruction error, component stability, paired agreement and sensitivity to technical variables on the same held-out participants.
- [ ] Match component signs and order using training data. Report ambiguous matches and instability across resamples.
- [ ] Preserve signed normalized intensities. Do not clip negative channels to fit a nonnegative model.
- [ ] Require independent reference measurements for a chemical identity claim. Keep the prior lipid decomposition proposal parked without its required evidence.

**Deliverable.** A comparison table against the simplest representation and a decision to retain or discard the added complexity.

### Task 7 · Define one biomedical question before testing

**Clinical work remains conditional.** The completed CRP study stays visible. Do not screen clinical fields for the most favorable result.

- [ ] First seek verified draw times, treatment order, CRP assay limits, fibrinogen units and linked particle measurements.
- [ ] If particle measurements become available, follow the [abundance comparison](raman_inflammation.md#can-particle-abundance-alone-explain-a-raman-gain).
- [ ] For an imaging question, verify the definition and units of the perfusion field, imaging time and missingness before selecting it.
- [ ] For metabolic or coagulation questions, document diabetes, medication, assay timing and treatment-related changes as relevant.
- [ ] Choose one question using measurement quality, biological rationale and expected precision. Record rejected options before examining associations.
- [ ] Specify the population, target, reference model, minimum useful improvement, adjustment variables and missing-data rules.
- [ ] Simulate the planned comparison under weak effects, no added information, unequal measurement noise and session drift.
- [ ] Obtain explicit authorization before evaluating new clinical outcomes. Keep labels out of feature selection for the measurement study.
- [ ] If authorized, fit feature selection and preprocessing inside training folds. Keep all samples and resampled copies of each participant together.
- [ ] Report all planned comparisons. Treat same-cohort follow-up as exploratory and seek independent replication.

**Deliverable.** A dated feasibility decision. Defer testing if timing, units or participant support cannot sustain the proposed interpretation.

### Task 8 · Assess whether deep learning is justified

**Requires evidence beyond the current 92 participants.** Document independent training data or convincing learning curves before expanding model capacity.

- [ ] Start with a low-dimensional linear representation and compare against fixed bands and ridge regression.
- [ ] Consider one small one-dimensional encoder for masked interval reconstruction only if it addresses an observed limitation.
- [ ] Compare mean pooling with a spatial model only if Task 3 supports the use of coordinates.
- [ ] Keep held-out participants outside pretraining, tuning, normalization and early stopping. Count independent participants when assessing sample size.
- [ ] Compare real and shuffled geometry with identical splits, training budgets and seeds. Report variation across seeds and participants.
- [ ] Stop if the extra model cannot improve the chosen measure reliably over the simpler comparator.

**Deliverable.** A documented reason to proceed or stop. No dependency changes form part of this checklist.

## Task 9 · Assemble the manuscript evidence

Start the figure ledger now. Decide whether a separate paper is justified after Task 5.
Keep the measurement question distinct from the existing LDL-C manuscript and state the cohort overlap.

| Figure | Content | Required evidence |
|---|---|---|
| 1 | Participant, sample, map and pixel flow | Reconciled exclusions and both spatial subsets |
| 2 | Spatial maps and masks | Fixed example selection rule, common scales and privacy review |
| 3 | Wavenumber profiles and distance curves | Tasks 1–2, with negative values and coverage |
| 4 | Direction, quality and variance components | Tasks 3–4, including unresolved technical effects |
| 5 | Band agreement and subset changes | Task 5, with common-pair comparisons |
| 6 | Existing CRP prediction and shuffled comparisons | [Saved clinical tables](raman_inflammation_results.md#do-real-coordinates-add-information), including unfavorable results |

- [ ] Link each table and figure to its calculation, inputs, software versions and seed. Record who checked each aggregate.
- [ ] Verify figures against saved numbers. Distinguish exploratory intervals, shuffled references and independently validated uncertainty estimates.
- [ ] Label axes in grid steps until physical spacing is verified. Distinguish normalized spectral shape from absolute concentration.
- [ ] Document the limits of a single collection and shared preparation. Avoid claims of longitudinal change or disease specificity.
- [ ] Check that no public artifact contains identifiable rows, filenames, dates of care or private paths.
- [ ] Review the [earlier scientific assessment](intra_disease_scientific_review.md) and prior decision history before drafting claims.
- [ ] Verify links, wording, output provenance and cohort counts. Record unresolved checks in the manuscript limitations.

**First handoff.** Deliver the Task 1 profiles, Task 2 variograms and Task 3 technical checks together.
Use those results to select the variance summaries for Task 4. Complete Task 5 before proposing any new clinical model.
