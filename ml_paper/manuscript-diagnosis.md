# Manuscript review, 12 December 2026

The authors still need to choose a journal and confirm competing interests. Check the laboratory units, fasting status, collection timing, LDL-C assay and independent preparation steps against the study records. The manuscript states the limits of the available records. Check the journal's data and code requirements against the access terms at lines 540–541.

## Claims and evidence

Line numbers refer to the revised main.tex. The review used aggregate results and the supplement. We did not rerun participant analyses.

| Question | Methods | Results | Interpretation |
|---|---|---|---|
| Can we match repeats and reproduce the spectral contribution? | 253–269 | 321–323, 360 | 516–518, 533. Agreement in 88 pairs depends on the measure. |
| Does adding paired scores reduce LDL-C prediction error? | 160–170, 233–246 | 408–414, 468 | 520, 533. Error rose on the primary split. Two additional splits favored paired scores. |
| Do the intervals meet the coverage criterion? | 248–251 | 473–477 | 520. Two primary checks failed. Interpret the intervals descriptively. |
| What changed for secondary outcomes? | 168, 236 | 436 | 524. HDL-C and triglyceride prediction errors fell relative to covariates alone. Fixed bands did better. |

## Changes approved and applied

| Original wording or problem | Revision |
|---|---|
| Abstract compared secondary reductions with fixed bands | Named covariates alone as the baseline and reported the fixed-band comparison separately. |
| Abstract pooled 32 of 34 coverage checks | Reported 15 of 17 for the primary comparison. Results retain both comparisons. |
| Methods implied a general interpretation of the variance ratio | Stated assumptions and explained how shared preparation and offsets affect interpretation. |
| One-sample analysis appeared to discard training pairs | Specified which steps used sample A. Checked cohort.py lines 473–483 and nested_cv.py lines 1068–1079. |
| Retrieval rule left ties ambiguous | Defined fractional credit using metrics.py lines 154–169. |
| Results inferred ranking from calibration slopes | Reported slopes and their distance from one. |
| Discussion described increases in lipid levels | Described changes in prediction error. |
| Conclusion mixed the prediction and repeat samples | Distinguished 92 participants from the 88 pairs. |

## Checklist

Each yes scores one point. Each partial score counts as half. These are editorial judgments, separate from journal acceptance criteria.

| Section | Items and evidence | Score |
|---|---|---|
| Abstract | 1–4 yes. Line 76 gives the question, paired method, estimates and scope. | 4/4 |
| Introduction | 5–8 yes. Lines 90–100 distinguish measurements of fractions from circulating lipids and separate agreement from prediction. | 4/4 |
| Related work | 9–12 yes. Lines 90–100 and 522 compare serum and fraction studies, repeated measurements and sources of disagreement. | 4/4 |
| Methods | 13 partial. Lines 117–138 document collection and processing, with gaps at 526. 14 yes, lines 172–197. 15 partial. Lines 236–251 give the design, but code access requires a request. 16 yes, lines 163–168 and 240–271. | 3/4 |
| Results and Discussion | 17–18 yes, lines 321–360 and 408–477. 19 yes, line 522. 20–21 yes, lines 520–528 distinguish observations from possible explanations. | 5/5 |
| Conclusion | 22–25 yes. Line 533 answers both questions within the cohort and introduces no new result. | 4/4 |
| Writing | 26 partial. Line 238 combines several sensitivity analyses. 27–28 yes, lines 96–100 and 516–533. 29 partial. Citation keys and central estimates checked, full references and raw data not independently verified. 30 yes, lines 76 and 533. | 4/5 |
| Total | Four partial scores | 28/30 |

The wording scan found the same two context-specific terms before and after revision. Line 117 names the stroke center. Line 136 describes a physical temperature.
