# R1 plan: sample position and the cohort difference

- **Date:** 2026-12-23
- **Superseded in part:** use `manuscript.md` for the edits and line numbers. Section 3 (evidence), the text of 5.1 and 5.2, and the reply 1.3 paragraph in Section 6 remain valid.
- **Status:** proposed. No `.tex` file, script, figure, or result file has been changed.
- **Comments addressed:** R1 general, 1.2, and 1.3. Also the question from Nikita: is the lower biological-to-glycerol ratio biological, or due to processing?
- **Files to change after approval:** `main_R1_red.tex`, `SI.tex`, `revision_note_R1.tex`, `../../scripts/analyze_glycerol_r1.py`, `../glycerol_analysis_report/glycerol_r1_results.json`, `DECISION_LOG.md`, and the PDFs in `../pdf_to_send/`.

## 1. Conclusion

The cohort difference is present in the data. We cannot separate it from sample position.

- Supported: "distributed, correlated spectral differences between cohorts, visible despite the glycerol background".
- Not supported: "a biological effect of stroke", or "processing is ruled out".

## 2. Decisions needed

| # | Decision | Recommendation |
|---|---|---|
| 1 | Report the sample-position result in the paper | Yes. Reviewer 1 asked about preparation variability (1.3). |
| 2 | Exclude controls 192--199 | No. Results would look better, but no reason was recorded. Report as a sensitivity check only. |
| 3 | Change the closing sentence of the graphical abstract ("Biological signal relative to a shared glycerol background is weaker in ischemic stroke.") | Yes. Replace "in ischemic stroke" with "in the stroke group". |
| 4 | Inform Nikita before submission | Yes. Nikita agreed before seeing the drift result. |

## 3. Evidence

All checks are post hoc. The unit is the participant ($n=147$). Paired stroke samples use the mean sample number.

### 3.1 Sample-number structure

Cohort follows four consecutive blocks. Medians are per participant.

| Block | n | Ratio, median (IQR) | Fitted glycerol scale | 1657 cm^-1 height |
|---|---|---|---|---|
| Controls 1--43 | 43 | 0.298 (0.141--0.468) | 0.91 | 101.1 |
| Stroke 44--191 | 71 | 0.085 (0.052--0.168) | 0.89 | 20.8 |
| Controls 192--199 | 7 | 0.043 (0.030--0.049) | 1.89 | 6.0 |
| Stroke 200--250 | 26 | 0.127 (0.074--0.269) | 1.25 | 48.4 |

- Numbers 82--88 and 193 are absent from the data.
- 91 of 95 stroke pairs have consecutive numbers. Pair agreement therefore cannot separate participant from position.
- Lag-1 rank correlation of the ratio within stroke: 0.43 (permutation p < 0.001).

### 3.2 Nikita's suggestions

| Suggestion | Result |
|---|---|
| Numbers follow blood draw | Partly. In controls, number and collection date correlate (rho = 0.78, n = 48). The seven late controls share dates with 27 earlier controls, so this is not one global order. Stroke dates are unavailable. |
| Cohorts are mixed in the numbering | Not supported. See 3.1. |
| Filters for 192--199 were rinsed better | Not supported. Their fitted glycerol scale is higher (1.89 vs 0.91, p = 0.034). |
| Cohorts were isolated in the same runs | Cannot be verified. |

Same-date comparison: late controls 0.043 vs earlier controls 0.346 (7 vs 27, p = 0.0013). Collection date does not explain the low values.

### 3.3 Cohort difference with and without a position term

| Test | All participants | Without controls 192--199 |
|---|---|---|
| Ratio, ROC-AUC | 0.718 | 0.792 |
| Stroke-to-control ratio, no position term (95% CI) | 0.48 (0.35--0.65) | 0.38 (0.28--0.52) |
| Same, smooth drift with sample number | 1.36 (0.72--2.57) | 0.41 (0.19--0.90) |
| Other covariance functions (Matern 3/2; squared exponential) | 1.50; 1.66 | 0.41; 0.39 |
| Circular-shift p | 0.25 | 0.11 |
| 21 windows with circular-shift p < 0.05, uncorrected | 1 | 9 |
| Whole-spectrum PLS-DA: balanced accuracy / ROC-AUC | 0.655 / 0.711 | 0.662 / 0.756 |

- Relative to the late controls, 17 of 21 windows change direction.
- PLS-DA trained on samples 1--191 (n = 114) and tested on 192--250 (7 controls, 26 stroke): ROC-AUC 0.17, 0.17, and 0.26 with 2, 3, and 5 fixed components.
- With age, sex, and acquisition group added, the drift model gives 1.37 (0.75--2.51), n = 144.

### 3.4 Methods to implement

- **Drift model:** log ratio = intercept + cohort + exponential covariance over sample number + independent noise. Fit by restricted maximum likelihood. Wald 95% CI.
- **Circular shift:** order participants by sample number, rotate the cohort sequence through all 147 positions, and compare the absolute rank difference.

### 3.5 Limits

- Only seven late controls and three block boundaries inform the drift estimate.
- Without the late controls, the estimate rests on one boundary (43/44).
- The result does not show that the cohorts are equal, and it does not prove a processing effect.
- The meaning of the sample number is not documented.

## 4. Changes to `main_R1_red.tex`

Use `\textcolor{violet}{...}` for new text, one per paragraph. Close and reopen any existing color span; do not nest colors. Line numbers refer to the version of 23 Dec 13:52. Each anchor was found exactly once.

### 4.1 Abstract (L133)

Replace:
> including after adjustment for age, sex, acquisition group, vascular comorbidities, and medication.

With:
> including after adjustment for age, sex, comorbidities, and medication.

Replace the last two sentences ("Participant-level Raman spectroscopy therefore detects ... before molecular interpretation.") with:
> Despite the glycerol background, EV-enriched fractions showed distributed, correlated cohort differences. Cohort followed sample-number blocks, and these differences were not separable from sample position; randomized processing and filter blanks are needed.

Length check: 250 words before and after.

### 4.2 Section 2.4 (L235), after "varied with instrument availability."

> Sample numbers formed four consecutive cohort blocks: controls 1--43, stroke 44--191, controls 192--199, and stroke 200--250. The relation between sample number and isolation order was not recorded. We therefore tested post hoc whether the cohort difference could be separated from sample position (Section~S14 of the SI).

### 4.3 Section 3.4 (L438), new paragraph after "...accounts for it."

> The cohort difference could not be separated from sample position. The seven controls numbered 192--199 had a lower median ratio (0.043) than the other controls (0.298) and the stroke participants (0.099). Within stroke, participants with neighboring sample numbers had similar ratios (lag-1 rank correlation 0.43). When we allowed for smooth drift with sample number, the stroke-to-control ratio was 1.36 (95\% CI 0.72--2.57), compared with 0.48 (0.35--0.65) without this term. Without the seven controls, it was 0.41 (0.19--0.90) with drift. We had no recorded reason to exclude them, so the primary analyses retain all participants (Table~S15 of the SI).

### 4.4 Section 3.4 (L450), after "Excess glycerol in stroke is therefore unlikely to explain the lower biological-to-glycerol ratio."

> This does not exclude differences in recovery, storage, or thawing, which could lower biological signal without changing glycerol.

### 4.5 Section 3.5 (L469), after "...whether composition also differs (Section~S14 of the SI)."

> The permutation tests assume that participants are exchangeable within sex and do not account for sample-number blocks. PLS-DA models with two, three, or five components, trained on samples 1--191 and tested on samples 192--250 (7 controls, 26 stroke participants), gave ROC--AUC 0.17--0.26. Cross-validated performance therefore does not show transfer across sample blocks.

### 4.6 Section 3.8 (L574), after "...cannot be attributed to fewer vesicles."

> Cohort was also nested in sample-number blocks, and isolation order was not recorded. The cohort difference was not detected after allowing for drift with sample number, so a preparation or storage effect cannot be excluded.

### 4.7 Conclusions (L584), after "...before attributing disease specificity."

> In particular, the cohort difference could not be separated from sample-number blocks. Future studies should randomize cohorts across isolation and measurement runs.

## 5. Changes to `SI.tex`

### 5.1 End of Section S14 (after the C--H paragraph, L649)

> \textbf{Sample position.} We ordered participants by sample number, using the mean for paired samples; 91 of 95 pairs had consecutive numbers. Control numbers followed collection date (Spearman $\rho=0.78$, $n=48$); stroke collection dates were unavailable. The seven controls numbered 192--199 had lower ratios than 27 earlier controls collected on the same dates (0.043 \textit{vs}.\ 0.346, $p=0.0013$), so collection date does not explain their low values. Their fitted glycerol scale was higher than in the other controls (1.89 \textit{vs}.\ 0.91, $p=0.034$).

> We modeled the log ratio with a cohort term and an exponential covariance over sample number, fitted by restricted maximum likelihood. Two other covariance functions gave stroke-to-control ratios of 1.50 and 1.66 with all participants, and 0.41 and 0.39 without the seven controls. We also shifted the cohort sequence circularly along the sample order, which preserves its blocks. The observed ratio difference was not unusual among the 147 shifts ($p=0.25$; $p=0.11$ without the seven controls). Under this test, 1 of 21 normalized windows had $p<0.05$ before multiplicity correction. Relative to the seven late controls, 17 of 21 windows changed direction. These analyses are post hoc. The drift estimate depends on few block boundaries and only seven late controls, so it does not show that the cohorts are equal.

### 5.2 New Table S15

Content: the table in 3.1. Caption:
> Biological-to-glycerol ratio by sample-number block. Values are participant medians; IQR: interquartile range.

## 6. Changes to `revision_note_R1.tex`

| Place | Change |
|---|---|
| R1 general (L126), end of the "Second" point | Add: "Cohort differences were distributed across several correlated bands, including four unsubtracted bands without a glycerol peak. We do not claim that they are independent of overall biological signal strength or of sample position." |
| Reply 1.2 (L142) | Replace "and the cohort difference remains when we analyze that signal directly" with "and the cohorts also differ when we analyze that signal directly, although this difference cannot be separated from sample position (Comment~1.3)". |
| Reply 1.2 (L142) | Change "Tables~S12--S14" to "Tables~S12--S15". |
| Reply 1.2 (L148) | After "so excess glycerol is unlikely to explain the result", add the sentence of 4.4. |
| Reply 1.2 "Limits" (L154) | Add the text of 4.6 inside the Section 3.8 quote. |
| Reply 1.3 (L164), before "Future studies should prepare..." | Add the paragraph below. |

> This comment also led us to examine sample order. Cohort followed four consecutive sample-number blocks, and isolation order was not recorded. After allowing for smooth drift with sample number, we no longer detected a cohort difference in the biological-to-glycerol ratio (stroke-to-control ratio 1.36, 95\% CI 0.72--2.57). We now report this in the Abstract, Sections~2.4, 3.4, 3.5, and 3.8, the Conclusions, and SI Section~S14 (Table~S15). We therefore do not attribute the spectral differences specifically to stroke.

## 7. Work order and checks

1. Add the sample-position checks to `analyze_glycerol_r1.py` and save them in `glycerol_r1_results.json`. **Check:** existing values stay identical, and new values match Section 3.
2. Edit `SI.tex`. **Check:** it compiles, and the new table is numbered S15.
3. Edit `main_R1_red.tex`. **Check:** it compiles, and the abstract has at most 250 words.
4. Edit `revision_note_R1.tex`. **Check:** every quote matches the manuscript text.
5. If decision 3 is approved, edit the graphical abstract source and its exports. **Check:** inspect the rendered figure.
6. Rebuild the three PDFs. **Check:** no errors or undefined references.
7. Add an entry to `DECISION_LOG.md`.

## 8. Open items

- Nikita's Overleaf comments have not been reviewed. They may change the passages above.
- Overleaf may hold newer text than the local files. Compare both versions before editing.
- Isolation order: co-authors credited with sample preparation may know it. If it is documented, revise 4.2, 4.6, and 5.1.
- Declaration on generative AI use, and `main_R1_black.tex`, remain open from the decision log.
