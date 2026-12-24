# Replies to the Overleaf comments from Nikita

- **Status:** applied on 2026-12-23. The changes are in the `.tex` files, in green.
- Each reply can be pasted into Overleaf after the new files are uploaded. "Change" points to the edit in `manuscript.md`.
- Comments are copied as written. Line numbers are those shown in Overleaf when the comments were made.
- SI section and table numbers in the replies are the **new** ones. The SI sections now follow their first citation in the main text. Section S14 is now S3, Table S4 is now S11, and Table S13 is now S5. The full map is in `DECISION_LOG.md`.

## Overview

| # | File, line | Topic | Outcome |
|---|---|---|---|
| C1 | main, 135 | "this" ratio | Accepted |
| C2 | main, 135 | Rewording of "normalization closure" | Accepted |
| C3 | main, 135 | Differences beyond the ratio | Partly: we stress "distributed", but cannot claim independence |
| C4 | main, 147 | "carbonyl-hydration" | Accepted, first suggestion |
| C5 | main, 235 | Rewording of the covariate sentence | Accepted |
| C6 | main, 286 | 21 windows and 12 ranges | Accepted, one detail differs |
| C7 | main, 286 | Table 3 or Table S4 (now S11) | Accepted |
| C8 | main, 383 | Residual spectra in the main text | Accepted |
| C9 | main, 452 | "fitted glycerol scale" | Accepted |
| C10 | SI, 587 | Reference for atmospheric O2 | Accepted |
| C11 | SI, 592 | "Residual bands" | Accepted |

## Main text

### C1 (line 135, Abstract)

**Comment:** "biological-to-glycerol?"

**Reply:** Yes. "This ratio" now reads "the biological-to-glycerol ratio".

**Change:** M1.

### C2 (line 135, Abstract)

**Comment:** "might be more spectroscopist-friendly this way, provided i did not change the meaning"

**Reply:** Thank you, the meaning is the same. I kept your wording.

**Change:** M1.

### C3 (line 135, Abstract)

**Comment:** "so the differences between control and stroke are not only confined to different biological-to-glycerol ratio? if so, i would highlight it more in the abstract"

**Reply:** Many bands differ, so the abstract now says "distributed, correlated cohort differences". But we cannot say that they go beyond the ratio. After adjustment for the ratio, none of the 21 windows remains associated with stroke (smallest q = 0.79). This adjustment may also remove real differences, because the ratio uses four of the windows.

There is also a new limit. Sample numbers follow cohort blocks: controls 1–43, stroke 44–191, controls 192–199, stroke 200–250. When we allow for smooth drift with sample number, we no longer detect a cohort difference (stroke-to-control ratio 1.36, 95% CI 0.72–2.57). Better rinsing does not explain samples 192–199, because their glycerol signal is higher, not lower. I therefore added this limit to the abstract and did not write that the effect is biological.

The evidence is in Section 3.4 of the main text and in SI Section S3 (Table S7).

**Change:** M1, M4, M8–M12, S4.

### C4 (line 147, Introduction)

**Comment:** "this term is unclear. did you mean "hydration-sensitive carbonyl vibrations", "vibrations of hydrated carbonyls in lipids", or sth else?"

**Reply:** I meant your first option. The sentence now reads: "Vibrations of lipids [czamara2015], including hydration-sensitive carbonyl vibrations [dreier2019], and of nucleic acids [hobro2007] can occupy overlapping spectral regions..."

**Change:** M2.

### C5 (line 235, Section 2.4)

**Comment:** "maybe more spectroscopist-friendly"

**Reply:** I agree and kept your wording. I only added the symbol α_i after "fitted glycerol scale", to link it to Equation 1.

**Change:** M3.

### C6 (line 286, Section 2.7)

**Comment:** "maybe explain more explicitly? 21 windows were chosen based on the EV spectra without glycerol subtraction and used for analysis, whereas 12 windows were chosed based on spectra after subtractin and used for biochemical assignements"

**Reply:** Done. The section now starts with the two sets and their purposes: 21 windows from the spectra before subtraction for the cohort comparison, and 12 broader ranges for biochemical assignment.

One detail differs from your summary. I did not write that the 12 ranges were chosen after subtraction, because two of them (810–900 and 1058–1100 cm⁻¹) kept no stable band. The text says that the ranges were guided by published assignments, that we then *tested* them after subtraction, and that we did not change them after this test. Please correct me if you used the subtracted spectra to set the ranges.

**Change:** M5.

### C7 (line 286, Section 2.7)

**Comment:** "shouldn't this be table S4?"

**Reply:** Yes. The 21 windows are now linked to that table, which is Table S11 after the SI was reordered. Table 3 is cited only for the 12 assignment ranges.

**Change:** M5.

### C8 (line 383, Figure 1 caption)

**Comment:** "i would definitely show the residual spectra in the main text as well, somewhere close to this location"

**Reply:** I agree. The residual spectra move from the SI to the main text as the new Figure 3, in the same section. I placed them after Figure 2, because Figure 2 introduces the glycerol background. The figure shows both subtractions (empirical template and laboratory glycerol). Later figures are renumbered, so the old Figures 3–6 are now Figures 4–7.

**Change:** M6, S3, N4.

### C9 (line 452, Section 3.4)

**Comment:** "could you explain "fitted glycerol scale"?"

**Reply:** It is α_i in Equation 1: the factor by which we multiply the glycerol template to match the glycerol bands of one spectrum. A larger value means more glycerol signal in the measured area. It is not a concentration. The definition is now in Section 2.4, with a short reminder here.

**Change:** M3, M8.

## Supporting Information

### C10 (line 587, Section S14, now S3)

**Comment:** "need a ref to support, e.g., doi: 10.3390/molecules25102274"

**Reply:** Added (Signorile et al., Molecules 2020). I checked the paper: it assigns a sharp peak at 1555 cm⁻¹ to atmospheric O₂ in the optical path of the spectrometer. I cite it at all four places where we mention O₂, two in the SI and two in the main text. We keep "may contribute", because we did not measure the O₂ signal separately.

**Change:** S1, M7, B1.

### C11 (line 592, caption of Table S13, now S5)

**Comment:** "could we clarify where these bands come from? what does "residual band" mean?"

**Reply:** A residual band is a peak that remains after we subtract the fitted glycerol spectrum from a participant spectrum. It can come from biological material or from imperfect glycerol subtraction, which is why we tested two glycerol spectra. The caption and the text of Section S3 now say this.

**Change:** S2.

## Other points on your direct edits

I kept your other wording edits, with these exceptions:

- **Section 2.7:** "adjusted **by** partial Spearman correlation for age and sex", not "for", because partial correlation is the method.
- **Section 2.7:** "the position agreed", not "was agreed".
- **Section 2.4:** "hydrogen phosphate and dihydrogen phosphate ions" instead of "hydrophosphate and dihydrophosphate ions".
- **SI Section S3 (formerly S14):** I restored "We chose these windows after inspecting the spectra, so performance may be optimistic", because it states a real limitation. Do you agree?
- **Abstract:** it had grown to 276 words, so I shortened it to 250.
