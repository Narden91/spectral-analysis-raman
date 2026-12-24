# Overleaf comments from Nikita Belko

- **Source:** seven screenshots of the Overleaf project, shared by Emanuele.
- **Documents:** `main_R1_red.tex` (Comments 1--9) and `SI.tex` (Comments 10--11). No comments on `revision_note_R1.tex` were in the screenshots.
- **Date of comments:** 23 December 2026, 8:16 pm to 9:45 pm.
- **Count:** 11 comments, all shown as open. The end of Comment 8 was hidden in the screenshot and was supplied by Emanuele.
- **Line numbers:** from the local `.tex` files, which already contain Nikita's Overleaf edits. They match the line numbers visible in the screenshots. After the text colors were removed, main-text lines after 242 are one lower in the local file.
- Comment text is copied as written. "Highlighted text" is the passage marked in Overleaf. LaTeX color commands are removed from the quotes.

## Overview

| # | Time | Line | Section | Topic |
|---|---|---|---|---|
| 1 | 8:16 pm | 135 | Abstract | Name the ratio |
| 2 | 8:19 pm | 135 | Abstract | Check a rewording |
| 3 | 8:21 pm | 135 | Abstract | Differences beyond the ratio |
| 4 | 8:27 pm | 147 | 1 Introduction | Unclear term |
| 5 | 8:45 pm | 235 | 2.4 Raman acquisition | Check a rewording |
| 6 | 9:04 pm | 286 | 2.7 Raman band comparison | Explain 21 windows and 12 ranges |
| 7 | 9:17 pm | 286 | 2.7 Raman band comparison | Table reference |
| 8 | 9:24 pm | 383 | 3.2, Figure 1 caption | Show residual spectra in the main text |
| 9 | 9:45 pm | 452 | 3.4 Cohort-dependent differences | Explain a term |
| 10 | 9:29 pm | SI 587 | SI S14 | Reference for atmospheric O2 |
| 11 | 8:54 pm | SI 592 | SI S14, Table S13 caption | Explain "residual bands" |

## Comments on the main text

### Comment 1 (line 135, Abstract)

- **Comment:** "biological-to-glycerol?"
- **Highlighted text:** "this"
- **Context:** "All 21 curated windows of the unsubtracted spectra differed between cohorts after false-discovery-rate correction (|r|=0.202--0.465), largely reflecting **this** ratio and the redistribution of relative spectral intensities resulting from normalization."

### Comment 2 (line 135, Abstract)

- **Comment:** "might be more spectroscopist-friendly this way, provided i did not change the meaning"
- **Highlighted text:** "the redistribution of relative spectral intensities resulting from normalization"
- **Context:** same sentence as Comment 1.
- **Text before Nikita's edit:** "normalization closure"

### Comment 3 (line 135, Abstract)

- **Comment:** "so the differences between control and stroke are not only confined to different biological-to-glycerol ratio? if so, i would highlight it more in the abstract"
- **Highlighted text:** "Participant-level Raman spectroscopy therefore detects biological signal and cohort differences in EV-enriched fractions despite a dominant glycerol background."

### Comment 4 (line 147, Introduction)

- **Comment:** "this term is unclear. did you mean "hydration-sensitive carbonyl vibrations", "vibrations of hydrated carbonyls in lipids", or sth else?"
- **Highlighted text:** "carbonyl-hydration"
- **Context:** "Lipid [czamara2015], **carbonyl-hydration** [dreier2019], and nucleic-acid [hobro2007] vibrations can occupy overlapping spectral regions alongside protein and carotenoid bands, and preprocessing or normalization procedures may alter their relative intensities."

### Comment 5 (line 235, Section 2.4)

- **Comment:** "maybe more spectroscopist-friendly"
- **Highlighted text:** "we adjusted the glycerol analyses for acquisition group to reduce the influence of acquisition-related variability"
- **Context:** "Because the fitted glycerol scale differed between these groups, **[highlighted text]** (Section S14 of the SI)."
- **Text before Nikita's edit:** "we used the acquisition group as a covariate in the glycerol analyses"

### Comment 6 (line 286, Section 2.7)

- **Comment:** "maybe explain more explicitly? 21 windows were chosen based on the EV spectra without glycerol subtraction and used for analysis, whereas 12 windows were chosed based on spectra after subtractin and used for biochemical assignements"
- **Highlighted text:** "Raman windows"
- **Context:** "To compare stroke and control samples at the level of individual spectral features, 21 **Raman windows** were curated by visual inspection of the group-mean and participant-level spectra, anchored where possible to published EV and biological Raman assignments (Table 3), rather than by an automated peak-detection cutoff."

### Comment 7 (line 286, Section 2.7)

- **Comment:** "shouldn't this be table S4?"
- **Highlighted text:** `\cref{tab:raman_bands}` (Table 3)
- **Context:** same sentence as Comment 6: "...anchored where possible to published EV and biological Raman assignments (**Table 3**)..."

### Comment 8 (line 383, Figure 1 caption, `fig:subject_spectra`)

- **Comment:** "i would definitely show the residual spectra in the main text as well, somewhere close to this location"
- **Highlighted text:** "Participant-level mean Raman profiles of circulating EV-enriched fractions"
- **Related figure:** the residual spectra are now in the SI (`figures/glycerol_residuals.pdf`, `fig:glycerol_residuals`, Section S14).

### Comment 9 (line 452, Section 3.4)

- **Comment:** "could you explain "fitted glycerol scale"?"
- **Highlighted text:** "fitted glycerol scale"
- **Context:** "Second, both cohorts share the glycerol background. We detected no cohort difference in the **fitted glycerol scale** (stroke-to-control ratio 1.08, 95% CI 0.77--1.29, p=0.60), although this interval does not establish equality."
- **Related definition:** the scale is alpha_i in Equation 1 (Section 2.4, line 244).

## Comments on the Supporting Information

### Comment 10 (`SI.tex`, line 587, Section S14)

- **Comment:** "need a ref to support, e.g., doi: 10.3390/molecules25102274"
- **Highlighted text:** "and atmospheric O2 may contribute"
- **Context:** "The band near 1555 cm^-1 was higher in stroke with both spectra, **and atmospheric O2 may contribute** to it (Section S11)."

### Comment 11 (`SI.tex`, line 592, caption of Table S13, `tab:glycerol_ranges`)

- **Comment:** "could we clarify where these bands come from? what does "residual band" mean?"
- **Highlighted text:** "Residual bands"
- **Context:** "**Residual bands** in the assigned ranges of Table 3 of the main text after subtraction of the empirical template or laboratory glycerol (50 controls, 97 stroke participants)."
