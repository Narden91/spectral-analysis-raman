# Final R1 plan: comments from Nikita and sample position

- **Date:** 2026-12-23
- **Status:** applied on 2026-12-23, including N8 (new author), confirmed by Emanuele on 2026-12-24. D4 is resolved in the log entry of the same date.
- **Numbering:** this plan uses the old SI numbers. The SI was reordered when the plan was applied; see the map in `DECISION_LOG.md`.
- **Covers:** 11 Overleaf comments (9 on `main_R1_red.tex`, 2 on `SI.tex`), corrections to recent direct edits, and the sample-position result.
- **Related notes:** `OVERLEAF_COMMENTS_NIKITA.md` (comments), `comments_reply.md` (replies), `R1_SAMPLE_POSITION_PLAN.md` (evidence in its Section 3). This plan replaces Sections 4--7 of the sample-position plan.
- **Line numbers:** from the local files after the colors were removed. Each quoted anchor occurs exactly once.
- **Rule for every edit:** change only the quoted text. Do not rewrite the text around it, and mark new text with `\textcolor{green}{...}` (requested by Emanuele on 2026-12-23).

## 1. Decisions for Emanuele

| # | Decision | Planned answer |
|---|---|---|
| D1 | Report that cohort cannot be separated from sample position | Yes. It answers C3 and Reviewer 1, Comment 1.3. |
| D2 | Exclude controls 192--199 | No. No reason was recorded. Report as a sensitivity check. |
| D3 | Move the residual figure from the SI to the main text as Figure 3 (C8) | Yes, requested in C8 ("close to this location"). Figures 3--6 become 4--7. |
| D4 | How the 12 ranges of Table 3 were chosen (C6) | Ask Nikita. The proposed text says they were *tested* after subtraction, which is verified. |
| D5 | Restore the SI sentence deleted from Section S14 | Yes. It discloses a limitation. |
| D6 | New author Hanna Maltanava and new funding text | Confirm with all authors, and check the journal rule for author changes during revision. |
| D7 | Graphical abstract: replace "weaker in ischemic stroke" with "weaker in the stroke group" | Yes. |

## 2. Map of comments to edits

| Comment | Place | Edit |
|---|---|---|
| C1 "this" ratio | Abstract | M1 |
| C2 rewording of "normalization closure" | Abstract | M1 (accepted) |
| C3 differences beyond the ratio | Abstract, 3.4, 3.8, 4 | M1, M8--M12, S4 |
| C4 "carbonyl-hydration" | Introduction | M2 |
| C5 rewording of the covariate sentence | 2.4 | Accepted, plus M3 |
| C6 21 windows and 12 ranges | 2.7 | M5 |
| C7 Table 3 or Table S4 | 2.7 | M5 |
| C8 residual spectra in the main text | 3.2 | M6, S3 |
| C9 "fitted glycerol scale" | 2.4, 3.4 | M3, M8 |
| C10 reference for atmospheric O2 | SI S11, S14; main 3.2, 3.4 | S1, M7, B1 |
| C11 "residual bands" | SI Table S13 | S2 |

## 3. Edits to `main_R1_red.tex`

### M1. Abstract (L135) -- C1, C2, C3

The abstract now has 276 words. The version below has 250. It keeps Nikita's wording for C2 and names the ratio for C1.

<!-- abstract-start -->
> Raman spectroscopy provides a label-free vibrational profile of extracellular-vesicle (EV)-enriched biofluid fractions. These fractions are heterogeneous, preparation residues can overlap biological bands, and treating spatial spectra as independent observations inflates apparent precision. We obtained Raman profiles from 97 participants with ischemic stroke and 50 controls, using one median spectrum per participant across the fingerprint and C--H stretching regions. A glycerol background, probably from ultrafiltration membranes, accounted for about 90% of the positive fingerprint area. Biological signal remained detectable without background subtraction: at least one of four bands not overlapping glycerol bands (1156, 1525, 1657, and 1744 cm^-1) exceeded three noise standard deviations in 129 of 147 participants. The biological-to-glycerol intensity ratio was lower in stroke (receiver operating characteristic area under the curve [ROC--AUC] 0.718), including after adjustment for age, sex, comorbidities, and medication. All 21 curated windows of the unsubtracted spectra differed between cohorts after false-discovery-rate correction (|r|=0.202--0.465), largely reflecting the biological-to-glycerol ratio and the redistribution of relative spectral intensities resulting from normalization. In this unmatched, age- and sex-imbalanced cohort, whole-spectrum partial least-squares discriminant analysis achieved modest separation (ROC--AUC 0.711, p=0.005); post hoc fingerprint windows gave similar separation with or without glycerol subtraction (ROC--AUC 0.733 and 0.741). Within stroke, no spectral feature survived multiplicity correction for clinical outcomes, and cross-validated R^2 was negative for all Montreal Cognitive Assessment endpoints. Despite the glycerol background, EV-enriched fractions showed distributed, correlated cohort differences. Cohort followed sample-number blocks, and these differences were not separable from sample position; randomized processing and filter blanks are needed.
<!-- abstract-end -->

Removed to save words: the two wavenumber ranges, the balanced accuracy (still in Section 3.5), and "acquisition group" (still in Section 3.4).

### M2. Introduction (L147) -- C4

- **Replace:** "Lipid \cite{czamara2015}, carbonyl-hydration \cite{dreier2019}, and nucleic-acid \cite{hobro2007} vibrations can occupy"
- **With:** "Vibrations of lipids \cite{czamara2015}, including hydration-sensitive carbonyl vibrations \cite{dreier2019}, and of nucleic acids \cite{hobro2007} can occupy"
- **Why:** Dreier et al. studied the hydration and orientation of lipid carbonyl groups. They used sum-frequency generation, not Raman, so the sentence must not call it a Raman result.

### M3. Section 2.4 (L235, L245) -- C5, C9

- L235: keep Nikita's sentence. Change "the fitted glycerol scale" to "the fitted glycerol scale ($\alpha_i$ in \cref{eq:glycerol})".
- L245: replace "$\alpha_i$ is a fitted scale" with:
> $\alpha_i$ is the fitted glycerol scale, that is, the factor by which the template is multiplied to match the glycerol bands of spectrum $i$

- L245, add after that sentence:
> A larger $\alpha_i$ means more glycerol signal in the measured area. It is not a glycerol concentration.

### M4. Section 2.4 (L237), after "varied with instrument availability." -- sample position

> Sample numbers formed four consecutive cohort blocks: controls 1--43, stroke 44--191, controls 192--199, and stroke 200--250. The relation between sample number and isolation order was not recorded. We therefore tested post hoc whether the cohort difference could be separated from sample position (Section~S14 of the SI).

### M5. Section 2.7 (L285) -- C6, C7

- **Replace the first sentence** ("To compare stroke and control samples ... peak-detection cutoff.") with:
> We used two sets of spectral intervals for different purposes. For the cohort comparison, we curated 21 Raman windows (Table~S4 of the SI) from the spectra before glycerol subtraction. We chose them by visual inspection of the group-mean and participant-level spectra, guided where possible by published band positions, rather than by an automated peak-detection cutoff. For biochemical assignment, we used the 12 broader fingerprint ranges of \cref{tab:raman_bands} and tested whether each range retained a band after glycerol subtraction.

- **Replace** "The windows describe the spectra before glycerol subtraction, so we identify them by position only. Biochemical assignments follow \cref{tab:raman_bands}, which reports whether each range retained a band after glycerol subtraction." **with:**
> Because the 21 windows include glycerol, we identify them by position only.

### M6. Section 3.2, new Figure 3 after `fig:glycerol_signal` (L399) -- C8

- Move `figures/glycerol_residuals.pdf` from the SI. Keep the label `fig:glycerol_residuals`.
- **Caption:**
> Spectra before and after glycerol subtraction (control, $n=50$; stroke, $n=97$). (A) Empirical glycerol template and laboratory glycerol, each multiplied by its median fitted scale. (B, C) Median residual spectra after subtraction of the empirical template (B) or laboratory glycerol (C); shading shows the interquartile range. The template in (B) is zero at 1142--1175 and 1515--1788~\si{\per\centi\metre}, so those ranges are unsubtracted.

- **L389, replace** "Glycerol subtraction also left a band near 1438~\si{\per\centi\metre} with either the empirical or the laboratory template." **with:**
> Bands near 1438, 1658, and 1742~\si{\per\centi\metre} remained after subtraction of either glycerol spectrum and were weaker in stroke (all $p\le0.0016$; \cref{fig:glycerol_residuals}).

- **Figure numbers:** PCA becomes Figure 4, band effects Figure 5, classification Figure 6, and clinical analyses Figure 7. `\cref` updates by itself in the main text. Hard-coded numbers are listed in S3 and N4.

### M7. Sections 3.2 (L403) and 3.4 (L443) -- C10

Add `\cite{signorile2020}` after "Atmospheric O$_2$ may also contribute at 1555~\si{\per\centi\metre}" and after "atmospheric O$_2$ may contribute to the latter".

### M8. Section 3.4 (L451) -- C9, C3

- **Replace** "We detected no cohort difference in the fitted glycerol scale (stroke-to-control ratio 1.08," **with** "We detected no cohort difference in the fitted glycerol scale ($\alpha_i$, the amount of glycerol signal relative to the template; stroke-to-control ratio 1.08,".
- **After** "Excess glycerol in stroke is therefore unlikely to explain the lower biological-to-glycerol ratio." **add:**
> This does not exclude differences in recovery, storage, or thawing, which could lower biological signal without changing glycerol.

### M9. Section 3.4 (L439), new paragraph after "...accounts for it." -- C3

> The cohort difference could not be separated from sample position. The seven controls numbered 192--199 had a lower median ratio (0.043) than the other controls (0.298) and the stroke participants (0.099). Within stroke, participants with neighboring sample numbers had similar ratios (lag-1 rank correlation 0.43). When we allowed for smooth drift with sample number, the stroke-to-control ratio was 1.36 (95\% CI 0.72--2.57), compared with 0.48 (0.35--0.65) without this term. Without the seven controls, it was 0.41 (0.19--0.90) with drift. We had no recorded reason to exclude them, so the primary analyses retain all participants (Table~S15 of the SI).

### M10. Section 3.5 (L470), after "...whether composition also differs (Section~S14 of the SI)." -- C3

> The permutation tests assume that participants are exchangeable within sex and do not account for sample-number blocks. PLS-DA models with two, three, or five components, trained on samples 1--191 and tested on samples 192--250 (7 controls, 26 stroke participants), gave ROC--AUC 0.17--0.26. Cross-validated performance therefore does not show transfer across sample blocks.

### M11. Section 3.8 (L575), after "...cannot be attributed to fewer vesicles." -- C3

> Cohort was also nested in sample-number blocks, and isolation order was not recorded. The cohort difference was not detected after allowing for drift with sample number, so a preparation or storage effect cannot be excluded.

### M12. Conclusions (L585), after "...before attributing disease specificity." -- C3

> In particular, the cohort difference could not be separated from sample-number blocks. Future studies should randomize cohorts across isolation and measurement runs.

### M13. Corrections to recent edits

| Line | Now | Change to | Reason |
|---|---|---|---|
| 240 | "hydrophosphate and dihydrophosphate ions" | "hydrogen phosphate and dihydrogen phosphate ions" | Standard names |
| 291 | "adjusted for partial Spearman correlations for age and sex" | "adjusted by partial Spearman correlation for age and sex" | The current text changes the method |
| 293 | "the position was agreed, but" | "the position agreed but" | Grammar |

## 4. Edits to `SI.tex`

### S1. Atmospheric O2 (L360, L587) -- C10

Add `\cite{signorile2020}` after "ambient atmospheric O$_2$ stretching near 1555~\si{\per\centi\metre}" (Section S11) and after "atmospheric O$_2$ may contribute to it" (Section S14).

### S2. "Residual bands" (L585, L592) -- C11

- **L585, start of the paragraph, add:**
> The residual spectrum is what remains after the fitted glycerol spectrum is subtracted, $R_i=S_i-\alpha_iG$. A residual band is a local maximum in this spectrum. It can come from biological material or from a mismatch between the glycerol spectrum and the glycerol in the sample. We therefore compared two glycerol spectra.

- **L592, replace the start of the caption** ("Residual bands in the assigned ranges of Table~3 of the main text after subtraction of the empirical template or laboratory glycerol") **with:**
> Bands that remained in the assigned ranges of Table~3 of the main text after the fitted glycerol spectrum was subtracted from each participant spectrum (residual bands). Subtraction used either the empirical template or laboratory glycerol

- In the same caption, replace "to fit $\alpha_i$" with "to fit the glycerol scale $\alpha_i$".

### S3. Residual figure moves to the main text (L554, L585, L617--L623) -- C8

- Remove the figure environment. Replace both `\cref{fig:glycerol_residuals}` with "Figure~3" of the main text, and keep the panel letters.
- L137: "Figure~5" becomes "Figure~6". L248: "Figure~6D" becomes "Figure~7D".

### S4. End of Section S14 (after L649) -- C3

Add the two "Sample position" paragraphs and Table S15 from Sections 5.1 and 5.2 of `R1_SAMPLE_POSITION_PLAN.md`, unchanged.

### S5. Restore a deleted sentence (L625)

After "...1625--1765~\si{\per\centi\metre}." and before "All models exceeded", restore:
> We chose these windows after inspecting the spectra, so performance may be optimistic.

## 5. Edits to `cas-refs.bib` (B1) -- C10

```bibtex
@article{signorile2020,
  title={Monitoring the Reactivity of Formamide on Amorphous {SiO$_2$} by In-Situ {UV-Raman} Spectroscopy and {DFT} Modeling},
  author={Signorile, Matteo and Pantaleone, Stefano and Balucani, Nadia and Bonino, Francesca and Martra, Gianmario and Ugliengo, Piero},
  journal={Molecules},
  volume={25},
  number={10},
  pages={2274},
  year={2020},
  doi={10.3390/molecules25102274}
}
```

Checked: the paper assigns a sharp peak at 1555 cm^-1 to the O=O stretch of atmospheric O2 in the optical path. It used 266 nm excitation; our study used 785 nm. The reference supports the band position, not its size in our spectra.

## 6. Edits to `revision_note_R1.tex`

| # | Line | Change |
|---|---|---|
| N1 | 126 | At the end of the "Second" point, add: "Cohort differences were distributed across several correlated bands, including four unsubtracted bands without a glycerol peak. We do not claim that they are independent of overall biological signal strength or of sample position." |
| N2 | 142 | Replace "and the cohort difference remains when we analyze that signal directly" with "and the cohorts also differ when we analyze that signal directly, although this difference cannot be separated from sample position (Comment~1.3)". Change "added Figure~2" to "added Figures~2 and~3", and "Tables~S12--S14" to "Tables~S12--S15". |
| N3 | 148, 154 | After "so excess glycerol is unlikely to explain the result", add the sentence of M8. Add the text of M11 inside the Section 3.8 quote. |
| N4 | 189, 225, 231 | "Figure~6A" becomes "Figure~7A"; "Figures~1 and~4" becomes "Figures~1 and~5"; "Figure~6" caption becomes "Figure~7". Keep "former Figure~5A". |
| N5 | 164 | Before "Future studies should prepare...", add the reply 1.3 paragraph from Section 6 of `R1_SAMPLE_POSITION_PLAN.md`. |
| N6 | 225 | Replace the first sentence of the Section 2.7 quote with the text of M5. |
| N7 | 237 | Update the reference counts after `signorile2020` is added (41 references, 12 added during revision). |
| N8 | 94--96 | Add Hanna Maltanava if D6 is confirmed. |

Then compare every quote in the note with the manuscript. Nikita's direct edits may have changed other quoted sentences.

## 7. Work order and checks

1. Emanuele approves the planned answers to D1--D3, D5, and D7. D4 and D6 do not block the other edits.
2. Add the sample-position checks to `../../scripts/analyze_glycerol_r1.py`. **Check:** existing JSON values stay identical; new values match the evidence tables.
3. Edit `cas-refs.bib`, `SI.tex`, then `main_R1_red.tex`. **Check:** both compile without errors or undefined references; Table S15 and Figure 3 have the right numbers.
4. **Check:** the compiled abstract has at most 250 words.
5. Edit `revision_note_R1.tex`. **Check:** all quotes, figure numbers, and table numbers match.
6. Edit the graphical abstract if D7 is approved. **Check:** inspect the rendered figure.
7. Rebuild the three PDFs and inspect the pages with new figures and tables.
8. Add an entry to `DECISION_LOG.md`.
9. Post the replies from `comments_reply.md` in Overleaf, then resolve the comments.

## 8. Open items

- **Marked version for the reviewers:** the files no longer show changes. The colored files before these edits are in `../archive/colored_R1_2026-12-23/`. After the edits, make a marked version by comparing the original submission with the final file (for example with `latexdiff`). This replaces the red file and `main_R1_black.tex`.
- Isolation order is unknown. Co-authors credited with sample preparation may know it. If it is documented, revise M4, M9, M11, and S4.
- The former blue statements (control eligibility, sex labels, shared preparation): Nikita wrote that they "seem okay". The other authors have not confirmed them.
- The declaration on generative AI use remains open.
