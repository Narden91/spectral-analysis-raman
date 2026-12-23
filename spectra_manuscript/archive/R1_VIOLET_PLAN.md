# R1 violet revision plan: glycerol background, biological signal, C-H region

**Active plan: Section 7 (consistency round, 2026-12-23), awaiting approval. Sections 1-6 are history.**

Status: executed on 2026-12-22 with changes. **The numbers and draft text below are superseded** by `glycerol_analysis_report/glycerol_r1_results.json` and the `.tex` files; see `DECISION_LOG.md`. In particular, the statement that the residual score loses its cohort association after load adjustment holds only for the two-component model. This plan replaces Sections 1, 2, 5, 6 and 7 of `../plan_revision.md` where they differ. The 21-window table in its Section 3.1 stays useful as a reference.

## 1. The argument the paper should make

1. Residual glycerol, probably from the Amicon filter, dominates the spectra (median 90.0% of positive fingerprint area).
2. Biological signal is still detectable. It appears **without any subtraction** in bands where glycerol has no peak.
3. That biological signal is weaker in stroke relative to glycerol. This holds after adjustment for age, sex and acquisition mode.
4. The data do not show a change in EV composition. The fingerprint residual score loses its cohort association after adjustment for signal load.

Wording: write "biological (EV, lipoprotein or other co-isolate) signal". SEC does not exclude co-isolates, so "EV-specific" is not supported.

## 2. What the recheck found

Source: read-only recomputation from `data/preprocessed` on 2026-12-22. These are scratch results until the script in Step 1 reproduces them.

| Item | Email or report | Recheck | Consequence |
|---|---|---|---|
| Glycerol area share | 90.0% (IQR 75.4-95.7), 9 spectra >100%, max 105.3% | Same, if the floor set is ranked on Table S4 **window means** | Use and state this definition. Single-channel ranking gives 89.1% and 5 spectra. |
| Scale alpha, stroke/control | 1.076, p = 0.60, "flat", "invariant" | 1.076, p = 0.60, but 95% CI 0.76-1.27 | "No detected difference" only. |
| Alpha and acquisition mode | Not in the report | Control medians 0.56 (FP) and 1.36 (SS). With age, sex and mode: r = -0.19, p = 0.025 | Remove "invariant" and "internal standard". |
| Biological/glycerol ratio | AUC 0.719 | 0.718. By mode: 0.703 (FP), 0.722 (SS). Adjusted for age, sex, mode: r = -0.368, p = 1.0e-5 | This ratio carries the cohort claim. |
| Unsubtracted 1657 height | Not reported | Adjusted for age, sex, mode: r = -0.336, p = 6.4e-5 | Independent of the subtraction. |
| Spatial rho, 851-1060 / 851-1657 / 1440-1657 | 0.951 / 0.238 / 0.496 | 0.956 / 0.290 / 0.494 (window means) | Say "weakly coupled", not "decoupled". |
| Residual score after load adjustment | p = 0.37 | p = 0.51 (different load definition) | Same conclusion. |
| SNV first, correlation with alpha | 0.04 | -0.05 | Same conclusion: about zero. |
| C-H cosine and VIF | 0.975 and 20.1 | 0.819 and 3.0 | Unreconciled. Do not cite. |
| 3006/2851 in Hi-Bio | p = 0.16 | p = 8.5e-6 with a wider chord (2998-3025) | Depends on the chord. Do not cite. |
| C-H scores after load adjustment | p = 0.18-0.63 (C-H load) | p = 0.0005-0.020 (fingerprint load) | Depends on the covariate. Do not cite. |
| C-H 2853 and 2937 after alpha scaling | 0.46x, 2937 stays negative | 0.50x, 2937 stays negative | Agrees. |
| 40 matched pairs, R_qe models | p = 0.051-0.93; AUC 0.651/0.739/0.758 | Not rechecked | Cite only if Step 1 reproduces them. |

### Best evidence for biological signal

The template G is set to zero at 1142-1175 and >=1515 cm-1. "These peaks survive subtraction" is therefore true by construction there, and a reviewer can say so. The stronger test uses the unsubtracted spectra:

| Band | Control / stroke median height (counts) | Above 3 SD, control / stroke |
|---|---|---|
| 1156 | 17.3 / 4.9 | 72% / 48% |
| 1525 | 15.2 / 5.6 | 68% / 53% |
| 1657 | 79.8 / 34.5 | 94% / 84% |
| 1744 | 7.2 / 2.7 | 56% / 37% |
| At least one | | 47/50 (94%) / 81/97 (84%); total 128/147 |

- Eight peak-free windows tested the same way gave 0-2.7% detections.
- Laboratory glycerol has no positive peak at any of the four positions.
- Subtraction is second-line support, for 1266, 1299 and 1438 cm-1 only.
- Paired stroke samples agree (rho 0.67-0.76), but alpha also does (0.63). Do not present this as proof of EV origin.

### Buffer scan after Nikita's answer

The scan was of the raw salts, so it is close to dried PBS. It shows no resolved phosphate band (about +2 counts near 990 cm-1). The small feature at 985.3 cm-1 matches the Kr I line at 850.9 nm. It is still one weak 10 s scan on another instrument, so it cannot exclude phosphate. Keep the 982-994 cm-1 shoulder unresolved, and do not discuss it from R_i.

## 3. C-H region: keep, but demote

Recommendation: **keep the C-H results as reported and take no biological evidence from them.**

- The primary PLS-DA model, the MFA, several figures and the clinical analyses all use 1,802 channels. Removing 747 of them after review would change the primary analysis post hoc.
- Reviewer 1 cites the 67.1% C-H value. Neither reviewer asked for removal.
- SI Section S11 already has the fingerprint-only model: balanced accuracy 0.632, ROC-AUC 0.678, against 0.655 and 0.711 with C-H. Separation does not rest on C-H.
- Label 2890 and 2937 as mixed glycerol/biological bands, and 2853 as biological signal on a glycerol wing.
- Leave alpha-scaled C-H, MCR-ALS and 3006 cm-1 out of this paper.

## 4. Steps

### Step 1. Archive the analysis (needs approval: new file)

`../scripts/analyze_glycerol_r1.py`: one seeded script, one JSON output. No glycerol code exists in the repo, so no number can currently be traced.
It fixes these definitions: floor set by window means; Hi-Bio (variants gave 84-90 participants); detection test; load covariate; acquisition mode as covariate. It also runs the 40-pair test and the R_qe windows under the paper's nested cross-validation. Whatever does not reproduce is not cited.

### Step 2. SI (outside the two files you named, but both cite it)

| Place | Change |
|---|---|
| S9, Table S4 | Becomes the definition of the 21 windows. Add a glycerol-overlap column. |
| S10 | Rewrite "genuine relative shape redistribution" for 1440/1060, 1440/1465, 2853/2937. |
| S11 | New opening: model, reference spectra, detection table, alpha checks, C-H limits. Add the decomposition figure as Figure S4. Shorten the DPBS text. State that masking leaves glycerol wings in place. |
| S12, Table S8 | Remove "Strictly biological" from the ratio note. |
| S13, Table S10 | Rename the six ratios "unsubtracted ratios" and state the glycerol wing at 1440. |

### Step 3. `main_R1_red.tex`

| Line | Now | Change (violet) |
|---|---|---|
| 133 | Abstract, about 261 words | Replace with the draft below, <=250 words |
| 235 | No mention of modes | Name the two acquisition modes once you confirm what they are |
| 236 | "trace glycerol", DPBS first | Glycerol first; add Eq. 1 and the reference spectra |
| 276, 368, 373, 393, 411, 422 | Point to Table 3 for the 21 windows | Point to Table S4 |
| 280 | "potential" matrix overlap | Glycerol bands as identified; phosphate as possible |
| 287-315 | Table 3 has no glycerol information | Mark rows 810-900, 1058-1100, 1230-1285 and 1415-1488 as overlapping glycerol |
| 373 | "compatible with ... humectant" | Draft for Section 3.2 below |
| 393, 395 | PC1 as lipid variation; masking preserves it | PC1 follows biological signal relative to glycerol; cut the masking detail to one sentence |
| 415 | Three ratios show "relative spectral shape" | They compare biological and glycerol bands |
| 417 | Six ratios "less matrix overlap" | Remove as evidence; add the cohort contrast draft below |
| 434 | Masking ladder as support | One sentence plus its limit; add the load-adjustment result |
| 463 | "six ratios ... remained associated" | Unsubtracted, and not adjusted for signal load |
| 523 | Correlated pattern | Add: explained largely by biological signal relative to glycerol |
| 539 | "potential ... trace glycerol" | Limits: no filter blank, reference on another instrument, no cohort NTA, C-H overlap |
| 549, 553, 555 | "persisted after masking" | Detection despite glycerol; rinse filters and record blanks in future work |

### Step 4. `revision_note_R1.tex` (after main is final)

| Reply | Change |
|---|---|
| R1 general | PC1 follows biological signal relative to glycerol. Fix the claim on what masking shows. |
| 1.1 | Closure text stays. Replace the ratio paragraph. |
| 1.2 | Rewrite. Draft below. |
| 1.3 | "[38, 39]" becomes [37, 38]. Add one sentence on spatial coupling. |
| 2.1 | Qualify the six ratios and the six-band model: matching on age and sex does not adjust for signal load. |
| 2.3 | Resync the quote ("technical replicate", comma after "95 participants"). |
| 2.4 | Windows now defined in Table S4. State that prevalence of glycerol-overlapping windows is not evidence of biological signal. |
| 2.6 | 40 references, not 41, because `talari2015` is no longer cited. Restore the citation or correct both counts. |
| 2.2, 2.5 | No change |

### Step 5. Checks

- All three files compile with no undefined references.
- Every quote matches the manuscript, including citation numbers.
- Every new number matches the JSON output.
- No "invariant" glycerol, "internal standard" or "trace glycerol" remains.
- The abstract has at most 250 words.
- Each change is logged in `DECISION_LOG.md`. `REVISION_RULE.md` gets one line on violet.

## 5. Markup

- Use `\textcolor{violet}{...}` for all new text. Do not nest it inside red: close red, open violet, reopen red.
- Glycerol and DPBS blue spans become violet.
- Three blue questions stay blue for co-authors: control eligibility (168), sex labels (535), shared preparation (543).
- Your uncommitted edits, including the new Table 3, are kept. They have no colour yet; I would mark the Table 3 change violet.

## 6. Draft text

### Abstract

```latex
Raman spectroscopy provides a label-free vibrational profile of extracellular-vesicle (EV)-enriched biofluid fractions. However, these fractions are heterogeneous, preparation residues can overlap biological bands, and treating spatial spectra as independent observations inflates apparent precision. We obtained participant-level Raman profiles from 97 participants with ischemic stroke and 50 controls, using one median spectrum per participant across the fingerprint (734--1788~\si{\per\centi\metre}) and C--H stretching (2451--3197~\si{\per\centi\metre}) regions. \textcolor{violet}{Residual glycerol, probably from ultrafiltration membranes, accounted for a median 90.0\% of positive fingerprint area. Biological signal remained detectable without background subtraction: at least one of four bands without a glycerol peak (1156, 1525, 1657, and 1744~\si{\per\centi\metre}) exceeded three noise standard deviations in 128 of 147 participants. The biological-to-glycerol ratio was lower in stroke (ROC--AUC 0.72).} All 21 curated windows differed between cohorts after false-discovery-rate correction ($|r|=0.202$--0.465), \textcolor{violet}{largely reflecting this ratio and normalization closure rather than independent molecular changes}. In this unmatched, age- and sex-imbalanced cohort, whole-spectrum partial least-squares discriminant analysis achieved modest separation (balanced accuracy 0.655, ROC--AUC 0.711, $p=0.005$). \textcolor{violet}{Separation in glycerol-subtracted fingerprint windows was not detected after adjustment for biological signal load, so the data do not establish altered EV composition.} Within stroke, no spectral feature survived multiplicity correction for clinical outcomes, and cross-validated $R^2$ was negative for all Montreal Cognitive Assessment endpoints. \textcolor{violet}{Participant-level Raman spectroscopy therefore detects biological signal in EV-enriched fractions despite a dominant glycerol background, and matched filter blanks are needed before molecular interpretation.}
```

### Section 2.4

```latex
\textcolor{violet}{Buffer and ultrafiltration backgrounds were not subtracted from the spectra used in the primary analyses. Regenerated-cellulose ultrafiltration membranes carry glycerol as a humectant \cite{bonnier2014}, which can remain on the substrate after drying at or below 30~\si{\degreeCelsius}. To estimate this contribution, we modeled each participant's baseline-corrected, unnormalized median spectrum as
$S_i(\tilde{\nu})=\alpha_i G(\tilde{\nu})+R_i(\tilde{\nu})$,
where $G$ is an empirical glycerol template, $\alpha_i$ is a fitted scale, and $R_i$ is the residual. We fitted $\alpha_i$ before normalization because normalization makes the fitted scale depend on the biological signal. Laboratory spectra of glycerol and of the dry salts used to prepare PBS served as references (Section~S11 of the SI).}
```

### Section 3.2

```latex
\textcolor{violet}{Glycerol dominated the unsubtracted spectra. The fitted template accounted for a median 90.0\% of positive fingerprint area (IQR 75.4--95.7\%) and matched laboratory glycerol ($r=0.978$; Section~S11 of the SI). Biological signal was nevertheless detectable without subtraction. Glycerol has no peak at 1156, 1525, 1657, or 1744~\si{\per\centi\metre}. At least one of these bands exceeded three noise standard deviations in 47 of 50 controls and 81 of 97 stroke participants, compared with 0--2.7\% of participants in eight peak-free windows. Subtraction additionally resolved bands near 1266, 1299, and 1438~\si{\per\centi\metre}. Within mapped areas, the glycerol bands at 851 and 1060~\si{\per\centi\metre} varied together (median $\rho=0.956$), whereas 851 and 1657~\si{\per\centi\metre} were weakly coupled ($\rho=0.290$). These bands indicate biological material but do not distinguish EVs from co-isolated lipoproteins or proteins.}
```

### Section 3.4 (cohort contrast)

```latex
\textcolor{violet}{We detected no cohort difference in the fitted glycerol scale (stroke-to-control ratio 1.08, 95\% CI 0.76--1.27, $p=0.60$), although this interval does not establish equality. The biological-to-glycerol ratio was lower in stroke (ROC--AUC 0.72) and remained lower after adjustment for age, sex, and acquisition mode (partial Spearman $r=-0.368$, $p=1.0\times10^{-5}$). Weaker biological scattering over a shared glycerol background, combined with normalization, can therefore produce the higher normalized intensities at 821--1112~\si{\per\centi\metre}. In the C--H block, glycerol overlaps the 2890 and 2937~\si{\per\centi\metre} bands and contributes a wing at 2853~\si{\per\centi\metre}, so we draw no molecular conclusion from that region.}
```

### Reply 1.2 (opening; quotes are pasted from the final manuscript)

```latex
\textcolor{violet}{Yes, the preparation background influences the spectra. The main source is glycerol rather than buffer salts. We compared the cohort spectra with laboratory spectra of glycerol and of the dry salts used to prepare PBS. Glycerol accounted for a median 90.0\% of positive fingerprint area. The salt spectrum showed no resolved phosphate band, although a single scan on a different instrument cannot exclude a phosphate contribution. Biological signal remained detectable without subtraction in bands where glycerol has no peak. We therefore revised our interpretation: the cohort difference mainly reflects weaker biological signal relative to glycerol, and we no longer present masked-window models or band ratios as evidence against a matrix effect. No filter blank was recorded, so the ultrafiltration membrane remains the probable rather than the proven source.}
```

## 7. Consistency round (2026-12-23): main, SI, Figure 1, and revision note

Status: script checks and Figure 1 are done. **The `.tex` edits below were applied on 2026-12-23**, with S11 replaced and 14 further edits (see the last entry of `DECISION_LOG.md`). Before that, they were test-applied to a scratch copy: every current text was found the expected number of times, all three files compiled with no errors or undefined references, 19 of 19 manuscript quotes in the note matched, and the abstract had 247 words.

### 7.1 Decisions (Emanuele, 2026-12-23)

| Topic | Decision | Consequence |
|---|---|---|
| Table 3 | Nikita's 12-row table is the correct assignment. | Table S4 and the text follow it. Peaks at 786, 925, 980, 1112, and 1721 cm-1 lie outside its ranges. |
| Figure 1 | Relabel. | Done: 851, 925, and 1060 cm-1 replace "Tyrosine", "C-O-C (sugar)", and "C-O-C-N". |
| Two extra checks | Add to the script. | Done: all earlier JSON values are unchanged. |
| Acquisition mode | "FP is used." | **Open.** The store has 69 participants with FP only, 77 with SS only, and 1 with both. |

### 7.2 New results (`glycerol_analysis_report/glycerol_r1_results.json`)

| Check | Result |
|---|---|
| Ratio, all shared covariates and mode | r = -0.286, p = 8.9e-4, n = 144 |
| Four bands, same covariates | r = -0.237 to -0.288, all p <= 0.0063 |
| Glycerol scale, same covariates | r = -0.246, p = 0.0045 (lower in stroke) |
| 21 windows with q < 0.05: no covariate / mode / age, sex, mode | 21 / 20 / 19 |
| 21 windows with q < 0.05 after ratio adjustment | 0 (smallest q = 0.79; 0.31 with age, sex, and mode) |

Limit: the ratio uses four of the 21 windows, so the last row cannot show unchanged composition.

### 7.3 Open items, not in the edits

1. FP and SS: the blue note in Section 2.4 of the main text must be answered and removed.
2. Figure 4 axis labels and the Figure 1 window colors still use the old assignments. Edit S1 to S2 makes the Figure 4 caption wrong unless Figure 4 is relabeled.
3. The reference scan used the dry salts for PBS, but the samples used liquid DPBS (D8537). Nikita should confirm the wording.
4. Co-authors must confirm the blue statements on control eligibility, sex labels, and shared preparation.
5. The clean version needs a script that removes red, violet, and blue. None was found in the repository.

### 7.4 Tex modifications

M: main text. S: SI. N: revision note. Line numbers refer to the files before any edit.

#### Main text (`main_R1_red.tex`)

**M1, line 133.** Abstract: name the covariates the model now contains.

Current:
```latex
acquisition mode, and comorbidities.}
```
New:
```latex
acquisition mode, vascular comorbidities, and medication.}
```

**M2, line 221.** Section 2.3: misplaced comma.

Current:
```latex
(95 participants, with two paired technical replicate samples and 2 with one sample)
```
New:
```latex
(95 participants with two paired technical replicate samples and 2 with one sample)
```

**M3, line 284.** Section 2.7: Table 3 does not cover every window.

Current:
```latex
participant-level spectra, anchored to published EV
```
New:
```latex
participant-level spectra, anchored where possible to published EV
```

**M4, line 284.** Section 2.7: say how Table S4 relates to Table 3.

Current:
```latex
\textcolor{violet}{Table~S4 also lists the window limits and marks the windows that contain glycerol bands.}
```
New:
```latex
\textcolor{violet}{Table~S4 also lists the window limits, maps each window to \cref{tab:raman_bands}, and marks the windows that contain glycerol bands. The peaks at 786, 925, 980, 1112, and 1721~\si{\per\centi\metre} lie outside the ranges of \cref{tab:raman_bands}.}
```

**M5, line 290.** Section 2.7: describe the full covariate set.

Current:
```latex
and then also for hypertension, diabetes mellitus, and statin use ($n=144$ with recorded age).
```
New:
```latex
then also for hypertension, diabetes mellitus, and statin use, and finally for all shared comorbidities, medications, and smoking ($n=144$ with recorded age). We also adjusted the 21 normalized windows for the biological-to-glycerol ratio.
```

**M6, line 296.** Table 3 caption.

Current:
```latex
Table~S4 lists the 21 analysis windows with their original assignments.
```
New:
```latex
Table~S4 maps the 21 analysis windows to these assignments.
```

**M7, line 399.** Section 3.2: follow Table 3; add the O2 caveat.

Current:
```latex
Nucleic-acid-associated bands were observed at 786 and 821~\si{\per\centi\metre}, alongside a mixed carbohydrate, protein, and nucleic-acid feature at 925~\si{\per\centi\metre} and a PO$_2^-$/C--N feature at 1112~\si{\per\centi\metre}. Protein-associated features included the $\beta$-sheet-related band at 980~\si{\per\centi\metre}, the amide~III region around 1258~\si{\per\centi\metre}, aromatic amino-acid signatures (851 and 1555~\si{\per\centi\metre}), and the C=C/amide~I band at 1657~\si{\per\centi\metre}.
```
New:
```latex
\textcolor{violet}{Following \cref{tab:raman_bands}, the 821 and 851~\si{\per\centi\metre} windows fall in the range assigned to O--P--O stretching, tyrosine, and glycans, and the 1060 and 1089~\si{\per\centi\metre} peaks fall in the range assigned to PO$_2^-$ stretching. The peaks at 786, 925, 980, and 1112~\si{\per\centi\metre} lie outside the assigned ranges, and we leave them unassigned. Protein-associated features included the amide~III region around 1258~\si{\per\centi\metre}, the tryptophan band at 1555~\si{\per\centi\metre} (to which atmospheric O$_2$ may contribute; Section~S11 of the SI), and the C=C/amide~I band at 1657~\si{\per\centi\metre}.}
```

**M8, line 401.** Section 3.2: cite the 1721 assignment, which is not in Table 3.

Current:
```latex
tentatively assigned to hydrogen-bonded and ester
```
New:
```latex
tentatively assigned to hydrogen-bonded \cite{dreier2019} and ester
```

**M9, line 401.** Section 3.2: 2853 cannot support a lipid claim when Section 3.4 draws no conclusion from C--H.

Current:
```latex
The 1440~\si{\per\centi\metre} feature and the 2853~\si{\per\centi\metre} band, which lie on glycerol wings, are consistent with a lipid contribution to the EV-enriched fractions.
```
New:
```latex
The 1440~\si{\per\centi\metre} feature, which lies on a glycerol wing, is consistent with a lipid contribution to the EV-enriched fractions.
```

**M10, line 417.** Section 3.3: remove the conflict with the PC1 interpretation.

Current:
```latex
high leading-component variance reflects bulk composition rather than stroke specificity.
```
New:
```latex
high leading-component variance does not by itself indicate stroke specificity.
```

**M11, line 435.** Section 3.4: remove assignments absent from Table 3; report the two windows also higher before normalization.

Current:
```latex
were observed in regions tentatively assigned to $\beta$-sheet-associated vibrations (980~\si{\per\centi\metre}), C--O/C--N modes (1060~\si{\per\centi\metre}), PO$_2^-$/C--N vibrations (1112~\si{\per\centi\metre}), and mixed carbohydrate, protein, and nucleic-acid skeletal modes (925~\si{\per\centi\metre}) \textcolor{violet}{(all four windows contain glycerol bands; Table~S4 of the SI)}.
```
New:
```latex
were observed \textcolor{violet}{at 980, 1060, 1112, and 925~\si{\per\centi\metre}. All four windows contain glycerol bands (Table~S4 of the SI), so we do not interpret these increases as biochemical changes. Only the 786 and 1555~\si{\per\centi\metre} windows were also higher in stroke before normalization ($q<0.05$; Table~S5 of the SI), and atmospheric O$_2$ may contribute to the latter.}
```

**M12, line 437.** Section 3.4: 1089 is not a lipid band in Table 3.

Current:
```latex
Whereas the lipid C--C (1089~\si{\per\centi\metre}) and hydrogen-bonded carbonyl (1721~\si{\per\centi\metre}) regions
```
New:
```latex
Whereas the \textcolor{violet}{1089~\si{\per\centi\metre} and hydrogen-bonded carbonyl (1721~\si{\per\centi\metre}) regions}
```

**M13, line 437.** Section 3.4: same point.

Current:
```latex
its rise is not evidence of divergent lipid behavior.
```
New:
```latex
its rise is not evidence of a biochemical change.
```

**M14, line 441.** Section 3.4: report both glycerol-scale results together.

Current:
```latex
although this interval does not establish equality. Weaker biological
```
New:
```latex
although this interval does not establish equality. After adjustment for age, sex, and acquisition mode, the scale was slightly lower in stroke ($r=-0.198$, $p=0.019$). Excess glycerol in stroke is therefore unlikely to explain the lower biological-to-glycerol ratio reported below. Weaker biological
```

**M15, line 443.** Ratio: post hoc and not cross-validated.

Current:
```latex
This single ratio, which requires no model fitting, gave a similar ROC--AUC to the 1,802-channel PLS-DA model described below (0.711), although we did not test the two formally.
```
New:
```latex
This single ratio requires no model fitting. Its ROC--AUC was similar to that of the 1,802-channel PLS-DA model described below (0.711). However, we defined the ratio after inspecting the spectra, its ROC--AUC is not cross-validated, and we did not test the two formally.
```

**M16, line 443.** Ratio: full covariate set.

Current:
```latex
and statin use ($r=-0.321$, $p=1.3\times10^{-4}$). It appeared
```
New:
```latex
and statin use ($r=-0.321$, $p=1.3\times10^{-4}$). It also persisted with all shared comorbidities, medications, and smoking ($r=-0.286$, $p=8.9\times10^{-4}$). It appeared
```

**M17, line 443.** State the sex source.

Current:
```latex
among women (0.793, $n=85$)
```
New:
```latex
among women by spectral record (0.793, $n=85$)
```

**M18, line 443.** Section 3.4: evidence for "largely reflecting this ratio", with its limit.

Current:
```latex
separate matching, Section~S14 of the SI).}
```
New:
```latex
separate matching, Section~S14 of the SI).}

\textcolor{violet}{The 21 normalized windows shared this variation. After adjustment for the ratio, none remained associated with stroke (all $q\ge0.78$), whereas 20 remained associated after adjustment for acquisition mode (Section~S14 of the SI). Because the ratio uses four of these windows, this check cannot show that composition is unchanged.}
```

**M19, line 445.** Section 3.4: fourth adjustment.

Current:
```latex
after all three adjustments ($p\le0.0055$)
```
New:
```latex
after all four adjustments ($p\le0.0063$)
```

**M20, line 493.** Section 3.5: replace unstable ratios with band heights (part 1).

Current:
```latex
19--20 of 21 curated windows, all three PC1s (MFA
```
New:
```latex
19--20 of 21 curated windows and all three PC1s (MFA
```

**M21, line 493.** Section 3.5: replace unstable ratios with band heights (part 2).

Current:
```latex
$p\le 2.7\times 10^{-4}$), and all six }\textcolor{violet}{unsubtracted band ratios of Section~S11} \textcolor{red}{remained associated ($q<0.05$; Table~S10 of the SI). In a post hoc
```
New:
```latex
$p\le 2.7\times 10^{-4}$) remained associated ($q<0.05$; Table~S10 of the SI).} \textcolor{violet}{The four unsubtracted bands without a glycerol peak also remained weaker in stroke (Table~S12 of the SI).} \textcolor{red}{In a post hoc
```

**M22, line 579.** Conclusions: the contrast is between cohorts.

Current:
```latex
detected consistent within-cohort spectral differences between
```
New:
```latex
detected \textcolor{violet}{spectral differences} between
```

**M23, line 579.** Conclusions: agree with Section 3.7.

Current:
```latex
multiple correlated Raman domains rather than driven by a single isolated spectral feature.
```
New:
```latex
multiple correlated Raman domains\textcolor{violet}{, and much of the pattern followed the strength of biological signal relative to glycerol}.
```

#### SI (`SI.tex`)

**S1, line 267.** Table S4 caption: follow Table 3.

Current:
```latex
Assignments are tentative and follow the original window definitions; Table~3 of the main text gives the consolidated assignments.
```
New:
```latex
Assignments are tentative and follow Table~3 of the main text; a dash marks a peak outside its ranges. Table~3 does not cover the C--H windows, which we list by vibration only.
```

**S2a, line 276.** Table S4 row: follow Table 3.

Current:
```latex
& \textcolor{violet}{Cytosine/uracil} &
```
New:
```latex
& \textcolor{violet}{---} &
```

**S2b, line 277.** Table S4 row: follow Table 3.

Current:
```latex
& \textcolor{violet}{O--P--O} &
```
New:
```latex
& \textcolor{violet}{O--P--O/tyrosine/glycan} &
```

**S2c, line 278.** Table S4 row: follow Table 3.

Current:
```latex
& \textcolor{violet}{Tyrosine/glycan} &
```
New:
```latex
& \textcolor{violet}{O--P--O/tyrosine/glycan} &
```

**S2d, line 279.** Table S4 row: follow Table 3.

Current:
```latex
& \textcolor{violet}{C--O--C/C--C} &
```
New:
```latex
& \textcolor{violet}{---} &
```

**S2e, line 280.** Table S4 row: follow Table 3.

Current:
```latex
& \textcolor{violet}{$\beta$-sheet C--C} &
```
New:
```latex
& \textcolor{violet}{---} &
```

**S2f, line 281.** Table S4 row: follow Table 3.

Current:
```latex
& \textcolor{violet}{C--O/C--N} &
```
New:
```latex
& \textcolor{violet}{PO$_2^-$ stretch} &
```

**S2g, line 282.** Table S4 row: follow Table 3.

Current:
```latex
& \textcolor{violet}{Lipid C--C} &
```
New:
```latex
& \textcolor{violet}{PO$_2^-$ stretch} &
```

**S2h, line 283.** Table S4 row: follow Table 3.

Current:
```latex
& \textcolor{violet}{PO$_2^-$/C--N} &
```
New:
```latex
& \textcolor{violet}{---} &
```

**S2i, line 285.** Table S4 row: follow Table 3.

Current:
```latex
& \textcolor{violet}{CH bend/amide~III} &
```
New:
```latex
& \textcolor{violet}{Amide~III} &
```

**S2j, line 287.** Table S4 row: follow Table 3.

Current:
```latex
& \textcolor{violet}{CH$_2$/CH$_3$ scissor} &
```
New:
```latex
& \textcolor{violet}{CH$_2$ bend} &
```

**S2k, line 288.** Table S4 row: follow Table 3.

Current:
```latex
& \textcolor{violet}{CH$_2$/CH$_3$ bend} &
```
New:
```latex
& \textcolor{violet}{CH$_2$ bend} &
```

**S2l, line 292.** Table S4 row: follow Table 3.

Current:
```latex
& \textcolor{violet}{C=O, H-bonded} &
```
New:
```latex
& \textcolor{violet}{---} &
```

**S3, line 356.** S11: typo.

Current:
```latex
selected internal ratios ( pre-normalization, Benjamini
```
New:
```latex
selected internal ratios (pre-normalization, Benjamini
```

**S4, line 356.** S11: absence of a detected difference.

Current:
```latex
showed no difference in bulk lipid-to-protein ratios
```
New:
```latex
showed no detected difference in lipid-to-protein band ratios
```

**S5, line 360.** Name the six-band model by what it is.

Current:
```latex
six-band raw local-baseline biological composition model
```
New:
```latex
six-band raw local-baseline model
```

**S6, line 381.** Table S6 row.

Current:
```latex
Six-band raw bio.\ composition
```
New:
```latex
Six-band raw local-baseline
```

**S7, line 522.** S13 text.

Current:
```latex
six-band raw biological composition
```
New:
```latex
six-band raw local-baseline
```

**S8, line 510.** Table S10 header.

Current:
```latex
& 6 bio.\ &
```
New:
```latex
& 6 ratios &
```

**S9, line 534.** Table S11 header.

Current:
```latex
6-band bio.\ PLS-DA
```
New:
```latex
6-band PLS-DA
```

**S10, line 527.** Table S11 caption.

Current:
```latex
six-band bio.\ 
```
New:
```latex
six-band 
```

**S11, line 556.** S14: participant with both modes.

Current:
```latex
The scale differed between acquisition modes (median 0.53 for FP and 1.25 for SS)
```
New:
```latex
The scale differed between acquisition modes (median 0.53 for FP and 1.25 for SS; one stroke participant with spectra in both modes was assigned to SS)
```

**S12, line 581.** S14: full covariate set.

Current:
```latex
and $-0.321$ (plus hypertension, diabetes mellitus, and statin use; $p=1.3\times10^{-4}$).
```
New:
```latex
$-0.321$ (plus hypertension, diabetes mellitus, and statin use; $p=1.3\times10^{-4}$), and $-0.286$ (plus atrial fibrillation, coronary artery disease, antiplatelet and anticoagulant use, and smoking; $p=8.9\times10^{-4}$). With this last set, all four bands of \cref{tab:glycerol_detection} remained weaker in stroke ($r=-0.237$ to $-0.288$, $p\le0.0063$).
```

**S13, line 581.** S14: sex source.

Current:
```latex
0.793 in women ($n=85$, $p=3.6\times10^{-6}$)
```
New:
```latex
0.793 in women by spectral sex label (45 stroke, 40 controls; $p=3.6\times10^{-6}$)
```

**S14, line 581.** S14: source of the pairs.

Current:
```latex
0.738 in 38 exact-sex pairs with
```
New:
```latex
0.738 in 38 exact-sex pairs from the sex-concordant subset with
```

**S15, line 581.** S14: archive the ratio-adjusted window check.

Current:
```latex
so its performance is exploratory.}
```
New:
```latex
so its performance is exploratory.}

\textcolor{violet}{\textbf{Curated windows and the ratio.} We repeated the 21-window comparison with partial Spearman correlation and Benjamini--Hochberg correction. All 21 windows were associated with stroke without covariates, 20 after adjustment for acquisition mode ($n=147$), and 19 after adjustment for age, sex, and mode ($n=144$). None remained associated after adjustment for the biological-to-glycerol ratio, either alone (smallest $q=0.79$) or with age, sex, and mode (smallest $q=0.31$). The ratio uses four of the 21 windows and differs strongly between cohorts, so this adjustment can remove real compositional differences. It shows shared variation, not unchanged composition.}
```

#### Revision note (`revision_note_R1.tex`)

**N15, line 148.** Reply 1.2 quote of M15.

Current:
```latex
This single ratio, which requires no model fitting, gave a similar ROC--AUC to the 1,802-channel PLS-DA model described below (0.711), although we did not test the two formally.
```
New:
```latex
This single ratio requires no model fitting. Its ROC--AUC was similar to that of the 1,802-channel PLS-DA model described below (0.711). However, we defined the ratio after inspecting the spectra, its ROC--AUC is not cross-validated, and we did not test the two formally.
```

**N16, line 148.** Reply 1.2 quote of M16.

Current:
```latex
and statin use ($r=-0.321$, $p=1.3\times10^{-4}$). It appeared
```
New:
```latex
and statin use ($r=-0.321$, $p=1.3\times10^{-4}$). It also persisted with all shared comorbidities, medications, and smoking ($r=-0.286$, $p=8.9\times10^{-4}$). It appeared
```

**N17, line 148.** Reply 1.2 quote of M17.

Current:
```latex
among women (0.793, $n=85$)
```
New:
```latex
among women by spectral record (0.793, $n=85$)
```

**N1, line 148.** Reply 1.2: both glycerol-scale results.

Current:
```latex
although this interval does not establish equality. Biological signal relative
```
New:
```latex
although this interval does not establish equality. After adjustment for age, sex, and acquisition mode, it was slightly lower in stroke ($r=-0.198$, $p=0.019$), so excess glycerol is unlikely to explain the result. Biological signal relative
```

**N2, line 197.** Reply 2.1: follow M20 and M21.

Current:
```latex
19--20 of 21 curated windows, all three PC1s, and all six \textcolor{violet}{unsubtracted band ratios of SI Section~S11} ($q<0.05$).
```
New:
```latex
19--20 of 21 curated windows and all three PC1s ($q<0.05$). \textcolor{violet}{The four unsubtracted bands without a glycerol peak also remained weaker in stroke (Table~S12).}
```

**N3, line 215.** Reply 2.3 quote of M2.

Current:
```latex
(95 participants, with two paired
```
New:
```latex
(95 participants with two paired
```

**N4, line 223.** Reply 2.4 quote of M3.

Current:
```latex
participant-level spectra, anchored to published EV
```
New:
```latex
participant-level spectra, anchored where possible to published EV
```

**N5, line 223.** Reply 2.4: describe the Table 3 change accurately.

Current:
```latex
We also consolidated Table~3 from 21 rows to 12 broader fingerprint assignments and removed its C--H rows, because glycerol overlaps that region.
```
New:
```latex
We also replaced the 21 rows of Table~3 with 12 broader fingerprint assignments and removed its C--H rows, because glycerol overlaps that region. The peaks at 786, 925, 980, 1112, and 1721~cm$^{-1}$ lie outside these ranges, and Table~S4 marks them.
```

### 7.5 Order and checks

1. Apply M, then S, then N.
2. Compile all three files and rerun the quote check.
3. Match each new number to the JSON.
4. Add the result to `DECISION_LOG.md`.
