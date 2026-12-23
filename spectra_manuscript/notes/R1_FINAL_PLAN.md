# R1 final plan: one manuscript, one story

> **Status, 23 December 2026:** Steps applied. See the last entry of `DECISION_LOG.md`. The final Table 3 result is 6 yes, 4 partly, 2 no; it replaces the exploratory split below.

Date: 2026-12-23. Status: waiting for approval. No `.tex` file has been edited.
This plan replaces `../../plan_revision.md`, `R1_VIOLET_PLAN.md` and `R1_FRAMING_GUIDE.md` as the active plan. Those files stay as history.

## 1. The story the paper should tell

1. The dried samples are mostly glycerol, probably from the filter.
2. Biological signal still shows above it, in places where glycerol has no peak.
3. In stroke, that biological signal is weaker relative to glycerol. This is the main cohort result.
4. After normalization, one weaker signal makes many windows move together. That is what the 21 windows show.
5. The spectra separate the cohorts modestly and do not predict cognition.
6. We cannot say which particles or molecules cause the difference.

Every sentence in the paper should support one of these six points or state a limit on them.

## 2. Where the three versions stand

| Version | State | Use |
|---|---|---|
| Overleaf (downloaded 23 Dec 12:08) | Before the glycerol revision. Holds Nikita's wording edits. | Source of wording edits only |
| `sent_to_nikita2212` (PDFs) | First glycerol revision. Some numbers are now superseded. | None. Nikita is reading this one. |
| Local files (23 Dec 11:58) | Corrected numbers, partly updated assignments | **Base for all further work** |

- Main text: all of Nikita's Overleaf edits are already in the local file. The one difference is a comma, and the local wording is correct.
- SI: about 20 of Nikita's Overleaf wording edits are **not** in the local `SI.tex`.
- Do not copy `SI_red.tex` over `SI.tex`. That would bring back old numbers.

Numbers that changed after the PDFs were sent:

| Result | Sent PDF | Local now |
|---|---|---|
| Six-band model, BA / AUC (p) | 0.686 / 0.746 (0.005) | 0.658 / 0.703 (0.015) |
| Six-band model, women | 0.712 / 0.796 | 0.647 / 0.726 |
| 358 channels, glycerol subtracted / not subtracted, AUC | 0.743 / 0.737 | 0.733 / 0.741 |
| Matched pairs, whole spectrum | 0.686 / 0.701 (0.005) | 0.684 / 0.715 (0.010) |
| Matched pairs, six-band | 0.684 / 0.750 (0.010) | 0.669 / 0.699 (0.025) |
| Score vs stroke after adjustment for signal strength, two components | p = 0.084 | p = 0.25 |

## 3. Decisions

### D1. The 21 windows: keep them, remove their biochemical names

Nikita suggests discarding them, or saying that they describe the spectra before glycerol subtraction. Take the second option.

- Reviewer 1 (Comment 1.1) and Reviewer 2 (Comment 2.4) ask about these windows by name.
- Tables S4, S5, S9 and S10, half of Table S2, Figure 4 and the normalization argument all use them.
- The biological-to-glycerol ratio uses four of them.
- Nikita is right about the names. The local Table S4 still puts biomolecule names on glycerol peaks (821, 851, 1060, 1258, 1465) and on a glycerol flank (1089).

Rule: **a window has a position. Only Table 3 has biochemical assignments.**

### D2. Table 3: show which rows hold after subtraction

Nikita's test is right: assign bands after subtracting glycerol. An exploratory check (147 participants, empirical and laboratory templates, two fit choices) gives:

| Table 3 range | After subtraction | Result |
|---|---|---|
| 1145--1165, 1508--1540, 1620--1690, 1725--1765 | Same position with every template | Holds |
| 1290--1325 | 1299--1304 | Holds |
| 1415--1488 | 1438 only; 1465 is glycerol | Holds near 1438 |
| 1550--1560 | Same position, but **higher** in stroke; may be O2 | Holds, with the O2 caution |
| 1000--1010, 1120--1137 | Stable position; seen in far fewer participants with laboratory glycerol | Depends on template |
| 1230--1285 | 1258--1267; much weaker with laboratory glycerol | Depends on template |
| 810--900 | Peak moves between 844 and 881; cohort direction flips | Does not hold |
| 1058--1100 | Peak moves between 1063 and 1091 | Does not hold |

- The last two ranges overlap the bands used to fit glycerol (65% and 42%), so subtraction cannot settle them.
- At 1142--1175 and 1515--1788 the empirical template is zero by design. Evidence there comes from the unsubtracted spectra (Table S12), not from subtraction.
- Table 3 lists amide III, while SI Section S14 says the 1266 residual is not interpreted. These two statements conflict now.

Default: keep Nikita's 12 rows and add a column "Resolved after glycerol subtraction" (yes / depends on template / no). Nikita must agree, because it is their table.

### D3. FP and SS: do not name them, and correct one phrase

- FP does not mean "fingerprint". FP labels 333 fingerprint and 333 C--H files. SS labels 393 and 393.
- Both have the same axis: 1,015 channels, 717--1804 and 2435--3213 cm^-1. This gives no sign of an extended scan in one of them.
- The labels come from **file names**. The exported text files hold only X, Y, wavenumber and intensity.
- The meaning is unknown. The original `.wdf` files, or the people who measured (Jacopo Zini, Francesco Piga), can settle it.
- Fitted glycerol differs about 2.3-fold between them, so the paper must mention the split.

### D4. The 90% glycerol figure depends on the template

| Template | Median share | IQR | Spectra above 100% |
|---|---|---|---|
| Empirical (15 participants) | 90.0% | 75.4--95.7 | 9 |
| Laboratory glycerol | 101.7% | 85.5--108.2 | 77 |

Both say that glycerol dominates. Neither supports "90.0%" as a precise amount. Report "about 90%" with the empirical template, and give both rows in S14.

## 4. Work steps

Mark new text violet until Step 7. Log each step in `DECISION_LOG.md`.

### Step 0. One master copy (Emanuele, before any edit)

1. Send Nikita the current three files and the email.
2. Ask Nikita to edit only that version.
3. Download Overleaf again just before Step 1 and check for new edits.

### Step 1. Bring Nikita's SI wording into `SI.tex`

Port the edits by hand in Sections S3, S5, S6, S7, S10, S11, S12 and S13. Examples: "based solely on sex"; "do not rule out confounding"; "cannot disentangle these effects"; "provide no evidence of a clinical association". Keep "acquired mapped areas" and "acquired spectra", because the reply to Comment 2.3 depends on that word.

**Check:** the sentence comparison lists no unported Overleaf edit except those two.

### Step 2. One small addition to `../../scripts/analyze_glycerol_r1.py`

1. For each Table 3 range, record with both templates: peak position, detection in each cohort, and cohort direction.
2. Rule for "yes": position within 5 cm^-1 with both templates, and detection in at least half of controls with both. Reuse the Table S12 baselines for the four bands that have them.
3. Record the laboratory-template share.

The rule was written after the exploratory check, so call the result descriptive and print all percentages. No classifier changes.

**Check:** all existing JSON values stay identical; `ruff` passes. The final table uses this output, not the exploratory numbers in D2.

### Step 3. `main_R1_red.tex`

| Place (line) | Change |
|---|---|
| Abstract (133) | "a median 90.0%" becomes "about 90%". "All 21 curated windows" becomes "All 21 windows describing the unsubtracted spectra". Stay at or below 250 words. |
| 2.4 (233) | "two instrument acquisition modes" becomes "two acquisition settings, identified by labels in the file names". Use "acquisition setting" everywhere after that. |
| 2.7 (284) | Say that the windows describe spectra before glycerol subtraction and carry no assignment. Delete "maps each window to Table 3" and the 1721 carbonyl sentence. Keep the prevalence text. |
| 2.7 (288) | After "All assignments in Table 3 are tentative", say that the new column shows which of them remain after glycerol subtraction. |
| Table 3 (293--326) | Add the new column. Caption: drop "Table S4 maps the 21 analysis windows to these assignments". Delete the three commented C--H rows. |
| 3.2 (399) | Replace "Following Table 3, the 821 and 851 ... PO2- stretching" with one sentence: subtraction does not resolve biological bands in 821--1112, so none is assigned there. Discuss amide III only as template-dependent. |
| 3.2 (401) | Name lipid bands at 1301, 1440 and 1744 only. Remove 1721 as a hydrogen-bonded carbonyl. Keep 1465 as glycerol. |
| 3.3 (413) | **Error:** joint MFA PC1 "52.8%, 32.4%" becomes "52.4%, 32.8%", as in Table S8. The sum stays 85.2%. |
| 3.3 (417) | "hydrogen-bonded carbonyl band (1721)" becomes "the 1721 window". Remove "and on a carbonyl-associated band". |
| 3.4 (433--447) | Reorder: ratio, four glycerol-free bands, 21 windows, then the three limits. Fix "described below" and "reported below". No new results. |
| 3.4 (435, 437) | Cut the window-by-window chemistry. State which windows go up and down by position, then explain the pattern with point 4 of Section 1. |
| 2.9, 3.6 (341, 547) | "carotenoid-to-carbonyl ratio" becomes "1525/1721 intensity ratio". |
| 3.7, 3.8, 4 (555, 571, 581) | Match the wording above. Add that the glycerol share depends on the template. |
| Captions of Figures 1 and 4 (378, 452) | Positions only; color shows glycerol overlap. |

### Step 4. `SI.tex`

| Place | Change |
|---|---|
| S9 and Table S4 | Title: "The 21 windows of the unsubtracted spectra". Delete the Assignment column. Keep Glycerol and prevalence. Remove "hydrogen-bonded carbonyl" (262). |
| S4, S7.3 (96, 235) | Rename the 1525/1721 ratio. |
| S12, Table S8 | Label rows by position. |
| S14 | Add the per-range subtraction table and the laboratory-template share. State the zero-by-design ranges next to it. |
| S11, S13 (356, 498) | Remove three empty `\textcolor{red}{}`. |

### Step 5. Figures

1. Figure 1: peak labels by position; band color = glycerol peak, glycerol wing or weak, no glycerol.
2. Figure 4: axis labels by position; the same three colors.
3. Graphical abstract: it predates the glycerol revision. Replace the footer "lipid-, protein-, and carotenoid-associated domains" with "Weaker biological signal relative to a shared glycerol background in stroke". Remove biochemical band colors.

For Figures 1 and 4, change only `../../scripts/generate_manuscript_figures.py`. Leave `../../src/raman_bands.py` alone, because several analysis modules read it.

**Check:** plotted values are unchanged; the 23 figure tests pass.

### Step 6. `revision_note_R1.tex`

| Reply | Change |
|---|---|
| General, R1 | Say "about 90%" wherever the share appears. |
| 1.1 | Keep. Update quotes after the 3.4 reorder. |
| 1.2 | Add two sentences: which assignments remain after subtraction; the share with each template. |
| 2.4 | Rewrite the ending. The windows are position-only descriptors of unsubtracted spectra. Table 3 holds the assignments and shows which survive subtraction. Keep the prevalence numbers, which answer the reviewer's question. |
| 1.3, 2.1, 2.2, 2.3, 2.5, 2.6 | Update quotes and numbers only. |

### Step 7. Final checks and files

1. Emanuele and co-authors settle the blue statements (3 in the main text, 3 in the note): control eligibility, sex labels, shared preparation.
2. Nikita confirms PBS or DPBS for the reference salts.
3. Turn violet and settled blue text red. Reviewers should see one color.
4. Compile all three files. Accept only zero errors and zero undefined references.
5. Compare every quote in the note with the manuscript.
6. Search for old values and names: 0.746, 0.796, 0.743 as an AUC, "hydrogen-bonded", "carotenoid-to-carbonyl", "acquisition mode".
7. Generate `main_R1_black.tex` from the red file.
8. Upload to Overleaf with `glycerol_biological_signal.pdf` and `glycerol_residuals.pdf`, which are missing there.
9. Check whether the journal needs a declaration on generative AI use.

## 5. What this plan does not do

- No new classifier, no refit of the primary models, no new cohort test beyond the direction check in Step 2.
- No removal of the C--H block. It stays with no molecular conclusion.
- No claim that vesicles are fewer, that composition changed, or that composition is unchanged.
