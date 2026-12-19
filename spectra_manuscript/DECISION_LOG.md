# Revision Decision Log — SAA-D-26-06582 (R1)

Manuscript: *Participant-level Raman spectroscopy of circulating EV-enriched fractions reveals distributed spectral differences in ischemic stroke patients*
Journal: *Spectrochimica Acta Part A: Molecular and Biomolecular Spectroscopy*
Decision: Minor Revision (Reviewer 1: 2026-12-15; Reviewer 2: 2026-12-19)

---

## 2026-12-19 — Round R1 initialization and baseline audit

- **Comments:** Setup (Steps 0–3 of `manuscript-revision-emanuele`), pre-edit bibliography and data audit.
- **Decision:** Created `revision_note_R1.tex` (verbatim comments from `Revision1/SAA-D-26-06582-reviews.pdf`, empty replies), `main_R1_red.tex` (clean copy of `main.tex`), `REVISION_RULE.md`, and `DECISION_LOG.md`. Held all manuscript content edits pending user approval of the comment map and factual confirmations on control cohort definition/ethics, stroke sample counts and collection protocol, and DPBS buffer blank availability.
- **Why:** Follows `REVISION_RULE.md` rules 1–4 and avoids assuming unverified clinical, ethical, or experimental facts.
- **Where:** `spectra_manuscript/revision_note_R1.tex`, `spectra_manuscript/main_R1_red.tex`, `spectra_manuscript/REVISION_RULE.md`, `spectra_manuscript/DECISION_LOG.md`.
- **Audit findings logged before editing:**
  - Crossref audit of all 30 cited entries in `cas-refs.bib` (`hallucinator-cli` not installed): `[14]` (`hurlbert1984`) lacks DOI `10.2307/1942661`; `[15]` (`lazic2010`: *Frontiers in Neurology* 1:130) does not exist on Crossref/PubMed/Frontiers and should be replaced with Lazic (2010), *BMC Neuroscience* 11:5 (`10.1186/1471-2202-11-5`); `[17]` (`gualerzi2025`) lacks `volume = {86}` (causing `elsarticle-num.bst` to omit the space before the DOI). All other 27 cited entries verified valid (including `bracht2024` pages `497--508` via PubMed/PMC).
  - Preprocessed store exact counts: 242 samples (192 stroke samples from 95 paired + 2 single-sample stroke participants; 50 control samples), 726 mapped areas per block, 18,150 spectra per block.
  - `data/clinical_master.csv` contains clinical records for 48/50 spectral controls (47 with age: median 58.0 years, IQR 55.0--65.0, range 42--76; 25/47 hypertension, 24/47 hyperlipidemia/lipid-lowering drug, 8/47 diabetes, 12/47 statins), showing the graphical abstract label "Healthy controls" is inaccurate.
  - Pre-normalization vs normalized 21-window comparison shows 7 low-wavenumber fingerprint bands (`821`--`1112` cm$^{-1}$) are positive only after SNV normalization ($p \ge 0.113$ pre-normalization) and `2937` cm$^{-1}$ flips sign from $r=-0.199$ pre-normalization to $r=+0.202$ after area normalization, empirically supporting normalization closure.
  - Hierarchical variance across normalized spectra shows substantial within-participant between-sample variance alongside within-sample between-area variance; interpretation depends on whether paired stroke samples are longitudinal visits or technical repeats.
- **Verification:** Compiled `revision_note_R1.tex` and `main_R1_red.tex` cleanly with `pdflatex` (0 errors).

---

## 2026-12-19 — Plan 1 executed (Comment 2.6: bibliography completeness and consistency)

- **Comments:** Reviewer 2, Comment 2.6 (`[14]`, `[15]`, `[17]` incomplete entries and formatting consistency); author also confirmed Q1 (Option A: use `Controls` throughout, reconcile with available metadata, aggregate summaries only), Q2 (Option A: no DPBS blanks available), and Q3 (Option A: reconcile counts and technical-replicate protocol).
- **Decision:** Approved by user (`Plan 1`, Option A). Updated `[14]` (`hurlbert1984`), replaced non-existent `[15]` (`lazic2010`) with Lazic (2010) *BMC Neuroscience* 11(1):5, added `volume={86}` and braced `{Parkinson's}` in `[17]` (`gualerzi2025`), and harmonized journal-title and proper-noun capitalization across the remaining 12 cited entries in `cas-refs.bib`. Rejected Option B (editing only `[14]`, `[15]`, `[17]`) because Reviewer 2 explicitly requested consistent formatting across the reference list. Kept `.bib` free of `\textcolor{red}` so `SI.tex` and `main_R1_black.tex` remain clean.
- **Where:** `spectra_manuscript/cas-refs.bib` (`hurlbert1984`, `lazic2010`, `gualerzi2025`, plus 12 capitalization updates), `spectra_manuscript/revision_note_R1.tex` (`\rreply{}` for Comment 2.6).
- **What was done:** Added `doi={10.2307/1942661}` and `Ecological Monographs` to `hurlbert1984`; replaced `lazic2010` with *BMC Neuroscience* `11(1):5`, `doi={10.1186/1471-2202-11-5}`; added `volume={86}` and `{Parkinson's}` to `gualerzi2025` (restoring the `.` and space before the DOI in `elsarticle-num.bst`); standardized capitalization in `lee2020`, `horgan2020`, `jensen2024`, `koster2021`, `imanbekova2021`, `zhang2020`, `gualerzi2017`, `gualerzi2019`, `potcoava2021`, `hobro2007`, `czamara2015`; wrote Comment 2.6 reply.
- **Verification:** Ran `pdflatex` + `bibtex` + `pdflatex` (x2) on `main_R1_red.tex` and `SI.tex`, and `pdflatex` (x2) on `revision_note_R1.tex` — all exited with code 0, zero BibTeX warnings, zero undefined citations/references. Verified `main_R1_red.bbl`: all 30 cited entries carry valid DOIs and `[17]` outputs `Redox Biology 86 (2025) 103841. \newblock \href{...}`.

---

## 2026-12-19 — Plan 2 executed (Comment 2.5: Figure 5A distinguishable block colors)

- **Comments:** Reviewer 2, Comment 2.5 (Figure 5A plotted `1300 block` and `2850 block` in identical orange).
- **Decision:** Approved by user (`Plan 2`). Switched `_draw_clinical_association_panels()` from uniform `#F4A261` evidence-status color to the repository's colorblind-safe Okabe--Ito `REGION_COLORS` (`1300`: `#0072B2` blue circles; `2850`: `#E69F00` orange triangles), keeping white marker outlines and dual color+shape encoding. Rejected re-exporting Panels 5B--5D to avoid filename/style drift against the submitted panels.
- **Where:** `scripts/generate_manuscript_figures.py` (`L37-L46`, `L907-L923`), `spectra_manuscript/figures/clinical_null_candidates.pdf`, `spectra_manuscript/revision_note_R1.tex` (`\rreply{}` for Comment 2.5).
- **What was done:** Imported `REGION_COLORS` (removing unused `_classify_candidate` import), plotted `1300 block` in `#0072B2` (`o`) and `2850 block` in `#E69F00` (`^`), regenerated Panel A from `integrated_candidate_regions.csv` under `set_gallery_theme()` + `set_manuscript_theme()` + `CLINICAL_RC` to match sibling panels in Figure 5, copied only Panel A to `spectra_manuscript/figures/clinical_null_candidates.pdf`, and filled the Comment 2.5 reply.
- **Verification:** `ruff check scripts/generate_manuscript_figures.py` passed; `pytest tests/test_manuscript_output_integrity.py` passed (`14 passed`); visually inspected regenerated `clinical_null_candidates.pdf` confirming distinct Okabe--Ito blue/orange markers, matching legend, and gallery+manuscript grid/spine consistency; compiled `main_R1_red.tex` and `revision_note_R1.tex` cleanly (exit code 0).
