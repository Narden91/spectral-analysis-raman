# Journal Target Report for `ml_paper/main.tex`

*Generated: 2026-11-30 | Manuscript: Paired technical-repeat Raman representations of plasma extracellular-vesicle-enriched fractions for circulating lipid prediction in ischemic stroke*

## Executive Summary

The manuscript (`ml_paper/main.tex`) presents a participant-weighted paired signal-to-disagreement representation for Raman microspectroscopy of size-exclusion chromatography (SEC) plasma extracellular-vesicle (EV)-enriched fractions ($N = 92$ ischemic stroke participants, 180 technical samples). Its strongest scientific asset is methodological and statistical rigor: strict prevention of pseudoreplication across a four-level measurement hierarchy, separation of covariate-driven repeatability from isolated spectral-contribution agreement, and a 17-scenario ($\times 1{,}000$ repetitions) simulation study calibrating a centered studentized participant-multiplicity bootstrap inside $5 \times 3$ nested cross-validation. Its main vulnerability at editorial triage is a negative primary clinical prediction finding: adding paired spectral scores to covariates increased held-out low-density lipoprotein cholesterol (LDL-C) mean squared error (MSE) by 8.35% ($\widehat{\Delta} = -0.0810$), alongside candidly disclosed pre-analytical unknowns (unconfirmed lipid assay method, fasting status, and exact repeated preparation steps).

Because clinical biomarker and high-impact biosensor journals prioritize positive diagnostic gains over baseline covariates, submitting there carries a high desk-reject risk. Acceptance odds are highest in journals that treat validation methodology, chemometric boundary conditions, vibrational characterization, or technically sound negative results as primary contributions. The top three targets are:

1. ***Chemometrics and Intelligent Laboratory Systems* (Elsevier):** Best methodological fit and zero LaTeX reformatting (`elsarticle` + Highlights already match).
2. ***Journal of Raman Spectroscopy* (Wiley):** Highest domain acceptance rate (~55-60%) with fast initial review (~29 days) and 2027 FinELib Open Access APC coverage for University of Eastern Finland (UEF) authors.
3. ***Scientific Reports* (Springer Nature):** Strongest protection against negative-endpoint desk rejection (~50% acceptance rate under a technical-soundness mandate), with direct precedent from the IBioStroke cohort.

---

## 1. Multi-Perspective Manuscript Triage

Synthesizing five review perspectives (Editor-in-Chief, Methodology, Domain Spectroscopy, Cross-Disciplinary Clinical Translation, and Devil's Advocate) across `ml_paper/main.tex` and the underlying implementation (`src/analysis/paired_lipid/cohort.py`, `src/analysis/paired_lipid/nested_cv.py`, `src/analysis/paired_lipid/synthetic.py`) establishes what reviewers will praise and challenge:

### Strengths Reviewers Will Reward
- **Hierarchy-aware estimation without pseudoreplication:** Preserving `participant -> technical sample -> map -> retained pixel` inside participant-grouped $5 \times 3$ nested cross-validation (`evaluate_nested_cohort` in `src/analysis/paired_lipid/nested_cv.py`) directly addresses one of the most frequent causes of rejection in bio-Raman machine learning.
- **Decomposition of repeatability:** Separating full-prediction agreement ($\mathrm{ICC}(A,1) = 0.888\text{--}0.973$, inflated by shared participant covariates) from isolated spectral-contribution agreement ($\mathrm{ICC}(A,1) = 0.509\text{--}0.861$), and pairing ICC with between-participant standard deviation, Bridgeford discriminability ($0.675\text{--}0.904$), and cross-repeat retrieval ($3\text{--}8\times$ chance), provides a reusable reporting template for replicate spectroscopy.
- **Empirically calibrated cross-validation uncertainty:** Standard cross-validation intervals lack finite-sample coverage guarantees (Bates et al., 2024; Bengio and Grandvalet, 2004). Testing 2,000-draw studentized multiplicity bootstrap intervals across 17 synthetic scenarios ($\times 1{,}000$ repetitions against a 25,000-participant external target) met 32 of 34 Wilson coverage criteria with zero interval failures and 99.7% detection at signal strength 0.5.
- **Mechanistic demonstration that repeatability does not imply predictability:** Both cohort loadings (peaking at $1721~\text{cm}^{-1}$ C=O and $1440~\text{cm}^{-1}$ $\text{CH}_2/\text{CH}_3$ windows with <0.02 SD LDL-C tertile separation) and synthetic stress tests (shared preparation and correlated sample errors yielding spectral $\mathrm{ICC} > 0.92$ without predictive gain) explain why serum Raman/PLS lipid performance does not transfer automatically to normalized SEC-isolated plasma fractions.

### Vulnerabilities Triggering Rejection at Misaligned Venues (Devil's Advocate Check)
- **Non-improving primary endpoint:** Paired Raman representations increased held-out LDL-C MSE relative to covariates alone ($1.0509$ vs. $0.9699$), yielded negative calibration slopes, and did not outperform 21 fixed Raman windows or PLS on descriptive secondary endpoints (HDL-C: $-3.93\%$ vs. $-7.88\%$ for fixed bands; triglycerides: $-4.86\%$ vs. $-9.52\%$ for fixed bands and $-9.49\%$ for PLS).
- **Subspace instability across training partitions:** Paired subspaces aligned closely in only one of ten outer-fold pairs (folds 2 and 4, $3.11^\circ$), diverging by up to $85.64^\circ$ in others at $N = 92$.
- **Pre-analytical and clinical metadata limits:** Unconfirmed laboratory lipid units on the raw clinical sheet, unknown fasting status and Friedewald vs. direct LDL-C assay status, undocumented independent stages between repeats $A$ and $B$, post-exploratory design locking, and single-center internal validation.

---

## 2. Top 3 Target Journals Ranked by Acceptance Probability

| Rank | Journal | Publisher | Impact & JUFO | Selectivity & Review Speed | Format & UEF / FinELib Open Access Fit (2026-2027) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | ***Chemometrics and Intelligent Laboratory Systems*** | Elsevier | JIF ~3.7 · Q1/Q2 (Spectroscopy / Analytical Chem) · **JUFO 1** | Moderate (~30-35%; high receptivity to validation studies) · ~11 weeks to first decision | **Ready as-is** (`elsarticle`, 5 Highlights $\le 85$ chars, `elsarticle-num`). *Caution:* FinELib-Elsevier agreement expires Dec 31, 2026 with 2027 renewal uncertainty; check Green OA self-archiving in UEF eRepo if 2027 hybrid APC coverage lapses. |
| **2** | ***Journal of Raman Spectroscopy*** | Wiley | JIF ~2.2 · Q2 (Spectroscopy) · **JUFO 1** | **High (~55-60% publisher-reported)** · ~29 days median to first decision | Minor template conversion from `elsarticle`. **Zero out-of-pocket APC** under the FinELib-Wiley 2025-2027 Read & Publish deal (annual Finnish quota resets Jan 2027). |
| **3** | ***Scientific Reports*** | Springer Nature | JIF ~3.8 · Q1 (Multidisciplinary) · **JUFO 1** | **High (~50%)** · Technical-soundness peer review (no positive-result gatekeeping) | Standard Nature submission template (PDF/LaTeX). Excluded from FinELib Springer Compact hybrid deal (~EUR 2,190 Gold OA APC via project grant funds). |

---

### Target 1: *Chemometrics and Intelligent Laboratory Systems* (Elsevier)

**Why it maximizes acceptance probability for this manuscript:**
In clinical or sensor journals, a negative primary LDL-C contrast ($\widehat{\Delta} = -0.0810$) is treated as a failed assay. In *Chemometrics and Intelligent Laboratory Systems*, preventing data leakage and pseudoreplication in hierarchical spectra, isolating spectral repeatability from clinical covariates, and validating studentized nested-CV bootstrap coverage via 17,000 simulated datasets *is* the primary scientific contribution. The manuscript already uses `\documentclass[preprint,12pt]{elsarticle}`, includes compliant Elsevier `highlights`, formats references with `elsarticle-num`, and cites Wold et al. (2001) from this journal (`ml_paper/references.bib`).

**Recommended submission positioning:**
- Emphasize the generalizable evaluation framework for replicate vibrational spectroscopy with clinical covariates and the mathematical/simulation proof of when generalized signal-to-disagreement directions diverge from supervised targets.
- Frame the IBioStroke EV-enriched cohort ($N = 92$) as a rigorous empirical stress test demonstrating why reporting spectral ICC or retrieval without held-out covariate-adjusted prediction misleads biomarker studies.
- *Alternative Elsevier sibling if faster vibrational-spectroscopy turnaround is preferred:* ***Vibrational Spectroscopy*** (Elsevier, JIF ~3.1, JUFO 1, 4-8 weeks to first decision, identical `elsarticle` format).

**FinELib / Research Council of Finland note (as of November 30, 2026):**
Because Research Council of Finland grants (PREIN Flagship 368653, GeneCellNano 323669) require immediate Open Access and FinELib's multi-year Elsevier contract ends December 31, 2026 amid renewal negotiations, confirm with UEF Library whether 2027 Elsevier hybrid APCs are covered or whether immediate repository self-archiving (Accepted Author Manuscript under Rights Retention / Plan S) will be used upon acceptance in 2027.

---

### Target 2: *Journal of Raman Spectroscopy* (Wiley)

**Why it maximizes acceptance probability for this manuscript:**
Among dedicated spectroscopy venues, *Journal of Raman Spectroscopy* combines a high publisher-reported acceptance rate (**55-60%**) and rapid first decisions (~29 days median) with deep appreciation for pixel/map quality control (`Table 1` in `ml_paper/main.tex`), vibrational band assignments (`Table 2`, citing Czamara et al., 2015 in *JRS*), and realistic methodological assessments of biological matrices. Reviewers in *JRS* are actively interested in why dried-droplet coffee-ring Raman spectra of SNV/area-normalized SEC plasma fractions exhibit strong repeatable inter-individual variance in the $1721~\text{cm}^{-1}$ carbonyl (C=O) and $1440~\text{cm}^{-1}$ $\text{CH}_2/\text{CH}_3$ lipid windows while carrying minimal contrast across clinical LDL-C tertiles.

**Recommended submission positioning:**
- Highlight the two-block ($734\text{--}1788$ and $2451\text{--}3197~\text{cm}^{-1}$) coffee-ring microspectroscopy protocol, channel-by-channel signal-to-disagreement mapping, and the analytical distinction between whole-serum Raman lipid quantification and normalized SEC EV-enriched fractions containing co-isolated lipoproteins.

**FinELib / Research Council of Finland note:**
Wiley's 2025-2027 Read & Publish agreement with FinELib includes *Journal of Raman Spectroscopy*. Although Finland's 2026 Wiley article quota exhausted in autumn 2026, a manuscript submitted now will receive its final acceptance decision in 2027 after the fresh annual national quota resets in January, enabling CC BY Open Access at no charge to UEF authors.

---

### Target 3: *Scientific Reports* (Springer Nature)

**Why it maximizes acceptance probability for this manuscript:**
If avoiding novelty-based or outcome-direction desk rejection is the overriding priority, *Scientific Reports* evaluates manuscripts strictly on experimental, statistical, and analytical validity (~50% acceptance rate) and explicitly welcomes well-powered negative and cautionary findings. Two closely connected papers in `ml_paper/references.bib` appeared in *Scientific Reports*: the parent IBioStroke cohort's negative genetic association study (Dec-Cwiek et al., 2025) and the foundational study showing that LDL mimics plasma EVs during isolation (Sodar et al., 2016). Furthermore, unlike *PLOS ONE* (which enforces strict public raw-data deposition rules that routinely stall consent-restricted hospital cohorts when data are available only "from the corresponding author on reasonable request"), Springer Nature policies explicitly accommodate GDPR- and ethics-restricted human clinical cohorts when aggregate data underlying all figures and tables are supplied in the Supplementary Material (`ml_paper/main.tex`, lines 480-482).

**Recommended submission positioning:**
- Position the paper at the intersection of liquid-biopsy EV characterization, biophotonics, and TRIPOD+AI-aligned clinical machine learning validation (Collins et al., 2024), emphasizing how rigorous nested validation prevents false biomarker claims in stroke EV cohorts.

**FinELib / Research Council of Finland note:**
*Scientific Reports* is a fully Gold OA journal and is not covered by FinELib's 2026-2027 Springer Compact hybrid agreement; budget ~EUR 2,190 from Flagship/institutional OA funds if selecting this venue.

---

## 3. Candidate Venues Excluded from the Top 3 (High Rejection or Friction Risk)

- ***Biosensors and Bioelectronics* / *Analytical Chemistry*:** High desk-reject probability (>75% overall rejection) because editors require superior diagnostic sensitivity/MSE reduction over clinical covariates and orthogonal multi-center validation.
- ***Spectrochimica Acta Part A: Molecular and Biomolecular Spectroscopy*:** Although an `elsarticle` Q1 spectroscopy journal (JIF ~5.0), editorial screening routinely declines negative quantitative/diagnostic studies unless accompanied by a novel molecular structure assignment or physical-chemistry mechanism.
- ***Analytical and Bioanalytical Chemistry* / *Analyst* (RSC):** Strong analytical chemistry venues (covered by FinELib Springer Compact and FinELib-RSC 2026-2027 OA deals), but bioanalytical reviewers typically require verified molar/mass clinical assay units, known fasting/assay protocols, and wet-lab lipoprotein/tetraspanin controls (Western blot, ELISA, or TEM) that cannot be added retroactively.
- ***Journal of Extracellular Vesicles*:** Strict MISEV2023 / MIBlood-EV pre-analytical documentation expectations (fasting, collection-to-isolation timing, orthogonal vesicle purity markers analyzed in-study) make unrecorded pre-analytical clinical metadata a major review barrier.
- ***PLOS ONE*:** Welcomes negative results, but its data policy rejects "available from the corresponding author on reasonable request" for restricted human data unless an independent institutional ethics/data-access committee contact is provided.

---

## 4. Pre-Submission Checklist to Raise Acceptance Odds

Before submitting `ml_paper/main.tex` to any of the top three journals, complete four quick compliance updates identified during manuscript audit:

1. **Add a `Competing Interests` (Declaration of Interest) subsection** under `Declarations` (`ml_paper/main.tex`, lines 475-492). Every Elsevier, Wiley, and Springer Nature submission portal requires an explicit conflict-of-interest statement in the manuscript file.
2. **Add missing CRediT writing roles and AI disclosure (if applicable)** (`ml_paper/main.tex`, lines 483-489). `Author Contributions` currently lists Conceptualization, Formal analysis, Methodology, Software, Data curation, and Supervision, omitting **Writing - original draft** and **Writing - review & editing**, which journal metadata checks require. Include a standard generative-AI disclosure paragraph if AI tools assisted language editing or preparation.
3. **Archive the analysis code and synthetic cohort generator with a public DOI (Zenodo/GitHub)** (`ml_paper/main.tex`, lines 480-482). Participant-level clinical and Raman data must remain restricted, but `src/analysis/paired_lipid/synthetic.py` (`generate_synthetic_cohort`) reproduces the simulation benchmark without private patient records. Replacing "code... available... on reasonable request" with a permanent Zenodo DOI strengthens credibility with chemometrics and statistics reviewers.
4. **Report cohort descriptive statistics and nominal units for recorded lipids** (`ml_paper/main.tex`, lines 148, 378, 468). Confirm with the Krakow IBioStroke investigators whether the recorded scale corresponds to $\text{mmol/L}$ (as named in `src/analysis/paired_lipid/cohort.py`: `ldl_mmol_l`, `hdl_mmol_l`, `triglycerides_mmol_l`) and state the cohort mean/SD or median/IQR of LDL-C, HDL-C, triglycerides, and platelets so reviewers can interpret $\mathrm{MSE} = 1.0509$ and $\mathrm{RMSE} = 1.0252$ in biological context.
5. **Verify computational resource acknowledgment** (`ml_paper/main.tex`, `Acknowledgments` subsection). Added CSC's standard bibliometric string naming the Roihu system (`"The authors wish to acknowledge CSC -- IT Center for Science, Finland, for computational resources on the Roihu supercomputer."`); optionally append `(project 2019570)` if your CSC project reporting requires the allocation identifier.

---

## 5. Sources & Evidence Base

1. **Manuscript & Codebase:** `ml_paper/main.tex`, `ml_paper/references.bib`, `docs/research_design.md`, `src/analysis/paired_lipid/cohort.py`, `src/analysis/paired_lipid/nested_cv.py`, and `src/analysis/paired_lipid/synthetic.py`.
2. **Journal Aims, Scope & Metrics:** Elsevier (*Chemometrics and Intelligent Laboratory Systems*, *Spectrochimica Acta Part A*, *Vibrational Spectroscopy*), Wiley (*Journal of Raman Spectroscopy*, *Journal of Chemometrics*, *Journal of Biophotonics*), Springer Nature (*Scientific Reports*, *Analytical and Bioanalytical Chemistry*), RSC (*Analyst*), and PLOS (*PLOS ONE*) author portals and JCR/CiteScore records.
3. **Finnish Classification & Open Access Consortia (2026-2027):** Julkaisufoorumi (JUFO Portal, CSC Finland) level classifications; FinELib transformative agreement notices for Elsevier (agreement expiring Dec 31, 2026), Wiley (2025-2027 Read & Publish), Springer Compact (2026-2027 hybrid coverage), and Royal Society of Chemistry (2026-2027 Read & Publish).
