# Cohort, Wet-Lab, Acquisition, and Preprocessing Reference for the ML Manuscript

This document consolidates the experimental, clinical, and spectroscopic facts from [spectra_manuscript/main_R1_red.tex](../spectra_manuscript/main_R1_red.tex) and [spectra_manuscript/SI.tex](../spectra_manuscript/SI.tex) and reconciles them with the checked clinical master ([data/clinical_master.csv](../data/clinical_master.csv), [data/clinical_master_notes.md](../data/clinical_master_notes.md)), the outcome-free diagnostics in `Results_manuscript_ml/glycerol_diagnostics/`, and the active study design ([docs/research_design.md](../docs/research_design.md)).

---

## 1. Study Origin, Ethics, and Clinical Cohort

- **Parent Study**: IBioStroke (*Identification and Clinical Validation of Biomarkers for Long-Term Outcome After Cerebral Ischemia*), "Comprehensive Stroke Center", University Hospital in Krakow, Poland.
- **Enrollment Window**: July 18, 2020 to December 14, 2022.
- **Ethics Approval**: Jagiellonian University Ethical Committee, approval no. `1072.6120.118.2020`. Written informed consent was obtained from all stroke participants in accordance with the Declaration of Helsinki.
- **Inclusion Criteria (Parent Stroke Cohort)**:
  - Age $\ge 18$ years.
  - Acute ischemic stroke meeting the World Health Organization definition.
  - Signed informed consent.
- **Exclusion Criteria (Parent Stroke Cohort)**:
  - Pre-stroke modified Rankin Scale ($\mathrm{mRS}$) score $> 2$.
  - Pre-stroke diagnosis of dementia or depression.
  - Concomitant chronic neurodegenerative disorder, chronic autoimmune disorder, or active malignancy.

---

## 2. Reconciled Cohort Counts & Pre-Analytical Structure

When drafting the manuscript, **do not copy outdated statements** from earlier `spectra_manuscript` drafts where they conflict with the verified clinical checks in `data/clinical_master_notes.md`, `AGENT_LEARNINGS.md`, and `Results_manuscript_ml/glycerol_diagnostics/`:

| Topic | Statement in companion `spectra_manuscript` drafts | Verified Status for `ml_paper` (`docs/research_design.md`, `data/clinical_master.csv`, `Results_manuscript_ml/glycerol_diagnostics/`) |
|---|---|---|
| **Stroke participant linkage** | Reports 97 stroke participants (45 female, 52 male) using folder-derived sex labels. | **97 stroke participants** have spectral folders, but **5 records have `SEX_FOLDER_CONFLICT`** (`spectral_link_status = identity_review_required`). Excluding unresolved identity conflicts leaves **92 identity-verified stroke participants** (**90 with paired technical sample labels**, **2 with a single sample label**). After map QC (at least two retained maps per spectral block), **88 have two eligible technical samples and 4 have one** (**180 eligible samples**; 13,174 retained fingerprint pixels out of 17,725 across all stored stroke spectra): pixel QC rejected two of three C–H maps in one sample of each of two participants. |
| **Meaning of paired stroke samples** | Earlier submission text described longitudinal 6 h and 3-month collections; R1 companion text aligns with single-collection technical replicates. | Investigator confirmation recorded on 21 October 2026 states that the **paired stroke samples (`A` and `B`) are technical replicates from a single blood collection**, not longitudinal visits. Never infer longitudinal change from sample pairs. Which specific preparation stages (`SEC`, `UFC8010`, thawing, or CaF$_2$ spotting) were independently repeated between `A` and `B` remains `unverified` (`T03`). |
| **Control cohort role & metadata** | Includes 50 controls (40 female, 10 male by folder) in case-control models. | Standalone `data/clinical_master.csv` records clinical age for **47 spectral control participants** (37 women, 10 men), with 2 raw control folders lacking clinical records and 1 control filename/folder conflict. Controls have **no recorded lipid values** (`ldl_mmol_l`, `hdl_mmol_l`, `triglycerides_mmol_l`) and only 1 technical sample per participant, so controls do not enter the lipid-prediction models. |
| **Acquisition modes (`FP` vs `SS`) & sample blocks** | Companion `FP` and `SS` filename tokens (`src/metadata/parser.py:L41`). | Across the 180 stroke samples, **73 are `FP`** (median glycerol scale $\alpha = 0.5842$, median $1657~\text{cm}^{-1} = 7.39$) and **107 are `SS`** (median $\alpha = 1.2256$, **$2.10\times$ shift**, median $1657~\text{cm}^{-1} = 20.13$), with **0/360** within-sample map mixing and **0/180** cross-block mixing. Of 88 pairs, **52 are `SS->SS`**, **35 are `FP->FP`**, and **1 is a mixed `SS->FP` pair** (`sid 74->75`). Sample numbers span two blocks ($44\text{--}191$ and $200\text{--}250$), with **84/88 consecutive pairs** (`0` crossing blocks). **Block `200--250`** contains **41 samples** (**85.37% `SS`**) and correlates negatively with female sex (**`sex_female r = -0.5207`**, $p = 1.03\times10^{-7}$). Physical hardware settings for `FP`/`SS`, why the mixed pair switched `SS->FP`, and physical processing order behind sample numbers `1--250` and the block sex skew remain `unverified` (`T02`–`T03`). |
| **`1721 cm^-1` contiguous-run batch artifact** | Early window lists labeled `1721 cm^-1` as lipid carbonyl; companion R1 notes an intermittent band. | Narrow peak (`FWHM = 17.0 cm^-1`) exceeding `SNR > 5` in **42/180 samples** (**23/92 participants**), clustered in 5 contiguous sample-number runs (`60--69`, `118--120`, `155--159`, `173--179`, `236--247`). Independent Wald--Wolfowitz runs tests reject random order (**participant runs `z = -4.630, p = 3.66e-6`**; sample runs `z = -9.715, p = 2.59e-22`). Technical agreement is high (**`ICC(A,1) = 0.946` raw**, `0.954` residualized), while within-map spatial variation is low (`CV = 0.298`, $\rho = 0.002$ vs $851~\text{cm}^{-1}$ and $-0.035$ vs $1658~\text{cm}^{-1}$). Its physical/chemical origin remains `unverified` (`T02`). |
| **Laboratory anchor completeness & units** | Focuses on MoCA ($\mathrm{MoCA}_{\text{baseline}}$, $\mathrm{MoCA}_{3\text{m}}$, $\Delta\mathrm{MoCA}$), RBANS, and ASPECTS. | `ldl_mmol_l`, `hdl_mmol_l`, `triglycerides_mmol_l`, and `plt_10e9_l` are populated for all **92 identity-verified stroke participants**. Units (`mmol/L` for lipids, $10^9/\mathrm{L}$ for platelets) are marked `assumed` in `data/clinical_master_dictionary.csv`; lipid/platelet units, fasting status, draw-to-isolation timing, direct assay vs. Friedewald LDL-C determination, and statin reference timing remain `unverified` (`T03`) and are stated as explicit limitations. |

---

## 3. EV-Enriched Fraction Isolation Protocol (SEC + Ultrafiltration)

- **Starting Material**: Human plasma stored at $-80\,^\circ\text{C}$.
- **Clarification**: Thawed and centrifuged at $3{,}000 \times g$ for $10\text{ min}$ at $4\,^\circ\text{C}$ to remove residual cells and debris.
- **Size-Exclusion Chromatography (SEC)**:
  - $0.5\text{ mL}$ clarified supernatant loaded onto a `qEVoriginal/35 nm` column (cat. no. `ICO-35-100`, Izon Science) equilibrated with $0.2\,\mu\text{m}$-filtered DPBS (cat. no. `D8537`, Sigma-Aldrich; $\approx 9.57\text{ mM}$ total phosphate).
  - Void volume: $2.0\text{ mL}$ DPBS discarded.
  - Purified collection: Sequential $0.4\text{ mL}$ fractions 2–4 pooled ($1.2\text{ mL}$).
- **Ultrafiltration Concentration**:
  - Pooled fractions 2–4 transferred to an Amicon Ultra-4 centrifugal filter unit ($10\text{ kDa}$ MWCO, cat. no. `UFC8010`, MilliporeSigma).
  - Centrifuged at $4{,}000 \times g$ for $40\text{ min}$ at room temperature.
  - Adjusted to $100\,\mu\text{L}$ final volume with DPBS and stored at $-80\,^\circ\text{C}$.
  - **Unverified pre-analytical records (`T03`)**: Whether `UFC8010` membranes were pre-rinsed before loading, direct `UFC8010` DPBS filtrate blanks on $\text{CaF}_2$, and cohort-level NTA particle counts remain `unverified`. Without pre-rinse blanks, non-volatile glycerol carryover dominates the dried deposits (median **92.66%** of positive fingerprint area and **88.92%** of positive C–H area across all 180 stroke samples; `180/180` samples have $851 > 1657~\text{cm}^{-1}$ and `178/180` have $851~\text{cm}^{-1} \ge 50$ counts).
- **Nanoparticle Tracking Analysis (NTA)**:
  - Instrument: NanoSight NS300 (Malvern Panalytical) with NTA software v3.2.
  - Dilution: $0.2\,\mu\text{m}$-filtered DPBS to 20–60 particles/frame.
  - Acquisition: Three $30\text{ s}$ videos per sample at $25\,^\circ\text{C}$ under constant syringe-pump flow, camera level 14, detection threshold 4.
- **MISEV2023 / MIBlood-EV Nomenclature Constraint**:
  - Because SEC and NTA do not separate extracellular vesicles from co-isolated lipoproteins (LDL, VLDL, HDL, chylomicron remnants) or residual protein complexes, preparations are strictly termed **circulating EV-enriched fractions**.

---

## 4. Raman Microspectroscopy Acquisition Protocol

- **Pre-Measurement Preparation**:
  - Thawed at room temperature, vortexed, and briefly centrifuged ($\le 10\text{ s}$).
  - Note: For about 10 early samples, initial setting adjustments required 2–3 thawing cycles.
- **Substrate & Droplet Deposition**:
  - $1.5\,\mu\text{L}$ droplet deposited onto a $\text{CaF}_2$ substrate (LaserOptex Inc., China) pre-rinsed with deionized water and $70\%$ ethanol.
  - Dried for $10\text{--}20\text{ s}$ with a hot-air dryer held $20\text{--}30\text{ cm}$ from the substrate (substrate temperature $\le 30\,^\circ\text{C}$; ambient $21.5\,^\circ\text{C}$, $45\%$ relative humidity).
- **Spectrometer & Optics**:
  - Instrument: Renishaw inVia Qontor Raman microscope with CCD detector.
  - Excitation: $785\text{ nm}$ laser at $100\%$ nominal output ($\approx 50\text{ mW}$ source power; incident power at sample not independently metered).
  - Grating & Objective: $1200\text{ lines/mm}$ grating, $50\times$ objective ($\mathrm{NA} = 0.75$, lateral spatial resolution $\approx 1\,\mu\text{m}$).
  - Calibration: Internal silicon reference band at $520.5\text{ cm}^{-1}$. An instrument-matched C–H glycerol reference free of the ambient Hg I lamp line at $2877.2\text{ cm}^{-1}$ remains `unverified` (`T02`–`T03`).
- **Spectral Regions & Spatial Mapping**:
  - **Fingerprint block** (centered at $1300\text{ cm}^{-1}$): $3\text{ s}$ exposure, 2 accumulations; locked trimmed analytical grid **$734\text{--}1788\text{ cm}^{-1}$** ($1\text{ cm}^{-1}$ spacing, **1,055 channels**).
  - **C–H stretching block** (centered at $2850\text{ cm}^{-1}$): $4\text{ s}$ exposure, 2 accumulations; locked trimmed analytical grid **$2451\text{--}3197\text{ cm}^{-1}$** ($1\text{ cm}^{-1}$ spacing, **747 channels**).
  - **Spatial Hierarchy per Technical Sample**: 3 physical areas (maps) within the coffee-ring region of the dried droplet per sample and block; each area is a $5 \times 5$ grid of 25 pixels spanning $5\,\mu\text{m} \times 5\,\mu\text{m}$ ($1\,\mu\text{m}$ step size), yielding 75 raw pixel spectra per sample and block.

---

## 5. Locked Preprocessing Sequence & 21-Window Registry

### Preprocessing Sequence (`docs/preprocessing.md` & `spectra_manuscript/main_R1_red.tex` Table 1)
1. **Dead / saturated pixel screen**: Minimum spectral SD $= 1.0$; saturation threshold $= 65{,}000$.
2. **Positive cosmic-ray correction**: Spatial-neighbor $z$-threshold $= 8$, maximum width $= 3$ channels, 8 neighbors, half-window $= 10$, maximum corrected fraction $= 0.02$.
3. **Edge trimming & locked-grid linear interpolation**: $\sim 15\text{ cm}^{-1}$ edge trim; linear interpolation onto $734\text{--}1788\text{ cm}^{-1}$ and $2451\text{--}3197\text{ cm}^{-1}$ ($1\text{ cm}^{-1}$ step) with zero extrapolation.
4. **Baseline correction**: arPLS ($\lambda = 10^6$, max 100 iterations, convergence $0.001$); signed residuals preserved without zero-clipping (`area_summary_bc` retained alongside `area_summary`, matching saved summaries within $4.4\times 10^{-16}$ in fingerprint and $1.0\times 10^{-16}$ in C–H).
5. **Quality control SNR check**: Minimum $\mathrm{SNR} = 5$ in region-specific anchor windows; minimum 4 retained pixels per map.
6. **Smoothing**: Savitzky–Golay order 2 (7-channel window in fingerprint; 9-channel window in C–H).
7. **Block-specific normalization**:
   - Fingerprint ($734\text{--}1788\text{ cm}^{-1}$): Standard Normal Variate (**SNV**).
   - C–H stretching ($2451\text{--}3197\text{ cm}^{-1}$): **Trapezoidal area** normalization.

### 21 Raman Windows (`Tab. 2` in `ml_paper/main.tex`; Software Registry `src/raman_bands.py` Untouched)

Stage-1 models use the locked 21 windows defined in `src/raman_bands.py` (`src/analysis/raman_bands.py`), which stays unmodified. In `ml_paper/main.tex` (`Tab. 2`) and `ml_paper/artifacts/build_figures.py` (`GLYCEROL_BAND_META`), unsubtracted windows carry zero retired biochemical class labels (`Lipids`, `Proteins`, `Nucleic acids`); published biochemical assignments apply tentatively only to the six glycerol-silent windows (`1156`, `1301`, `1440`, `1525`, `1657`, and `1744 cm^-1`):

| Feature Identifier | Peak ($\text{cm}^{-1}$) | Window ($\text{cm}^{-1}$) | Matrix / Artifact Status (`Tab. 2`) |
|---|---:|---|---|
| `cytosine_786` | 786 | 773–796 | Glycerol wing / $\mathrm{PO}_4$ |
| `o_p_o_821` | 821 | 812–832 | Glycerol wing / $\mathrm{PO}_4$ |
| `tyrosine_851` | 851 | 836–874 | Glycerol peak |
| `c_o_c_sugar_925` | 925 | 900–938 | Glycerol wing / $\mathrm{PO}_4$ |
| `beta_sheet_980` | 980 | 965–995 | Glycerol wing / $\mathrm{PO}_4$ |
| `c_o_c_n_1060` | 1060 | 1044–1078 | Glycerol peak |
| `lipid_cc_1089` | 1089 | 1082–1098 | Glycerol wing / $\mathrm{PO}_4$ |
| `po2_cn_1112` | 1112 | 1105–1120 | Glycerol wing / $\mathrm{PO}_4$ |
| `carotenoid_1156` | 1156 | 1145–1165 | Glycerol-silent bio |
| `amide_iii_1258` | 1258 | 1240–1280 | Glycerol peak |
| `ch2_twist_1301` | 1301 | 1290–1325 | Glycerol-silent bio |
| `ch2_ch3_scissor_1440` | 1440 | 1430–1445 | Glycerol-silent bio |
| `ch2_ch3_bend_1465` | 1465 | 1450–1475 | Glycerol peak |
| `carotenoid_1525` | 1525 | 1510–1535 | Glycerol-silent bio |
| `tryptophan_1555` | 1555 | 1550–1560 | Ambient $\mathrm{O}_2$ / trough |
| `amide_i_1657` | 1657 | 1640–1675 | Glycerol-silent bio |
| `lipid_carbonyl_1721` | 1721 | 1710–1730 | 1721 batch artifact |
| `lipid_ester_1744` | 1744 | 1735–1755 | Glycerol-silent bio |
| `ch2_sym_stretch_2853` | 2853 | 2845–2860 | Glycerol wing / $\mathrm{PO}_4$ |
| `ch2_asym_stretch_2890` | 2890 | 2870–2910 | Glycerol peak |
| `ch3_asym_stretch_2937` | 2937 | 2925–2945 | Glycerol peak |

