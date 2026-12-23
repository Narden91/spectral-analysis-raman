# Call preparation: preprocessing order, glycerol subtraction, and R1 framing

Quick reference for the co-author call on Round R1 (`SAA-D-26-06582`). Every step, parameter, and number below comes directly from `src/preprocessing/pipeline.py`, `config/settings.yaml`, `data/preprocessed/`, `buffer 10s.txt`, and `glycerine 10s_10_quarts.txt`.

![Preprocessing and glycerol subtraction diagram](preprocessing_glycerol_steps.png)

---

## 1. Direct answer to the normalization question

**We did not normalize the spectra before subtracting glycerol.**

Normalizing a whole spectrum by SNV or area *before* removing a large background rescales the glycerol peaks differently in every participant whenever biological scattering changes. That rescaling distorts residual band shapes and caused the canonical SNV sign flips across `821–1112 cm⁻¹`.

In our glycerol analysis, subtraction ran strictly on **`pre_normalization` un-normalized detector counts** (`pre_normalization_1300.npy` and `pre_normalization_2850.npy`), saved right before any normalization step in `src/preprocessing/pipeline.py` (`L1510–1511`). SNV was applied only *after* glycerol subtraction, and only inside the glycerol-free biological and carotenoid windows for PLS-DA.

---

## 2. Exact processing steps, parameters, and reasons

| Step | Exact operation & parameters (verified in code/config) | Why this step is done here | Verified output / count |
| :--- | :--- | :--- | :--- |
| **1. Dead-pixel & saturation screen** | Drop pixels with `std < 1.0` counts or values `≥ 65,000` (`config/settings.yaml:L52–54`). | Removes dead detector reads and saturated pixels before neighbor comparisons. | Starts from `18,150` pixels/block (`242` samples, `726` `5×5` areas). |
| **2. Spatial cosmic-ray removal** | `8` spatial neighbors, `z = 8.0`, max spike width `3` channels, `21`-channel local median; reject spectrum if `> 2%` channels flagged (`L59–66`). | Removes narrow cosmic spikes without clipping real Raman peaks. | Preserves true peak heights across the map. |
| **3. Edge trim & linear grid** | Trim `15 cm⁻¹` at both ends; linear interpolation onto fixed `1.0 cm⁻¹` grids (`734–1788` and `2451–3197 cm⁻¹`, `L83–93`). | Puts every scan on one common wavenumber axis; linear interpolation avoids cubic overshoot near sharp bands. | `1,055` fingerprint channels; `747` C–H channels. |
| **4. Baseline subtraction (`arPLS`)** | Asymmetric reweighted penalized least squares: `λ = 10⁶`, `ratio = 10⁻³`, `max_iter = 100` (`L112–135`). | Removes smooth fluorescence while staying below positive Raman peaks. | Zero-baseline counts; can dip slightly negative (`−4` to `0` counts) between tall bands. |
| **5. Unsmoothed SNR filter** | `SNR ≥ 5.0` (anchor peak search in `995–1015`, `1435–1470`, `1630–1680 cm⁻¹` for FP; `2840–2975 cm⁻¹` for C–H) over `20` trailing noise channels (`L99–107`). | Runs *before* smoothing so noise is not artificially suppressed. | Retains `17,725` FP (`97.7%`, `721` areas) and `17,201` C–H (`94.8%`, `717` areas). |
| **6. Smoothing & outlier flags** | Savitzky–Golay order `2` (`7`-pt FP; `9`-pt C–H, `L120–139`); `IQR 3×` outlier flag (`L57`). | Reduces high-frequency CCD noise without broadening biological bands. | Trailing noise SD drops to `1.78` counts (`1765–1788 cm⁻¹`). |
| **7. `pre_normalization` snapshot** | Saved right before normalization (`src/preprocessing/pipeline.py:L1510–1511`). | Keeps intensities in physical baseline-corrected CCD counts. | Exact input used for all glycerol subtraction tests. |
| **8. Two-stage participant median** | Median across retained pixels per `5×5` area (`≤ 25` pixels), then median across areas per participant (`147` participants: `97` stroke, `50` controls). | Prevents paired stroke replicates (`192` samples) or coffee-ring hot spots from dominating participant estimates. | One un-normalized median spectrum `S_i(ν̃)` per participant. |
| **9. Linear glycerol subtraction** | `R_i(ν̃) = S_i(ν̃) − α_i G(ν̃)`, fitting one scalar `α_i` per participant by linear least squares on four pure-glycerol bands (`812–870`, `905–938`, `1042–1075`, `1104–1122 cm⁻¹`). | Uses only low-wavenumber glycerol anchors so biological peaks above `1200 cm⁻¹` are never absorbed into `α_i`. | Empirical `G` accounts for `90.0%` FP area (`R² = 94.9%`, cos `0.980`); `84.0%` C–H area (cos `0.988`). |
| **10. Post-subtraction SNV (windows only)** | Apply SNV *after* subtraction, restricted to glycerol-free biological (`1288–1446`, `1625–1765`) + carotenoid (`1144–1168`, `1508–1540 cm⁻¹`) windows. | Removes residual total intensity differences inside clean biological bands without glycerol closure. | Two-component PLS-DA (`10×5` CV): `AUC = 0.651` all, `0.739` Hi-Bio (`0.758` + C–H). |

---

## 3. Pure laboratory glycerol vs. empirical floor `G` (for band assignment)

On the call, explain why both templates play different jobs:

* **What the laboratory reference glycerol proves (`glycerine 10s_10_quarts.txt`):** Taken on a 785 nm WITec spectrometer (`10 × 10 s`, quartz, `1,999` valid rows after skipping corrupted line `137` at `271.0 cm⁻¹`). After wavenumber offsets (`+4.2 cm⁻¹` fingerprint, `+8.5 cm⁻¹` C–H; Rayleigh line sits at `−3.4 cm⁻¹`) and a single linear CCD quantum-efficiency (QE) slope (`0.887` to `1.292`, ratio `1.46×` across `820–1466 cm⁻¹`), it matches our empirical floor `G` at **`r = 0.978` (cosine `0.980`)** and explains **`R² = 91.0%`** across all `147` participants (`92.8%` stroke, `81.8%` controls). That confirms chemically that `G` is glycerol.
* **Why `G` is cleaner for assigning surviving EV bands:** The WITec glycerol file is raw uncorrected CCD counts on quartz (`483.7 cm⁻¹` overlaps fused quartz; uncorrected 785 nm silicon CCD QE falls toward higher wavenumbers). Subtracting raw WITec glycerol leaves negative dips at `820 cm⁻¹` (`−51` counts) and positive instrument-slope residuals at `1060 cm⁻¹` (`+45`) and `1466 cm⁻¹` (`+97`). Even after the 1-slope QE factor, small curvature stays at `1466` (`+81.9` controls, `+48.8` stroke), `1060` (`+25.3`, `+22.6`), and `989 cm⁻¹` (`+21.0`, `+36.8`).
* **Practical recommendation for band assignment:** Assign surviving biological peaks on the **empirical-floor residual `R_i`** (recorded on the same spectrometer and CaF₂ substrate; flat `800–1120 cm⁻¹` baseline), and cross-check against `R_qe` so instrument slope at `1060` or `1466 cm⁻¹` is never misassigned as an EV peak.

### Surviving biological peaks after glycerol subtraction (`R_i`)

| Wavenumber (`cm⁻¹`) | Tentative biochemical group | Control median (SNR) | Stroke median (SNR) | Prevalence (`SNR > 5`) |
| :--- | :--- | :--- | :--- | :--- |
| **1156** | Carotenoid `C–C` | `23.9` cts (local) | `7.2` cts (local) | Ratio `0.301` (`p = 2.6×10⁻⁴`) |
| **1266** | `=CH` / Amide III | `80.8` cts (`28.6`) | `20.6` cts (`11.8`) | Clean residual peak |
| **1299 / 1301** | Lipid `CH₂` twist | `78.0` cts (`36.7`) | `20.7` cts (`13.8`) | `94.0%` ctrl / `75.3%` stroke |
| **1438 / 1440** | Lipid `CH₂/CH₃` scissor | `129.2` cts (`56.3`) | `50.7` cts (`26.3`) | `88.0%` ctrl / `78.4%` stroke |
| **1525 / 1527** | Carotenoid `C=C` | `15.5` cts (`8.2`) | `3.8` cts (`2.8`) | `56.0%` ctrl / `34.0%` stroke |
| **1657 / 1658** | Lipid `C=C` / Amide I | `88.3` cts (`34.0`) | `38.9` cts (`16.7`) | `94.0%` ctrl / `86.6%` stroke |
| **1742 / 1744** | Lipid ester `C=O` | `11.1` cts (`5.8`) | `5.3` cts (`2.5`) | Local ratio `0.462` (`p = 1.0×10⁻³`) |
| **2851 / 2853** | Lipid `CH₂` sym. stretch | `86.4` cts | `35.1` cts | Distinct left shoulder on `2890` |
| **3006** | Unsaturated `=C–H` stretch | `6.9` cts | `3.8` cts | Glycerol-free high-C–H band |

*Spatial proof (`718` mapped `5×5` areas):* glycerol `851` vs. `1060 cm⁻¹` vary tightly together (`ρ = 0.951`, within-area CV `0.14–0.16`), whereas `851` decouples from biological `1657 cm⁻¹` (`ρ = 0.238`; biological `1440` vs. `1657` gives `ρ = 0.496`, CV `0.25–0.37`).

---

## 4. Key numbers & guardrails for the call

### A. PBS reference scan (`buffer 10s.txt`): one question to ask
* Ten sharp peaks (`412.0, 635.9, 686.5, 844.6, 866.8, 985.3, 1342.5, 1538.1, 1775.6, 2877.2 cm⁻¹`; FWHM `3.9–7.9 cm⁻¹`) are ambient fluorescent-lamp **Ar I, Kr I, and Hg I** lines at `785.103 nm` (topped by Hg I `1013.976 nm` at `2877.2 cm⁻¹`, `611.7` net counts).
* After despiking (`15`-pt median), the PBS continuum stays within **`+6.3` counts** of dark (`493.4 ± 0.8`), with `+2.7` at `975–1000` and `+1.8` at `1070–1085 cm⁻¹`.
* **Question to ask on the call:** *Was `buffer 10s.txt` liquid PBS or a dried PBS droplet on a salt ring?* Because 785 nm silicon CCD QE rolls off near `1100 nm` (`3150–3550 cm⁻¹` drops to `−0.2` net counts in buffer and `+2.4` in glycerol), the file alone does not show water O–H. Also keep one line noting the localized higher-in-stroke shoulder at `982–994 cm⁻¹` (`+36.8` stroke vs. `+21.0` controls), so we stay safe if Reviewer 1 asks about dried DPBS phosphate.

### B. Turning "only 10% EV signal" into a safe selling point
* **What IS safe and compelling:**
  1. Honest diagnosis of a real pre-analytical pitfall in ultrafiltration EV Raman (*Bonnier et al., 2014*: Amicon `UFC8010` glycerol humectant, b.p. `290 °C`, spans `240/242` samples at `851 ≥ 50` counts; `236/242` have `851 > 1657`).
  2. Glycerol level `α` is group-invariant (`ratio = 1.076`, `p = 0.60`, `AUC = 0.473`; age/sex-adjusted `r = −0.084`, `p = 0.31`), so it acts as an unintended internal reference that brings out the **~2× lower biological EV/lipoprotein scattering in stroke** (`ratios 0.301–0.462`, `p ≤ 0.001`; EV/glycerol `AUC = 0.719` vs. whole-spectrum PLS-DA `0.711`).
  3. Un-normalized subtraction recovers clean EV/lipoprotein peaks (`1156–1744`, `2851`, `3006 cm⁻¹`), and glycerol-free biological + carotenoid windows reach `AUC = 0.651` (`n = 147`) and `0.739–0.758` (`Hi-Bio`, `n = 90`), holding after age and sex adjustment (`p = 9.8×10⁻⁴` all, `3.7×10⁻⁴` Hi-Bio).
* **Line not to cross (keeps us safe against Reviewer 1):**
  * Never claim load-independent EV biochemical remodeling. Once `log(1 + p1657)` and `α` are added alongside age and sex, the window PLS-DA partial Spearman association drops to **`r = +0.075` (`p = 0.37`, `n = 144`)** and **`r = +0.177` (`p = 0.10`, `n = 87` Hi-Bio)**; `40` pairs matched on equal `1657` height and `α` show no ratio differences (`paired Wilcoxon p = 0.051–0.93`); and `45.4%` of stroke cases (`44/97`) vs. `26.0%` of controls (`13/50`) fall below the Hi-Bio cut-off (`1657 ≥ 30`, `1440 ≥ 40` counts).

---

## 5. Short checklist of decisions to close on the call

1. Confirm whether `buffer 10s.txt` was liquid PBS or dried PBS, and whether we can run one quick unrinsed vs. water-rinsed `UFC8010` DPBS blank on CaF₂ before resubmitting.
2. Confirm whether NanoSight NS300 NTA particle-concentration records are available to check the ~2× stroke EV-yield difference.
3. Confirm whether we can record a quick CaF₂ 785 nm glycerol + NIST SRM 2241 intensity standard on the cohort spectrometer (zero plasma needed) or proceed straight with empirical `G` + QE-transferred laboratory glycerol.
4. Agree on the final residual curve (`R_i` from `G`, cross-checked with `R_qe`) for the surviving-band assignment table and update the impacted R1 manuscript/SI/reply passages under Option 1 + bounded Option 2.
