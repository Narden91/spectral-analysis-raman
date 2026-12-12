# Raman spectra and recorded C-reactive protein after ischemic stroke

**12 December 2026 · Exploratory analysis of private data.** Adding mean spectra increased held-out mean squared error by 0.00591 across 92 participants.
Neither spatial feature improved on the model with dispersion. The [spatial pilot](raman_inflammation.md#spatial-pilot-on-12-december-2026) found repeatable structure. It did not improve CRP prediction here.

## What was measured

The archived registry and clinical master agreed numerically for C-reactive protein (CRP), white blood cell count (WBC) and fibrinogen.
All 92 CRP entries were positive. Nine shared the lowest value. The registry showed no explicit inequality symbols.
The assay type, reporting limit and units remain unconfirmed. Numeric agreement cannot rule out upstream substitution.
We used the natural logarithm of recorded CRP for exploration. A common multiplicative unit conversion would shift this target by a constant.
Removing the nine minimum readings changed the population and did not improve the Raman comparison.

The reference used age, sex and admission National Institutes of Health Stroke Scale score.
No verified draw times, treatment sequence, particle concentrations or acquisition sessions were available for the intended comparisons.
We cannot separate effects of treatment, time, particle abundance or shared preparation from spectral variation.
No estimate here measures clinical benefit, direct CRP detection or a stroke-specific inflammatory response.

## Main comparison

The primary analysis included 1,071 maps from 180 eligible samples. Eighty-eight participants contributed pairs and four contributed one sample.
Each sample required two accepted maps per region. We averaged retained pixels within maps, maps within samples and samples within participants.
All errors below use log recorded CRP. Positive gains mean lower mean squared error (MSE) than the stated reference.
MAE denotes mean absolute error.

| Model | MSE | MAE | MSE gain over clinical reference |
|---|---:|---:|---:|
| Clinical ridge | 1.041309 | 0.758151 | — |
| Clinical plus both mean spectra | 1.047218 | 0.744590 | −0.005909 |
| Clinical plus fingerprint alone | 1.070955 | 0.759818 | −0.029646 |
| Clinical plus C–H alone | 1.079604 | 0.777108 | −0.038295 |
| Partial least squares with clinical and spectral inputs | 1.188562 | 0.814650 | −0.147252 |

MAE fell slightly for the combined ridge model. MSE was the chosen criterion.
The median individual squared-error gain was zero. Only 17 of 92 predictions reduced squared error.
Removing one held-out loss at a time without refitting gave gains from −0.015195 to +0.002988.
In 200 participant bootstrap refits, the median gain was −0.032782 and the central 95% spanned −0.295768 to +0.130500.
This descriptive range lacks a coverage check for this study. No verified assay precision supported a minimum worthwhile gain.

## Sensitivity to model inputs and participant selection

Each row compares against a clinical reference fitted on the same people and splits. Additional clinical variables enter both models.

| Change | Participants | MSE gain |
|---|---:|---:|
| Split seeds 101, 202 and 303 | 92 | −0.046557, −0.022044, −0.026343 |
| Add recorded HDL cholesterol, LDL cholesterol and triglycerides | 92 | −0.010160 |
| Add WBC | 92 | −0.005739 |
| First eligible sample in text label order | 92 | 0 |
| Replace spectra with counts of maps, retained pixels and neighboring pairs | 92 | 0 |
| Exclude minimum CRP readings | 83 | −0.024883 |
| Require two samples | 88 | −0.023905 |

## Repeatability and secondary markers

Inner validation selected zero spectral weight in three of five primary folds. Zero differences in these folds say nothing about reproducibility.
For the two remaining folds, the table compares the same fitted spectral term across technical samples.
The last two columns give within-fold partial correlations with that term after linear adjustment for the three clinical variables.
No secondary marker entered training for these scores.

| Outer fold (one-based) | Mean paired difference | Root mean squared difference | Between-person SD of paired means | WBC | Fibrinogen |
|---|---:|---:|---:|---:|---:|
| 2 | 0.01450 | 0.08231 | 0.14495 | −0.1590 | −0.2273 |
| 4 | 0.00670 | 0.49940 | 0.21684 | +0.0751 | +0.2460 |

All 92 had WBC. Four lacked fibrinogen and seven carried low-value unit warnings, leaving 81 for the fibrinogen check.
Restricting existing CRP predictions to those 81 gave a gain of +0.000707.
The marker correlations changed direction across estimable folds. They are descriptive and do not support a coagulation claim.
We performed no formal secondary significance tests.

## Do real coordinates add information?

The spatial subset required two maps with usable neighbors per region per sample.
The stricter subset required two complete maps per region per sample. It did not require all three original maps.
Each column below uses the same people, folds and maps throughout that comparison.

| Model | MSE, 91 participants (1,058 maps) | MSE, 79 participants (817 complete maps) |
|---|---:|---:|
| Clinical | 0.998921 | 1.003616 |
| Clinical plus mean spectra | 1.021517 | 1.004508 |
| Add dispersion D | 1.017941 | 1.016626 |
| Add neighbor difference H to means and D | 1.038295 | 1.040347 |
| Add smoothness S to means and D | 1.083185 | 1.071116 |

D averages channel variances within a map. H averages squared differences across neighboring pixels and channels, divided by two.
S equals 1 − H/D within each map. We computed each feature separately by spectral region before averaging maps and samples.
For each shuffled layout, we moved whole pixel spectra within retained map positions and repeated model selection.
The following counts compare shuffled MSE gains against the real gain over the dispersion model.

| Subset and feature | Real gain | Median shuffled gain | Shuffles at least as favorable |
|---|---:|---:|---:|
| Usable, H | −0.020354 | −0.023662 | 400/999 |
| Usable, S | −0.065244 | −0.028279 | 860/999 |
| Complete, H | −0.023720 | +0.003688 | 937/999 |
| Complete, S | −0.054489 | −0.032603 | 708/999 |

These are diagnostics. Position-dependent collection or drying could violate exchangeability.

In a further sensitivity check after the first run, inner validation could omit the spatial block.
On 91 participants, it retained H in one fold (gain −0.018437) and S in none (gain zero).
On complete maps, it omitted both in every fold. This check used the observed layouts only.

## Reproduction and limits

Run the [analysis script](../scripts/raman_inflammation.py) from the repository root with the private master, archived registry, parsed coordinates and normalized stores present.
The script prints aggregate measures only. The [research note](raman_inflammation.md) records the proposal before clinical modelling.

```powershell
.\.venv\Scripts\python.exe -m scripts.raman_inflammation --verify-only
.\.venv\Scripts\python.exe -u -m scripts.raman_inflammation
```

The run used Python 3.12.12, NumPy 2.4.2, SciPy 1.17.1, scikit-learn 1.8.0, pandas 3.0.1, PyArrow 24.0.0 and openpyxl 3.1.5.
Five outer folds assessed prediction. Four inner folds selected penalties by total squared error.
The main split and coordinate permutations used seed 20261212 with separate generators.
Inner seeds added the one-based outer fold number. The participant bootstrap used 20261214 and kept duplicate participants together throughout.
Each fit centered inputs and outcomes using its training rows. Clinical and low-dimensional feature blocks used column standardization.
Each spectral region used a common scale giving unit mean squared vector length after centering.
The ridge model used a unit penalty and multiplied each block by the square root of its weight.
Clinical weights were 0.1, 1 or 10. Spectral weights were 0, 0.1, 1 or 10, divided equally among regions and dispersion when included.
Adding dispersion therefore also changed relative weights. H or S entered as a separate standardized block with unit weight.
Partial least squares used one, two, three or five components selected inside the same inner folds.

A separate scikit-learn Ridge fit on explicit features reproduced the primary pair of MSEs and all ten spatial MSEs to six decimals.
This check shared feature extraction and participant selection. It did not independently verify the raw measurements.
No external replication, formal power analysis or simulation-based interval calibration was performed.
The study cannot establish equivalence or exclude smaller effects. Split sensitivity checks reuse participants.
The evidence supports reporting the distinction between spatial repeatability and predictive value. It does not support a clinical inflammation classifier.
