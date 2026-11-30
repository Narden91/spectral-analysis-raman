"""Render manuscript figures from saved aggregate summaries without fitting models.

Each plot is written as its own landscape vector PDF without panel letters; the manuscript
groups related plots with LaTeX ``subfigure`` environments. Spectral figures read the
aggregate CSVs written by ``export_spectral_summaries.py``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = Path(__file__).resolve().parents[1] / "figures"
RESULTS = ROOT / "Results_manuscript_ml"
BLUE, RED, GRAY, TEAL, GOLD, PURPLE = "#0F4D92", "#B64342", "#767676", "#42949E", "#C9922E", "#7A4E9A"
LIGHT = "#D9D9D9"
FOLD_COLORS = [BLUE, TEAL, RED, PURPLE, GOLD]
SCENARIOS = {
    "linear_biological_signal": "Linear spectral signal",
    "no_association_reference": "No-association reference",
    "nonlinear_proxy_linear_covariates": "Nonlinear proxy, linear adj.",
    "nonlinear_proxy_quadratic_covariates": "Nonlinear proxy, quadratic adj.",
    "systematic_ab_shift_and_label_drift": "A/B shift and label drift",
    "formula_linked_friedewald_ldl": "Formula-linked LDL-C",
    "anchor_correlation_none": "Low LDL-C/TG correlation",
    "anchor_correlation_high": "High LDL-C/TG correlation",
    "qc_map_dropout": "Map rejection",
    "ablation_no_technical_covariates": "Technical covariates omitted",
    "high_dim_technical_nuisance": "High-dim. technical variation",
    "strong_shared_preparation": "Shared preparation",
    "correlated_ab_sample_errors": "Correlated A/B errors",
    "unequal_ab_sample_errors": "Unequal A/B errors",
    "nonlinear_spectral_signal": "Nonlinear spectral signal",
    "correlated_within_sample_maps": "Correlated maps",
    "covariate_missingness": "Missing covariates",
}
MODELS = {
    "covariate_ridge": "Covariates",
    "fixed_band_ridge": "Fixed bands",
    "pca_ridge": "PCA",
    "pls_regression": "PLS",
    "strongest_comparator": "Selected\ncomparator",
    "paired_linear_ridge": "Paired",
    "band_paired_ridge": "Band-paired\nablation",
}
# Repeatability-report column prefixes for the four spectral procedures compared fold by fold.
SPECTRAL = {
    "paired": ("Paired", RED, "D"),
    "pca": ("PCA", BLUE, "o"),
    "pls": ("PLS", TEAL, "s"),
    "fixed_band": ("Fixed bands", GOLD, "^"),
}
DISCRIM = {"paired": SPECTRAL["paired"], "pca": SPECTRAL["pca"], "pls": SPECTRAL["pls"], "band": SPECTRAL["fixed_band"]}
BAND_COLORS = {
    "lipids": "#F2C14E",
    "proteins": "#7FB3D5",
    "nucleic_acids": "#A9D18E",
    "carotenoids": "#F4A582",
    "mixed": "#CFCFCF",
}
SENS_LABELS = {
    "primary": "Primary covariates",
    "no_label_trend": "No label trend",
    "quadratic_label_trend": "Quadratic label trend",
    "quadratic_age_and_label": "Quadratic age and label",
    "pre_event_risk_factors": "Pre-event risk factors",
    "all_eligible": "All eligible samples",
    "paired_only": "Paired only",
    "single_sample": "One sample each",
    "three_map_complete": "Three-map complete",
}
WIDE = (7.2, 2.7)  # scenario and setting plots
FOLD = (4.2, 2.6)  # fold-wise comparison plots


def read_csv(relative: str, inputs: dict[str, str]) -> pd.DataFrame:
    path = RESULTS / relative
    inputs[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path)


def finite(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    values = frame[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite figure values in {columns}")
    return values


def save(fig: plt.Figure, name: str, outputs: dict[str, str]) -> None:
    path = OUT / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight", facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    outputs[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    plt.close(fig)


def legend_above(ax: plt.Axes, ncol: int, **kw) -> None:
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, fontsize=8, handletextpad=0.3,
              columnspacing=1.0, **kw)


def category_axis(ax: plt.Axes, labels: list[str], *, rotate: bool = True) -> None:
    ax.set_xticks(range(len(labels)))
    if rotate:
        ax.set_xticklabels(labels, rotation=40, ha="right", rotation_mode="anchor", fontsize=8)
    else:
        ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    for j in range(1, len(labels)):
        ax.axvline(j - 0.5, color=LIGHT, lw=0.5, zorder=0)


def shade_bands(ax: plt.Axes, x: np.ndarray, *, legend: bool) -> None:
    from src.analysis.raman_bands import RAMAN_BANDS

    used: set[str] = set()
    for band in RAMAN_BANDS.values():
        lo, hi = band.bounds
        if x.min() <= lo and hi <= x.max():
            label = band.category.replace("_", " ").capitalize() if legend and band.category not in used else None
            ax.axvspan(lo, hi, color=BAND_COLORS[band.category], alpha=0.4, lw=0, label=label, zorder=0)
            used.add(band.category)


def fold_labels(rep: pd.DataFrame) -> list[str]:
    return [f"Fold {int(r.outer_fold)}\n(n={int(r.n_paired_test)})" for r in rep.itertuples()]


# --------------------------------------------------------------------------- workflow


def workflow(outputs: dict[str, str]) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.set(xlim=(0, 100), ylim=(0, 45))
    ax.axis("off")

    def box(x, y, w, h, title, body, color):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=color + "1F", ec=color, lw=1.4)
        )
        ax.text(x + w / 2, y + h - 1.7, title, ha="center", va="top", fontsize=10.5, weight="bold", color=color)
        ax.text(x + w / 2, y + h - 5.2, body, ha="center", va="top", fontsize=8.6, color="#222222", linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, lw=1.3, color="#444444"))

    # Upper row: measurement hierarchy and spectral processing.
    w1, h1, y1 = 21.5, 14, 30
    xs1 = [1, 26, 51, 76.5]
    box(xs1[0], y1, w1, h1, "Participants",
        "92 stroke participants\n88 with samples A and B\n4 with one sample\n180 technical samples", BLUE)
    box(xs1[1], y1, w1, h1, "Raman acquisition",
        "SEC EV-enriched fraction\n3 maps per sample, 5×5 pixels\nfingerprint 734–1788 cm$^{-1}$\nC–H 2451–3197 cm$^{-1}$", BLUE)
    box(xs1[2], y1, w1, h1, "Pixel preprocessing",
        "QC and cosmic-ray screen\narPLS baseline, SNR ≥ 5\nSavitzky–Golay smoothing\nSNV (fingerprint), area (C–H)", BLUE)
    box(xs1[3], y1, w1, h1, "Sample spectra",
        "median over pixels per map\nmedian over maps per sample\n≥ 2 retained maps per block\n1,802 spectral channels", BLUE)
    for a, b in zip(xs1[:-1], xs1[1:]):
        arrow(a + w1 + 0.6, y1 + h1 / 2, b - 0.6, y1 + h1 / 2)

    # Lower row: model fitted inside each outer training division, read right to left.
    w2, h2, y2 = 21.5, 15, 5.5
    xs2 = [76.5, 51, 26, 1]
    box(xs2[0], y2, w2, h2, "Weighted MFA-PCA",
        "participant-weighted centering\nblock scaling by $1/\\sqrt{\\lambda_1^{(b)}}$\n$k \\in \\{5, 10, 15\\}$ components", RED)
    box(xs2[1], y2, w2, h2, "Paired eigenproblem",
        "between-participant $T$\nA/B disagreement $W$\n$T v = \\rho\\,(W + \\lambda\\tau I)\\,v$\nretain $r \\in \\{1, 2, 3\\}$ directions", RED)
    box(xs2[2], y2, w2, h2, "Ridge prediction",
        "participant-average scores $\\tilde z_i$\n+ age, sex, statin use,\nsample-label trend\nheld-out LDL-C $\\hat y_i$", RED)
    box(xs2[3], y2, w2, h2, "Evaluation",
        "outer test fold, held-out MSE\nvs covariates and comparators\nICC(A,1) of spectral contribution\ndiscriminability, A↔B retrieval", RED)
    arrow(xs1[3] + w1 / 2, y1 - 0.6, xs2[0] + w2 / 2, y2 + h2 + 0.6)
    for a, b in zip(xs2[:-1], xs2[1:]):
        arrow(a - 0.6, y2 + h2 / 2, b + w2 + 0.6, y2 + h2 / 2)

    # Dashed frame marks the steps refitted within every training division.
    ax.add_patch(FancyBboxPatch((24.6, 3.0), 74.4, 19.8, boxstyle="round,pad=0.3,rounding_size=1.5",
                                fc="none", ec=GRAY, lw=1.0, ls="--"))
    ax.text(61.8, 0.6, "Refitted in each training set: 5 outer × 3 inner participant-level folds; "
            "all samples of one participant stay together", ha="center", va="center", fontsize=8.6, color=GRAY,
            style="italic")
    save(fig, "workflow", outputs)


# --------------------------------------------------------------------------- cohort spectra


def spectral_figures(summary: pd.DataFrame, loadings: pd.DataFrame, outputs: dict[str, str]) -> None:
    blocks = [("1300", "fp", (5.4, 2.3)), ("2850", "ch", (2.75, 2.3))]
    for block, tag, size in blocks:
        s = summary[summary.block.astype(str).eq(block)].sort_values("wavenumber_cm1")
        x = s.wavenumber_cm1.to_numpy(dtype=float)
        is_fp = block == "1300"
        ylabel_int = "SNV intensity" if is_fp else "Area-normalized intensity (×10$^{-3}$)"
        scale = 1.0 if is_fp else 1e3

        # Mean participant spectrum with interquartile band.
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        shade_bands(ax, x, legend=is_fp)
        ax.fill_between(x, scale * s.q25, scale * s.q75, color=BLUE, alpha=0.25, lw=0, label="Interquartile range")
        ax.plot(x, scale * s["mean"], color=BLUE, lw=1.0, label="Mean (92 participants)")
        ax.set(xlabel="Raman shift (cm$^{-1}$)", ylabel=ylabel_int, xlim=(x.min(), x.max()))
        if is_fp:
            legend_above(ax, 4)
        save(fig, f"spectra_mean_{tag}", outputs)

        # Between-participant SD against single-sample disagreement, with their ratio.
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        ax.plot(x, scale * s.between_participant_sd, color=BLUE, lw=1.0, label="Between-participant SD")
        ax.plot(x, scale * s.within_participant_sd, color=RED, lw=1.0, label="A/B disagreement SD")
        ax.set(xlabel="Raman shift (cm$^{-1}$)", ylabel="SD" + ("" if is_fp else " (×10$^{-3}$)"),
               xlim=(x.min(), x.max()), ylim=(0, None))
        ax2 = ax.twinx()
        ax2.plot(x, s.sd_ratio, color=GRAY, lw=0.8, ls="--", label="Ratio (right axis)")
        ax2.set_ylabel("SD ratio", color=GRAY)
        ax2.tick_params(axis="y", colors=GRAY)
        ax2.spines["right"].set_visible(True)
        ax2.set_ylim(0, None)
        if is_fp:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8)
        save(fig, f"spectra_sd_{tag}", outputs)

        # High-minus-low LDL-C tertile difference.
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        shade_bands(ax, x, legend=False)
        ax.axhline(0, color=GRAY, lw=0.6)
        ax.plot(x, scale * s.tertile_3_minus_1, color=PURPLE, lw=1.0)
        ax.set(xlabel="Raman shift (cm$^{-1}$)", xlim=(x.min(), x.max()),
               ylabel="Difference" + ("" if is_fp else " (×10$^{-3}$)"))
        save(fig, f"spectra_tertile_{tag}", outputs)

        # First paired direction in each fold.
        lo = loadings[loadings.block.astype(str).eq(block)].sort_values("wavenumber_cm1")
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        shade_bands(ax, x, legend=False)
        ax.axhline(0, color=GRAY, lw=0.6)
        for f, color in enumerate(FOLD_COLORS):
            v = finite(lo, [f"fold_{f}"]).ravel()
            # Block-wise max-abs scaling: blocks carry different metric scales, shapes are compared.
            ax.plot(lo.wavenumber_cm1, v / np.max(np.abs(v)), color=color, lw=0.9, label=f"Fold {f}")
        ax.set(xlabel="Raman shift (cm$^{-1}$)", ylabel="Relative loading", xlim=(x.min(), x.max()), ylim=(-1.05, 1.05))
        if is_fp:
            legend_above(ax, 5)
        save(fig, f"loadings_{tag}", outputs)


# --------------------------------------------------------------------------- cohort prediction


def primary_mse(comp: pd.DataFrame, outputs: dict[str, str]) -> None:
    rows = comp[comp.baseline_model.eq("covariate_ridge")].set_index("model").loc[list(MODELS)]
    mse = finite(rows, ["mse_model"]).ravel()
    fig, ax = plt.subplots(figsize=(4.6, 2.7), layout="constrained")
    x = np.arange(len(rows))
    colors = [RED if m == "paired_linear_ridge" else (GRAY if m == "covariate_ridge" else BLUE) for m in rows.index]
    ax.vlines(x, 0.90, mse, color=LIGHT, lw=2)
    ax.scatter(x, mse, c=colors, s=36, zorder=3)
    for j, value in enumerate(mse):
        ax.annotate(f"{value:.3f}", (j, value), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7.5)
    ax.axhline(mse[0], color=GRAY, ls=":", lw=1)
    ax.set(ylabel="Held-out MSE", ylim=(0.90, 1.10))
    category_axis(ax, list(MODELS.values()), rotate=False)
    ax.tick_params(axis="x", labelsize=7.5)
    save(fig, "primary_mse", outputs)


def primary_contrasts(boot: dict, outputs: dict[str, str]) -> None:
    contrasts = [
        ("delta_mse", "Covariates\nminus paired"),
        ("vs_comparator", "Selected comparator\nminus paired"),
        ("strongest_vs_covariate", "Covariates minus\nselected comparator"),
    ]
    fig, ax = plt.subplots(figsize=(4.6, 2.7), layout="constrained")
    for j, (key, _) in enumerate(contrasts):
        low, high = boot["ci_95_" + key]
        plow, phigh = boot["ci_95_percentile_" + key]
        ax.plot([j - 0.1] * 2, [low, high], color=BLUE, lw=2.2, label="Centered studentized" if j == 0 else None)
        ax.plot([j + 0.1] * 2, [plow, phigh], color=GRAY, lw=1.5, ls="--", label="Percentile" if j == 0 else None)
        ax.scatter(j, boot["point_estimate_" + key], color=RED, s=34, zorder=3, label="Estimate" if j == 0 else None)
    ax.axhline(0, color=GRAY, lw=1, ls=":")
    ax.set(ylabel="Difference in held-out MSE")
    category_axis(ax, [c[1] for c in contrasts], rotate=False)
    legend_above(ax, 3)
    save(fig, "primary_contrasts", outputs)


def secondary(sec: pd.DataFrame, comp: pd.DataFrame, outputs: dict[str, str]) -> None:
    """Relative MSE reduction versus covariates for each spectral procedure and endpoint."""
    keys = ("covariate_ridge", "fixed_band_ridge", "pca_ridge", "pls_regression", "paired_linear_ridge")
    ldl = comp[comp.baseline_model.eq("covariate_ridge")].set_index("model")
    rows = [("LDL-C", {m: float(ldl.loc[m, "mse_model"]) for m in keys})]
    names = {"hdl_mmol_l": "HDL-C", "triglycerides_mmol_l": "Triglycerides", "plt_10e9_l": "Platelets"}
    for r in sec.itertuples():
        rows.append((names[r.endpoint], {
            "covariate_ridge": r.mse_covariate, "fixed_band_ridge": r.mse_fixed_band, "pca_ridge": r.mse_pca,
            "pls_regression": r.mse_pls, "paired_linear_ridge": r.mse_paired,
        }))
    procs = [("paired_linear_ridge", *SPECTRAL["paired"]), ("pca_ridge", *SPECTRAL["pca"]),
             ("pls_regression", *SPECTRAL["pls"]), ("fixed_band_ridge", *SPECTRAL["fixed_band"])]
    width = 0.18
    fig, ax = plt.subplots(figsize=(5.6, 2.6), layout="constrained")
    for (key, label, color, _), dx in zip(procs, np.linspace(-1.5 * width, 1.5 * width, len(procs))):
        vals = np.array([100 * (1 - mse[key] / mse["covariate_ridge"]) for _, mse in rows])
        if not np.isfinite(vals).all():
            raise ValueError("Nonfinite secondary endpoint values")
        ax.bar(np.arange(len(rows)) + dx, vals, width=width, color=color, label=label, zorder=3)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set(ylabel="MSE reduction vs\ncovariates (%)")
    category_axis(ax, [r[0] for r in rows], rotate=False)
    legend_above(ax, 4)
    save(fig, "secondary_endpoints", outputs)


# --------------------------------------------------------------------------- repeatability


def repeat_full_vs_spectral(rep: pd.DataFrame, outputs: dict[str, str]) -> None:
    full, spectral = finite(rep, ["paired_full_icc_estimate", "paired_spectral_icc_estimate"]).T
    x = np.arange(len(rep))
    fig, ax = plt.subplots(figsize=FOLD, layout="constrained")
    ax.vlines(x, spectral, full, color=LIGHT, lw=2)
    ax.scatter(x, full, color=BLUE, s=32, label="Full prediction", zorder=3)
    ax.scatter(x, spectral, color=RED, s=32, marker="D", label="Spectral contribution", zorder=3)
    ax.set(ylim=(0.4, 1.02), ylabel="ICC(A,1)")
    category_axis(ax, fold_labels(rep), rotate=False)
    legend_above(ax, 2)
    save(fig, "repeat_full_vs_spectral", outputs)


def by_method(rep: pd.DataFrame, methods: dict, column: str, ylabel: str, name: str, outputs: dict[str, str],
              *, log: bool = False, chance: str | None = None) -> None:
    x = np.arange(len(rep))
    fig, ax = plt.subplots(figsize=FOLD, layout="constrained")
    for (prefix, (label, color, marker)), dx in zip(methods.items(), np.linspace(-0.27, 0.27, len(methods))):
        ax.scatter(x + dx, finite(rep, [column.format(prefix)]).ravel(), color=color, marker=marker, s=28,
                   label=label, zorder=3)
    if chance is not None:
        for j, c in enumerate(finite(rep, [chance]).ravel()):
            ax.plot([j - 0.42, j + 0.42], [c, c], color=GRAY, lw=1.2, ls=":", label="Chance" if j == 0 else None)
    if log:
        ax.set_yscale("log")
    ax.set(ylabel=ylabel)
    category_axis(ax, fold_labels(rep), rotate=False)
    legend_above(ax, 5 if chance else 4)
    save(fig, name, outputs)


def repeatability(rep: pd.DataFrame, outputs: dict[str, str]) -> None:
    rep = rep.sort_values("outer_fold")
    repeat_full_vs_spectral(rep, outputs)
    by_method(rep, SPECTRAL, "{}_spectral_icc_estimate", "Spectral ICC(A,1)", "repeat_spectral_icc_methods", outputs)
    by_method(rep, SPECTRAL, "{}_sd_spectral_contrib", "Spectral SD\n(log scale)", "repeat_spectral_sd_methods",
              outputs, log=True)
    by_method(rep, DISCRIM, "{}_discriminability_score", "Discriminability", "discriminability_methods", outputs)
    by_method(rep, DISCRIM, "{}_discriminability_retrieval_top1", "Top-1 A↔B retrieval",
              "retrieval_global_methods", outputs, chance="paired_discriminability_retrieval_chance")


# --------------------------------------------------------------------------- simulation


def coverage(cal: pd.DataFrame, outputs: dict[str, str]) -> None:
    x = np.arange(len(cal))
    fig, ax = plt.subplots(figsize=WIDE, layout="constrained")
    for suffix, label, color, marker, dx in [("", "Covariates minus paired", BLUE, "o", -0.15),
                                             ("_vs_comparator", "Selected comparator minus paired", RED, "s", 0.15)]:
        lo, hi, point = finite(cal, ["wilson_95_lower" + suffix, "wilson_95_upper" + suffix,
                                     "unconditional_coverage" + suffix]).T
        met = cal["passes_provisional_gate" + suffix].to_numpy(dtype=bool)
        ax.vlines(x + dx, lo, hi, color=color, lw=1.3)
        ax.scatter(x[met] + dx, point[met], color=color, marker=marker, s=22, zorder=3, label=label)
        ax.scatter(x[~met] + dx, point[~met], facecolor="white", edgecolor=color, marker=marker, s=22, zorder=3,
                   lw=1.2)
    ax.axhline(0.95, color=GRAY, lw=1, ls=":", label="Nominal 0.950")
    ax.axhline(0.925, color=GRAY, lw=1, ls="--", label="Criterion 0.925")
    ax.set(ylabel="Coverage", ylim=(0.90, 1.005))
    category_axis(ax, [SCENARIOS[s] for s in cal.scenario])
    legend_above(ax, 4)
    save(fig, "coverage", outputs)


def simulation(cal: pd.DataFrame, scen: pd.DataFrame, outputs: dict[str, str]) -> None:
    rows = scen[scen.n_participants.eq(92)].set_index("scenario").loc[cal.scenario]
    if len(rows) != 17 or rows.index.duplicated().any():
        raise ValueError("Expected one N=92 performance summary per scenario")
    icc, recovery = finite(rows, ["mean_spectral_icc_a1", "mean_recovery_r2_ldl_factor"]).T
    point, se = finite(cal, ["target_delta_vs_comparator", "target_total_se_vs_comparator"]).T
    x = np.arange(len(rows))
    labels = [SCENARIOS[s] for s in rows.index]

    fig, ax = plt.subplots(figsize=WIDE, layout="constrained")
    ax.vlines(x, np.minimum(icc, recovery), np.maximum(icc, recovery), color=LIGHT, lw=2)
    ax.scatter(x, icc, color=BLUE, marker="o", s=24, label="Spectral ICC(A,1)", zorder=3)
    ax.scatter(x, recovery, color=TEAL, marker="D", s=24, label="Known-factor recovery $R^2$", zorder=3)
    ax.set(ylim=(-0.03, 1.03), ylabel="Mean over repetitions")
    category_axis(ax, labels)
    legend_above(ax, 2)
    save(fig, "simulation_agreement", outputs)

    fig, ax = plt.subplots(figsize=WIDE, layout="constrained")
    ax.errorbar(x, point, yerr=1.96 * se, fmt="o", color=BLUE, ms=4, capsize=2, lw=1)
    ax.axhline(0, color=GRAY, lw=1, ls=":")
    ax.set(ylabel="Target MSE difference")
    category_axis(ax, labels)
    save(fig, "simulation_targets", outputs)


def detection(mde: pd.DataFrame, outputs: dict[str, str]) -> None:
    mde = mde.sort_values("signal_strength")
    x, p, low, high, c = finite(mde, ["signal_strength", "detection_rate_delta_mse", "detection_wilson_95_lower",
                                      "detection_wilson_95_upper", "detection_rate_vs_comparator"]).T
    fig, ax = plt.subplots(figsize=(4.4, 2.6), layout="constrained")
    ax.axhline(0.05, color=GRAY, lw=0.8, ls=":")
    ax.errorbar(x, p, yerr=[np.maximum(0, p - low), np.maximum(0, high - p)], color=BLUE, marker="o", lw=1.6,
                capsize=3, label="Covariates minus paired")
    ax.plot(x, c, color=RED, marker="s", ls="--", lw=1.4, label="Selected comparator minus paired")
    ax.set(xlabel="Simulated spectral signal strength", ylabel="Detection rate", xticks=x, ylim=(-0.03, 1.05))
    legend_above(ax, 2)
    save(fig, "signal_detection", outputs)


# --------------------------------------------------------------------------- sensitivity and weights


def sensitivity(sens: pd.DataFrame, partitions: pd.DataFrame, outputs: dict[str, str]) -> None:
    if set(sens.setting) != set(SENS_LABELS):
        raise ValueError("Sensitivity settings changed; update figure labels")
    sens = sens.set_index("setting").loc[list(SENS_LABELS)]
    labels = [f"{SENS_LABELS[s]} ({int(n)})" for s, n in zip(sens.index, sens.n_participants)]
    labels += [f"Partition {int(s)}" for s in partitions.outer_seed]
    n_s = len(sens)
    fig, ax = plt.subplots(figsize=WIDE, layout="constrained")
    for key, lo, hi, label, color, marker, dx in [
        ("delta_mse_paired", "ci_95_delta_mse_low", "ci_95_delta_mse_high", "Covariates minus paired", BLUE, "o", -0.15),
        ("delta_vs_strongest_comparator", "ci_95_vs_comparator_low", "ci_95_vs_comparator_high",
         "Selected comparator minus paired", RED, "s", 0.15),
    ]:
        vals = finite(sens, [key, lo, hi])
        ax.vlines(np.arange(n_s) + dx, vals[:, 1], vals[:, 2], color=color, lw=1.3)
        ax.scatter(np.arange(n_s) + dx, vals[:, 0], color=color, marker=marker, s=22, zorder=3, label=label)
        ax.scatter(np.arange(len(partitions)) + n_s + dx, finite(partitions, [key]).ravel(), color=color,
                   marker=marker, s=22, zorder=3)
    ax.axvline(n_s - 0.5, color=GRAY, lw=1)
    ax.axhline(0, color=GRAY, lw=1, ls=":")
    ax.set(ylabel="Difference in MSE")
    category_axis(ax, labels)
    legend_above(ax, 2)
    save(fig, "sensitivity", outputs)


def weights(frame: pd.DataFrame, outputs: dict[str, str]) -> None:
    for block, name in [(1300, "weights_fingerprint"), (2850, "weights_ch")]:
        scale = 1e3 if block == 1300 else 1.0
        ylabel = "Coefficient (×10$^{-3}$)" if block == 1300 else "Coefficient"
        rows = frame[frame.block.astype(str).eq(str(block))].sort_values("wavenumber_cm1")
        if rows.empty:
            raise ValueError(f"Missing spectral block {block}")
        x, mean, sd = finite(rows, ["wavenumber_cm1", "paired_weight_mean", "paired_weight_sd"]).T
        fig, ax = plt.subplots(figsize=(5.4 if block == 1300 else 2.75, 2.3), layout="constrained")
        shade_bands(ax, x, legend=block == 1300)
        ax.fill_between(x, scale * (mean - sd), scale * (mean + sd), color=RED, alpha=0.18, lw=0,
                        label="±1 SD across folds")
        ax.plot(x, scale * mean, color=RED, lw=1.0, label="Mean across folds")
        ax.axhline(0, color=GRAY, lw=0.5)
        ax.set(xlabel="Raman shift (cm$^{-1}$)", ylabel=ylabel, xlim=(x.min(), x.max()))
        if block == 1300:
            legend_above(ax, 4)
        save(fig, name, outputs)


# --------------------------------------------------------------------------- main


def main() -> None:
    from src.analysis.io_utils import write_json_atomic

    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    })
    inputs, outputs = {}, {}
    cal = read_csv("validation_merged/simulation_calibration_report.csv", inputs)
    if set(cal.scenario) != set(SCENARIOS):
        raise ValueError("Configured simulation scenarios changed")
    cal = cal.set_index("scenario").loc[list(SCENARIOS)].reset_index()
    manifest_path = RESULTS / "cohort_primary_bootstrap/eligibility_and_split_manifest.json"
    inputs[manifest_path.relative_to(ROOT).as_posix()] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    boot = json.loads(manifest_path.read_text())["multiplicity_bootstrap"]
    comp = read_csv("cohort_primary_bootstrap/comparator_errors_and_differences.csv", inputs)

    workflow(outputs)
    spectral_figures(read_csv("spectral_summaries/cohort_spectral_summary.csv", inputs),
                     read_csv("spectral_summaries/paired_direction_loadings.csv", inputs), outputs)
    primary_mse(comp, outputs)
    primary_contrasts(boot, outputs)
    secondary(read_csv("cohort_sensitivity/secondary_endpoints_summary.csv", inputs), comp, outputs)
    repeatability(read_csv("cohort_primary_bootstrap/baseline_repeatability_report.csv", inputs), outputs)
    coverage(cal, outputs)
    simulation(cal, read_csv("validation_merged/simulation_scenarios_summary.csv", inputs), outputs)
    detection(read_csv("validation_merged/simulation_mde_curve.csv", inputs), outputs)
    sensitivity(
        read_csv("cohort_sensitivity/covariate_and_subset_sensitivity.csv", inputs),
        read_csv("cohort_sensitivity/outer_partition_seed_sensitivity.csv", inputs),
        outputs,
    )
    weights(read_csv("cohort_primary_bootstrap/fold_spectral_weights.csv", inputs), outputs)
    write_json_atomic(
        Path(__file__).resolve().parent / "figure_manifest.json",
        {
            "source": "Saved aggregate summaries; no model refitting",
            "input_sha256": inputs,
            "output_sha256": outputs,
            "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "matplotlib_version": matplotlib.__version__,
        },
    )
    print(f"Rendered {len(outputs)} single-panel PDF figures from {len(inputs)} saved sources.")


if __name__ == "__main__":
    main()
