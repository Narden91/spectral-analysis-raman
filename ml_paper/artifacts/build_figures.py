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
    "glycerol_peak": "#E69F00",
    "glycerol_wing_po4": "#BDBDBD",
    "glycerol_silent_bio": "#42949E",
    "ambient_trough": "#B594D4",
    "batch_1721": "#E58B7B",
}
BAND_STATUS_LABELS = {
    "glycerol_peak": "Glycerol peak",
    "glycerol_wing_po4": "Glycerol wing / PO4",
    "glycerol_silent_bio": "Glycerol-silent bio",
    "ambient_trough": "Ambient O2 / trough",
    "batch_1721": "1721 batch artifact",
}
# Local band metadata classifying the 21 windows by matrix/artifact status
# without importing src.raman_bands or attributing unsubtracted windows to biomolecules.
GLYCEROL_BAND_META: dict[str, dict[str, object]] = {
    "cytosine_786": {"bounds": (773, 796), "status": "glycerol_wing_po4"},
    "o_p_o_821": {"bounds": (812, 832), "status": "glycerol_wing_po4"},
    "tyrosine_851": {"bounds": (836, 874), "status": "glycerol_peak"},
    "c_o_c_sugar_925": {"bounds": (900, 938), "status": "glycerol_wing_po4"},
    "beta_sheet_980": {"bounds": (965, 995), "status": "glycerol_wing_po4"},
    "c_o_c_n_1060": {"bounds": (1044, 1078), "status": "glycerol_peak"},
    "lipid_cc_1089": {"bounds": (1082, 1098), "status": "glycerol_wing_po4"},
    "po2_cn_1112": {"bounds": (1105, 1120), "status": "glycerol_wing_po4"},
    "carotenoid_1156": {"bounds": (1145, 1165), "status": "glycerol_silent_bio"},
    "amide_iii_1258": {"bounds": (1240, 1280), "status": "glycerol_peak"},
    "ch2_twist_1301": {"bounds": (1290, 1325), "status": "glycerol_silent_bio"},
    "ch2_ch3_scissor_1440": {"bounds": (1430, 1445), "status": "glycerol_silent_bio"},
    "ch2_ch3_bend_1465": {"bounds": (1450, 1475), "status": "glycerol_peak"},
    "carotenoid_1525": {"bounds": (1510, 1535), "status": "glycerol_silent_bio"},
    "tryptophan_1555": {"bounds": (1550, 1560), "status": "ambient_trough"},
    "amide_i_1657": {"bounds": (1640, 1675), "status": "glycerol_silent_bio"},
    "lipid_carbonyl_1721": {"bounds": (1710, 1730), "status": "batch_1721"},
    "lipid_ester_1744": {"bounds": (1735, 1755), "status": "glycerol_silent_bio"},
    "ch2_sym_stretch_2853": {"bounds": (2845, 2860), "status": "glycerol_wing_po4"},
    "ch2_asym_stretch_2890": {"bounds": (2870, 2910), "status": "glycerol_peak"},
    "ch3_asym_stretch_2937": {"bounds": (2925, 2945), "status": "glycerol_peak"},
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
    kwargs = {"fontsize": 8, "handletextpad": 0.3, "columnspacing": 1.0}
    kwargs.update(kw)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, **kwargs)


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
    used: set[str] = set()
    for band in GLYCEROL_BAND_META.values():
        lo, hi = band["bounds"]  # type: ignore[misc]
        status = str(band["status"])
        if x.min() <= lo and hi <= x.max():
            label = BAND_STATUS_LABELS[status] if legend and status not in used else None
            ax.axvspan(lo, hi, color=BAND_COLORS[status], alpha=0.35, lw=0, label=label, zorder=0)
            used.add(status)


def fold_labels(rep: pd.DataFrame) -> list[str]:
    return [f"Fold {int(r.outer_fold)}\n(n={int(r.n_paired_test)})" for r in rep.itertuples()]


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
            legend_above(ax, 3, fontsize=7.3)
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
            legend_above(ax, 3, fontsize=7.3)
        save(fig, name, outputs)


# --------------------------------------------------------------------------- Track-1 diagnostics


def read_json(path: Path, inputs: dict[str, str]) -> dict:
    inputs[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text(encoding="utf-8"))


def batch_1721_runs_plot(profile: pd.DataFrame, summary: dict, outputs: dict[str, str]) -> None:
    batch = summary["batch_1721_runs"]
    runs = batch["run_sid_intervals"]
    fig, ax = plt.subplots(figsize=(7.2, 2.75), layout="constrained")
    for idx, (lo, hi) in enumerate(runs):
        ax.axvspan(lo - 0.5, hi + 0.5, color=RED, alpha=0.14, lw=0,
                   label="Contiguous 1721 run" if idx == 0 else None, zorder=0)
    ax.axvline(195.5, color=GRAY, lw=1.0, ls="-.", zorder=1)
    ax.text(197.5, float(profile["h1721_snr"].max()) * 0.96, "Block 200-250\n(85.4% SS)",
            fontsize=7.3, color=GRAY, va="top", ha="left")
    ax.axhline(5.0, color=GRAY, lw=0.9, ls="--", label="SNR = 5 criterion", zorder=1)

    groups = [
        ("SS", True, RED, "s", "Run-flagged SS"),
        ("FP", True, GOLD, "o", "Run-flagged FP"),
        ("SS", False, BLUE, "s", "Non-run SS"),
        ("FP", False, TEAL, "o", "Non-run FP"),
    ]
    for mode, flagged, color, marker, label in groups:
        sub = profile[(profile["acquisition_mode"] == mode) & (profile["is_run_flagged"] == flagged)]
        if not sub.empty:
            ax.scatter(sub["sample_label_numeric"], sub["h1721_snr"], color=color, marker=marker,
                       s=20, alpha=0.88, edgecolors="white", linewidths=0.35, label=label, zorder=3)

    ax.text(
        46.0,
        float(profile["h1721_snr"].max()) * 0.96,
        f"{int(batch['n_samples_snr_gt_5'])}/180 samples ({int(batch['n_participants_snr_gt_5'])}/92 participants) SNR > 5\n"
        f"Participant runs z = {batch['participant_runs_z']:.2f} (p = {batch['participant_runs_p']:.2e})\n"
        f"ICC(A,1) = {batch['icc_a1_raw']:.3f}",
        fontsize=7.2,
        color="#222222",
        va="top",
        ha="left",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": LIGHT, "alpha": 0.9},
    )
    ax.set(xlabel="Sample label number", ylabel="1721 cm$^{-1}$ chord SNR", xlim=(40, 255))
    legend_above(ax, 3, fontsize=7.5)
    save(fig, "batch_1721_runs", outputs)


def fold_cosine_decomposition_plot(
    folds: pd.DataFrame,
    retrieval: pd.DataFrame,
    outputs: dict[str, str],
) -> None:
    folds = folds.sort_values("outer_fold")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(8.2, 2.95), layout="constrained",
                                        gridspec_kw={"width_ratios": [1.35, 0.9, 0.65]})

    x = np.arange(len(folds))
    w = 0.25
    v_1721 = finite(folds, ["fp_abs_cos_1721"]).ravel()
    v_clos = finite(folds, ["fp_abs_cos_closure"]).ravel()
    v_chr2 = finite(folds, ["ch_r2_4mode"]).ravel()
    ax1.bar(x - w, v_1721, width=w, color=RED, label="|cos(FP, 1721)|", zorder=3)
    ax1.bar(x, v_clos, width=w, color=GOLD, hatch="//", edgecolor="white", lw=0.4,
            label="|cos(FP, glycerol)|", zorder=3)
    ax1.bar(x + w, v_chr2, width=w, color=TEAL, label="C-H 4-mode $R^2$", zorder=3)
    for j in range(len(folds)):
        ax1.text(j - w, v_1721[j] + 0.02, f"{v_1721[j]:.2f}", ha="center", va="bottom", fontsize=6.0, color=RED)
        ax1.text(j, v_clos[j] + 0.02, f"{v_clos[j]:.2f}", ha="center", va="bottom", fontsize=6.0, color="#8A6112")
        ax1.text(j + w, v_chr2[j] + 0.02, f"{v_chr2[j]:.2f}", ha="center", va="bottom", fontsize=6.0, color=TEAL)
    labels = [f"Fold {int(of)}\n($\\lambda$={lam:g})" for of, lam in zip(folds["outer_fold"], folds["lambda"])]
    category_axis(ax1, labels, rotate=False)
    ax1.set(ylabel="Alignment / explained variance", ylim=(0, 1.15))
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.8,
               handletextpad=0.25, columnspacing=0.6)
    ax1.set_title("a  Outer-fold physical capture", loc="left", fontsize=8.3, fontweight="bold", pad=20)

    subset_labels = {
        "10_gly_po4_plus_1721": "10 gly/PO4 + 1721 (11)",
        "all_21_bands": "All 21 bands (21)",
        "10_gly_po4_only": "10 gly/PO4 only (10)",
        "6_bio_clean": "6 bio clean (6)",
        "1721_1d_only": "1721 1D only (1)",
    }
    order = ["10_gly_po4_plus_1721", "all_21_bands", "10_gly_po4_only", "6_bio_clean", "1721_1d_only"]
    ret = retrieval.set_index("feature_subset").loc[order]
    y = np.arange(len(ret))[::-1]
    top1 = finite(ret, ["top1_retrieval"]).ravel()
    disc = finite(ret, ["discriminability"]).ravel()
    chance = float(ret["chance_top1"].iloc[0])

    ax2.barh(y, top1, height=0.52, color=BLUE, alpha=0.88, zorder=3)
    ax2.axvline(chance, color=GRAY, lw=1.0, ls=":", label=f"Chance ({chance:.3f})", zorder=2)
    for yy, val in zip(y, top1):
        ax2.text(val + 0.005, yy, f"{val:.3f} ({val / chance:.1f}x)", va="center", ha="left", fontsize=6.5, color=BLUE)
    ax2.set_yticks(y)
    ax2.set_yticklabels([subset_labels[k] for k in order], fontsize=7.2)
    ax2.set(xlabel="Top-1 A<->B retrieval", xlim=(0, 0.255))
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=6.8)
    ax2.set_title("b  Retrieval", loc="left", fontsize=8.3, fontweight="bold", pad=20)

    ax3.hlines(y, 0.70, disc, color=LIGHT, lw=1.8, zorder=2)
    ax3.scatter(disc, y, color=RED, marker="D", s=28, zorder=3)
    for yy, val in zip(y, disc):
        ax3.text(val + 0.004, yy, f"{val:.3f}", va="center", ha="left", fontsize=6.5, color=RED)
    ax3.set_yticks(y)
    ax3.set_yticklabels([])
    ax3.set(xlabel="Discriminability", xlim=(0.71, 0.835))
    ax3.set_title("c  Discriminability", loc="left", fontsize=8.3, fontweight="bold", pad=20)
    save(fig, "fold_cosine_decomposition", outputs)


def repeatability_rescue_plot(rescue: pd.DataFrame, outputs: dict[str, str]) -> None:
    rep_order = [
        ("locked_norm_1802", "Normalized\n1,802 ch"),
        ("map_r_lab_qe_358", "Map subtracted\n358 ch"),
        ("hotspot_weighted_r_lab_qe_358", "5x5 hotspot\n358 ch"),
        ("spatial_diff_rejected_358", "Spatial diff.\n358 ch"),
    ]
    strata = [
        ("fp_to_fp_35", "FP->FP (n=35)", BLUE, "o", -0.18),
        ("ss_to_ss_52", "SS->SS (n=52)", RED, "s", 0.0),
        ("all_88", "All pairs (n=88)", TEAL, "D", 0.18),
    ]
    indexed = rescue.set_index(["representation", "stratum"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.9), layout="constrained")

    x = np.arange(len(rep_order))
    for stratum, label, color, marker, dx in strata:
        icc_vals = np.array([float(indexed.loc[(rep, stratum), "pc1_icc_a1"]) for rep, _ in rep_order])
        tr_vals = np.array([float(indexed.loc[(rep, stratum), "trW_over_trT"]) for rep, _ in rep_order])
        ax1.scatter(x + dx, icc_vals, color=color, marker=marker, s=32, label=label, zorder=3)
        ax2.scatter(x + dx, tr_vals, color=color, marker=marker, s=32, label=label, zorder=3)
        if stratum == "ss_to_ss_52":
            ax1.plot(x[:3] + dx, icc_vals[:3], color=color, lw=1.0, ls="-", alpha=0.6, zorder=2)
            ax2.plot(x[:3] + dx, tr_vals[:3], color=color, lw=1.0, ls="-", alpha=0.6, zorder=2)

    category_axis(ax1, [lbl for _, lbl in rep_order], rotate=False)
    ax1.set(ylabel="PC1 ICC(A,1)", ylim=(0.15, 0.96))
    ax1.set_title("a  Repeatability by acquisition mode", loc="left", fontsize=8.5, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=7.2)

    category_axis(ax2, [lbl for _, lbl in rep_order], rotate=False)
    ax2.axhline(1.0, color=GRAY, lw=0.9, ls=":", label="tr(W)/tr(T) = 1.0")
    ax2.set(ylabel="Within / total trace (trW / trT)", ylim=(0.40, 1.92))
    ax2.set_title("b  Noise inflation & 5x5 hotspot SNR", loc="left", fontsize=8.5, fontweight="bold")
    ax2.tick_params(axis="x", labelsize=7.2)

    map_snr = float(indexed.loc[("map_r_lab_qe_358", "all_88"), "snr1658_gt5_pct"])
    hot_snr = float(indexed.loc[("hotspot_weighted_r_lab_qe_358", "all_88"), "snr1658_gt5_pct"])
    map_med = float(indexed.loc[("map_r_lab_qe_358", "all_88"), "median_1658_snr"])
    hot_med = float(indexed.loc[("hotspot_weighted_r_lab_qe_358", "all_88"), "median_1658_snr"])
    hibio_icc = float(indexed.loc[("map_r_lab_qe_no_1721_319", "hibio_clean_28"), "ratio_1299_1658_icc"])
    ax2.text(
        0.04,
        0.96,
        f"1658 SNR > 5: {map_snr:.1f}% -> {hot_snr:.1f}%\n"
        f"Med 1658 SNR: {map_med:.1f} -> {hot_med:.1f}\n"
        f"Hi-Bio 1299/1658 ICC = {hibio_icc:.3f}",
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=6.9,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": LIGHT, "alpha": 0.92},
    )
    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(h1, l1, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7.5, frameon=False)
    save(fig, "repeatability_rescue_modes", outputs)


def s18_s21_diagnostics_plot(
    stage2_dev_cal: pd.DataFrame,
    stage2_dev_summary: pd.DataFrame,
    outputs: dict[str, str],
) -> None:
    """Render S18-S21b pre-analytical artifact simulation diagnostics (R=256, B=250)."""
    fig, (ax_c, ax_d) = plt.subplots(1, 2, figsize=(7.8, 3.0), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.18, 1.0]})

    dev_order = [
        ("s18_glycerol_closure_pre_snv", "S18 (glycerol pre-SNV)"),
        ("s18b_glycerol_pre_snv_subtracted", "S18b (glycerol subtracted)"),
        ("s19_bimodal_acquisition_regime_omitted", "S19 (mode omitted)"),
        ("s19b_bimodal_acquisition_regime_modeled", "S19b (mode adjusted)"),
        ("s20_nonmonotone_block_drift_consecutive_pairs", "S20 (block + lag-1)"),
        ("s21_intermittent_contiguous_batch_artifact", "S21 (1721 runs)"),
        ("s21b_intermittent_batch_artifact_screened", "S21b (runs screened)"),
    ]
    cal_rows = stage2_dev_cal.set_index("scenario")
    scen_rows = stage2_dev_summary[stage2_dev_summary["n_participants"].eq(92)].set_index("scenario")
    keys = [k for k, _ in dev_order]
    lbls = [lbl for _, lbl in dev_order]
    y = np.arange(len(dev_order))[::-1]

    delta_vals = finite(cal_rows.loc[keys], ["target_delta_mse"]).ravel()
    det_vals = finite(cal_rows.loc[keys], ["detection_rate"]).ravel()
    icc_vals = finite(scen_rows.loc[keys], ["mean_spectral_icc_a1"]).ravel()
    r2_vals = finite(scen_rows.loc[keys], ["mean_recovery_r2_ldl_factor"]).ravel()

    is_recovered = np.array(["b_" in k for k in keys], dtype=bool)
    bar_colors = [TEAL if rec else RED for rec in is_recovered]
    ax_c.barh(y, delta_vals, height=0.56, color=bar_colors, zorder=3)
    for yy, dv, rec in zip(y, delta_vals, is_recovered):
        if not rec:
            ax_c.barh(yy, dv, height=0.56, facecolor="none", edgecolor="white", hatch="///", lw=0.4, zorder=4)
    ax_c.axvline(0.0, color=GRAY, lw=0.9, ls=":", zorder=2)
    for yy, dv, det in zip(y, delta_vals, det_vals):
        x_txt = max(dv, 0.0) + 0.015
        ax_c.text(x_txt, yy, f"{dv:+.3f} (det {100 * det:.1f}%)", va="center", ha="left",
                  fontsize=6.8, color="#222222")
    ax_c.set_yticks(y)
    ax_c.set_yticklabels(lbls, fontsize=7.5)
    ax_c.set(xlabel="Target $\\Delta$MSE (paired vs. covariates)", xlim=(-0.05, 0.78))
    ax_c.set_title("a  Target $\\Delta$MSE & detection (R=256, B=250)", loc="left",
                   fontsize=8.4, fontweight="bold", pad=22)

    ax_d.hlines(y, r2_vals, icc_vals, color=LIGHT, lw=2.0, zorder=2)
    ax_d.scatter(icc_vals, y, color=BLUE, marker="o", s=32, label="Spectral ICC(A,1)", zorder=3)
    ax_d.scatter(r2_vals[is_recovered], y[is_recovered], color=TEAL, marker="D", s=32,
                 label="Factor $R^2$ (with control)", zorder=4)
    ax_d.scatter(r2_vals[~is_recovered], y[~is_recovered], color=RED, marker="s", s=32,
                 label="Factor $R^2$ (with artifact)", zorder=4)
    for yy, r2v, iccv, rec in zip(y, r2_vals, icc_vals, is_recovered):
        ax_d.text(r2v - 0.025, yy, f"{r2v:.2f}", va="center", ha="right",
                  fontsize=6.8, color=TEAL if rec else RED)
        ax_d.text(iccv + 0.02, yy, f"{iccv:.2f}", va="center", ha="left", fontsize=6.8, color=BLUE)
    ax_d.set_yticks(y)
    ax_d.set_yticklabels([])
    ax_d.set(xlabel="Mean over R = 256 repetitions", xlim=(-0.02, 1.13))
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=3, fontsize=6.7,
                handletextpad=0.25, columnspacing=0.6)
    ax_d.set_title("b  Repeatability vs. factor $R^2$", loc="left",
                   fontsize=8.4, fontweight="bold", pad=22)

    save(fig, "s18_s21_diagnostics", outputs)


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

    arch_tex = OUT / "architecture_overview.tex"
    arch_pdf = OUT / "architecture_overview.pdf"
    if not arch_tex.exists() or not arch_pdf.exists():
        raise FileNotFoundError("Missing ml_paper/figures/architecture_overview.{tex,pdf}")
    inputs[arch_tex.relative_to(ROOT).as_posix()] = hashlib.sha256(arch_tex.read_bytes()).hexdigest()
    outputs[arch_pdf.relative_to(ROOT).as_posix()] = hashlib.sha256(arch_pdf.read_bytes()).hexdigest()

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

    diag_summary = read_json(RESULTS / "glycerol_diagnostics/cohort_preanalytical_summary.json", inputs)
    batch_1721_runs_plot(read_csv("glycerol_diagnostics/batch_1721_run_profile.csv", inputs), diag_summary, outputs)
    fold_cosine_decomposition_plot(
        read_csv("glycerol_diagnostics/fold_loading_decomposition.csv", inputs),
        read_csv("glycerol_diagnostics/retrieval_band_decomposition.csv", inputs),
        outputs,
    )
    repeatability_rescue_plot(read_csv("glycerol_diagnostics/repeatability_rescue_summary.csv", inputs), outputs)
    s18_s21_diagnostics_plot(
        read_csv("validation_stage2_dev/simulation_calibration_report.csv", inputs),
        read_csv("validation_stage2_dev/simulation_scenarios_summary.csv", inputs),
        outputs,
    )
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
