"""Build aggregate reporting tables and audit saved manuscript results locally."""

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

OUT = Path(__file__).resolve().parent
RESULTS = ROOT / "Results_manuscript_ml"
PRIMARY = RESULTS / "cohort_primary_bootstrap"
SENS = RESULTS / "cohort_sensitivity"
CAL = RESULTS / "validation_merged"
INPUTS = {}


def read_csv(path):
    INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path)


def esc(value):
    return "".join({"_": r"\_", "&": r"\&", "%": r"\%", "#": r"\#"}.get(c, c) for c in str(value))


def fmt(value):
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "--"
        if 0 < abs(value) < 0.001:
            mantissa, exponent = f"{value:.1e}".split("e")
            return rf"${mantissa}\times10^{{{int(exponent)}}}$"
        return f"{value:.3f}"
    return esc(value)


def longtable(title, label, headers, rows, widths=None):
    spec = widths or ("l" + "r" * (len(headers) - 1))
    lines = [
        r"\begingroup\scriptsize\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{" + spec + "}",
        r"\caption{" + title + r"}\label{" + label + r"}\\",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule\endfirsthead",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule\endhead",
    ]
    lines += [" & ".join(fmt(v) for v in row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{longtable}\endgroup", ""]
    return "\n".join(lines)


def main():
    from src.analysis.io_utils import write_json_atomic, write_text_atomic

    cal = read_csv(CAL / "simulation_calibration_report.csv")
    scen = read_csv(CAL / "simulation_scenarios_summary.csv")
    mde = read_csv(CAL / "simulation_mde_curve.csv")
    comp = read_csv(PRIMARY / "comparator_errors_and_differences.csv")
    rep = read_csv(PRIMARY / "baseline_repeatability_report.csv")
    angles = read_csv(PRIMARY / "subspace_principal_angles.csv")
    settings = read_csv(PRIMARY / "fold_selected_settings.csv")
    sens = read_csv(SENS / "covariate_and_subset_sensitivity.csv")
    seeds = read_csv(SENS / "outer_partition_seed_sensitivity.csv")
    secondary = read_csv(SENS / "secondary_endpoints_summary.csv")
    anchors = read_csv(SENS / "anchor_associations_continuous.csv")
    manifest_path = PRIMARY / "eligibility_and_split_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    INPUTS[str(manifest_path.relative_to(ROOT))] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    boot = manifest["multiplicity_bootstrap"]
    provenance = []
    for folder in [RESULTS / "cohort_primary_point", PRIMARY, SENS]:
        path = next(folder.glob("run_provenance_*.json"))
        record = json.loads(path.read_text())
        provenance.append(
            {k: record[k] for k in ["git_commit", "git_diff_sha256", "config_sha256", "git_worktree_dirty"]}
        )
        INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert len({p["config_sha256"] for p in provenance}) == 1
    assert len({p["git_commit"] for p in provenance}) == 1
    point_csvs = list((RESULTS / "cohort_primary_point").glob("*.csv"))
    assert len(point_csvs) == 6
    assert all(p.read_bytes() == (PRIMARY / p.name).read_bytes() for p in point_csvs)
    for name in ["nested_held_out_predictions.csv", "bootstrap_draws.npz"]:
        INPUTS[str((PRIMARY / name).relative_to(ROOT))] = hashlib.sha256((PRIMARY / name).read_bytes()).hexdigest()

    # Validate participant predictions locally; export aggregate checks only.
    pred = pd.read_csv(PRIMARY / "nested_held_out_predictions.csv", dtype={"participant_id": str})
    assert len(pred) == 92 and pred.participant_id.is_unique
    assert pred.outer_fold.to_dict() == {
        i: manifest["participant_outer_fold"][p] for i, p in enumerate(pred.participant_id)
    }
    metric_errors = {}
    for model in comp.model.unique():
        row = comp[(comp.model == model) & (comp.baseline_model == "covariate_ridge")].iloc[0]
        residual = pred.y_true_ldl_mmol_l - pred["pred_" + model]
        err = abs(float(np.mean(residual**2)) - row.mse_model)
        assert err < 1e-12
        assert abs(float(np.mean(abs(residual))) - row.mae_model) < 1e-12
        metric_errors[model] = err
    draws = np.load(PRIMARY / "bootstrap_draws.npz")
    for key, sdkey, pointkey, cikey in [
        ("delta_mse", "oof_sds_delta_mse", "point_estimate_delta_mse", "ci_95_delta_mse"),
        ("vs_comparator", "oof_sds_vs_comparator", "point_estimate_vs_comparator", "ci_95_vs_comparator"),
        (
            "strongest_vs_covariate",
            "oof_sds_strongest_vs_covariate",
            "point_estimate_strongest_vs_covariate",
            "ci_95_strongest_vs_covariate",
        ),
    ]:
        assert draws[key].shape == (2000,) and np.isfinite(draws[key]).all()
        assert (draws[sdkey] > 1e-12).all()
        pivot = (draws[key] - draws[key].mean()) / draws[sdkey]
        base_sd = boot["oof_loss_diff_sd_" + key]
        interval = boot[pointkey] - np.quantile(pivot, [0.975, 0.025]) * base_sd
        np.testing.assert_allclose(interval, boot[cikey], atol=1e-12, rtol=0)
    assert len(cal) == 17 and not cal.scenario.duplicated().any()
    assert (cal.n_repetitions == 1000).all() and (cal.n_bootstraps == 2000).all()
    assert (cal.n_test_participants == 25000).all() and not cal.compact_grid.any()
    assert (cal.seed_set == "validation").all() and cal.gate_is_confirmatory.all()
    assert len(scen) == 51 and not scen.duplicated(["scenario", "n_participants"]).any()
    for name in ["simulation_calibration_report.csv", "simulation_scenarios_summary.csv", "simulation_mde_curve.csv"]:
        merged = pd.read_csv(CAL / name).drop(columns="source_dir", errors="ignore")
        source_names = {"mde_signal_curve"} if name == "simulation_mde_curve.csv" else set(cal.scenario)
        parts = [pd.read_csv(RESULTS / "validation" / folder / name) for folder in sorted(source_names)]
        raw = pd.concat(parts, ignore_index=True)
        sort_cols = [c for c in ["scenario", "n_participants", "signal_strength"] if c in merged]
        pd.testing.assert_frame_equal(
            merged.sort_values(sort_cols).reset_index(drop=True),
            raw.sort_values(sort_cols).reset_index(drop=True),
            check_dtype=False,
        )
    ids = {name: f"S{i + 1:02d}" for i, name in enumerate(cal.scenario)}
    names = [
        "Linear signal",
        "No association",
        "Nonlinear proxy, linear adjustment",
        "Nonlinear proxy, quadratic adjustment",
        "A/B shift and label drift",
        "Formula-linked LDL-C",
        "Uncorrelated anchors",
        "Highly correlated anchors",
        "Map dropout",
        "Omit label trend",
        "High-dimensional nuisance",
        "Shared preparation",
        "Correlated A/B errors",
        "Unequal A/B errors",
        "Nonlinear spectral signal",
        "Correlated maps",
        "Missing covariates",
    ]
    labels = dict(zip(cal.scenario, names))
    tables = []
    tables.append(
        longtable(
            "Simulation scenario key; identifiers follow the locked configuration.",
            "tab:scenario_key",
            ["ID", "Scenario"],
            [(ids[n], labels[n]) for n in cal.scenario],
            "lp{0.75\\textwidth}",
        )
    )
    tables.append(
        longtable(
            "Validation coverage and gate outcomes. P and C denote primary and comparator contrasts; L is the Wilson lower bound. All dataset failure rates are zero.",
            "tab:simulation_calibration",
            ["ID", "P cover", "P L", "P gate", "C cover", "C L", "C gate"],
            [
                (
                    ids[r.scenario],
                    r.unconditional_coverage,
                    r.wilson_95_lower,
                    "Pass" if r.passes_provisional_gate else "Fail",
                    r.unconditional_coverage_vs_comparator,
                    r.wilson_95_lower_vs_comparator,
                    "Pass" if r.passes_provisional_gate_vs_comparator else "Fail",
                )
                for r in cal.itertuples()
            ],
        )
    )
    tables.append(
        longtable(
            "Target uncertainty and interval diagnostics, primary contrast. SE combines training and shared test-cohort uncertainty; sensitivity is minimum coverage across the target uncertainty range.",
            "tab:calibration_diagnostics",
            ["ID", "Target", "SE", "Bias", "Width", "Sensitivity", "Detect"],
            [
                (
                    ids[r.scenario],
                    r.target_delta_mse,
                    r.target_total_se,
                    r.bias,
                    r.mean_interval_width,
                    r.target_sensitivity_min_coverage,
                    r.detection_rate,
                )
                for r in cal.itertuples()
            ],
        )
    )
    tables.append(
        longtable(
            "Comparator target and interval diagnostics; positive targets favor the paired procedure.",
            "tab:comparator_diagnostics",
            ["ID", "Target", "SE", "Bias", "Width", "Sensitivity", "Detect"],
            [
                (
                    ids[r.scenario],
                    r.target_delta_vs_comparator,
                    r.target_total_se_vs_comparator,
                    r.bias_vs_comparator,
                    r.mean_interval_width_vs_comparator,
                    r.target_sensitivity_min_coverage_vs_comparator,
                    r.detection_rate_vs_comparator,
                )
                for r in cal.itertuples()
            ],
        )
    )
    tables.append(
        longtable(
            "Scenario performance across all planned sample sizes. Recovery is known-factor reconstruction in simulation; it is not a cohort biological estimate.",
            "tab:synthetic_scenarios",
            ["ID", "$N$", "$\\Delta_P$", "$\\Delta_C$", "Spec. ICC", "Recovery $R^2$"],
            [
                (
                    ids[r.scenario],
                    r.n_participants,
                    r.mean_delta_mse_paired,
                    r.mean_delta_vs_strongest_comparator,
                    r.mean_spectral_icc_a1,
                    r.mean_recovery_r2_ldl_factor,
                )
                for r in scen.itertuples()
            ],
        )
    )
    tables.append(
        longtable(
            "Signal-grid detection rates in simulation; no continuous MDE or clinical detection threshold is inferred.",
            "tab:mde",
            ["Signal", "Target P", "Detect P", "Cover P", "Target C", "Detect C"],
            [
                (
                    r.signal_strength,
                    r.target_delta_mse,
                    r.detection_rate_delta_mse,
                    r.unconditional_coverage,
                    r.target_delta_vs_comparator,
                    r.detection_rate_vs_comparator,
                )
                for r in mde.itertuples()
            ],
        )
    )
    models = {
        "covariate_ridge": "Covariates",
        "fixed_band_ridge": "Fixed bands",
        "pca_ridge": "PCA",
        "pls_regression": "PLS",
        "paired_linear_ridge": "Paired",
        "strongest_comparator": "Inner-selected",
        "band_paired_ridge": "Band-paired",
    }
    primary = longtable(
        "Held-out LDL-C prediction on the recorded scale. Relative reduction is versus covariates; negative values indicate increased error. Calibration is descriptive.",
        "tab:primary_prediction",
        ["Procedure", "MSE", "Rel. red.", "RMSE", "MAE", "Cal. int.", "Slope"],
        [
            (
                models[r.model],
                r.mse_model,
                r.relative_mse_reduction,
                r.rmse_model,
                r.mae_model,
                r.calibration_intercept,
                r.calibration_slope,
            )
            for r in comp[comp.baseline_model == "covariate_ridge"].itertuples()
        ],
    )
    write_text_atomic(OUT / "tables/observed_primary.tex", primary)
    prefixes = [
        ("paired", "Paired"),
        ("fixed_band", "Bands"),
        ("pca", "PCA"),
        ("pls", "PLS"),
        ("strongest_comparator", "Selected"),
    ]
    tables.append(
        longtable(
            "Fold-specific single-sample agreement and spectral scale for every comparator. No ICC is pooled across fitted models. Share is the stored spectral variance ratio, not explained outcome variance.",
            "tab:repeatability_plan",
            ["Fold", "Model", "$n_P$", "Full ICC", "Spec. ICC", "SD($s$)", "Share", "RMSD"],
            [
                (
                    int(r.outer_fold),
                    label,
                    int(r.n_paired_test),
                    r[p + "_full_icc_estimate"],
                    r[p + "_spectral_icc_estimate"],
                    r[p + "_sd_spectral_contrib"],
                    r[p + "_spectral_variance_share"],
                    r[p + "_spectral_icc_rmsd"],
                )
                for _, r in rep.iterrows()
                for p, label in prefixes
            ],
        )
    )
    tables.append(
        longtable(
            "Multivariate discrimination and bidirectional retrieval within each test fold. Global candidates number 18 or 17; local candidate sets use the locked label window.",
            "tab:retrieval",
            ["Fold", "Model", "Discrim.", "Top-1", "Chance", "Local", "Local chance"],
            [
                (
                    int(r.outer_fold),
                    label,
                    r[p + "_discriminability_score"],
                    r[p + "_discriminability_retrieval_top1"],
                    r[p + "_discriminability_retrieval_chance"],
                    r[p + "_discriminability_local_retrieval_top1"],
                    r[p + "_discriminability_local_retrieval_chance"],
                )
                for _, r in rep.iterrows()
                for p, label in [("paired", "Paired"), ("pca", "PCA"), ("band", "Bands"), ("pls", "PLS")]
            ],
        )
    )
    tables.append(
        longtable(
            "Subspace angles in common spectral coordinates (degrees). Only the first three individual angles are stored; the maximum includes all shared dimensions.",
            "tab:angles",
            ["Model", "Folds", "Dims", "$\\theta_1$", "$\\theta_2$", "$\\theta_3$", "Maximum"],
            [
                (
                    models[r.model],
                    f"{r.fold_a}/{r.fold_b}",
                    f"{r.dim_a}/{r.dim_b}",
                    r.angle_1_deg,
                    r.angle_2_deg,
                    r.angle_3_deg,
                    r.max_principal_angle_deg,
                )
                for r in angles.itertuples()
            ],
        )
    )
    tables.append(
        longtable(
            "Selected paired settings and disagreement diagnostics. No invalid candidates or dropped covariates were recorded.",
            "tab:settings",
            ["Fold", "$k$", "$\\lambda$", "$r$", "$\\alpha$", "$\\mathrm{tr}W/\\mathrm{tr}T$", "Shift share"],
            [
                (
                    r.outer_fold,
                    r.paired_k,
                    r.paired_lambda,
                    r.paired_r,
                    r.paired_alpha,
                    r.tr_W_over_tr_T,
                    r.mean_ab_shift_share_of_tr_W,
                )
                for r in settings.itertuples()
            ],
        )
    )
    tables.append(
        longtable(
            "Covariate and subset sensitivities. P is covariate-only minus paired MSE; C is selected-comparator minus paired MSE. Ranges are descriptive studentized bootstrap endpoints.",
            "tab:sensitivity_plan",
            ["Setting", "$N$", "$\\Delta_P$", "P low", "P high", "$\\Delta_C$"],
            [
                (
                    r.setting.replace("_", " "),
                    r.n_participants,
                    r.delta_mse_paired,
                    r.ci_95_delta_mse_low,
                    r.ci_95_delta_mse_high,
                    r.delta_vs_strongest_comparator,
                )
                for r in sens.itertuples()
            ],
            "p{0.36\\textwidth}rrrrr",
        )
    )
    tables.append(
        longtable(
            "All locked partition results; seed 42 is primary. Partitions are dependent.",
            "tab:seeds",
            ["Seed", "MSE cov.", "MSE paired", "$\\Delta_P$", "$\\Delta_C$"],
            [
                (r.outer_seed, r.mse_covariate, r.mse_paired, r.delta_mse_paired, r.delta_vs_strongest_comparator)
                for r in seeds.itertuples()
            ],
        )
    )
    tables.append(
        longtable(
            "Secondary endpoint models, each with repeated inner selection; descriptive comparisons only. Platelet errors use the recorded count scale.",
            "tab:secondary",
            ["Endpoint", "MSE cov.", "MSE paired", "Rel. red.", "RMSE", "$\\Delta_C$"],
            [
                (
                    r.endpoint.replace("_mmol_l", "").replace("plt_10e9_l", "Platelets"),
                    r.mse_covariate,
                    r.mse_paired,
                    r.relative_mse_reduction,
                    r.rmse_paired,
                    r.delta_vs_strongest_comparator,
                )
                for r in secondary.itertuples()
            ],
        )
    )
    tables.append(
        longtable(
            "Continuous anchor associations with the LDL-C-trained spectral contribution. LDL-C is supervised; other anchors are descriptive and receive no confirmatory testing.",
            "tab:anchors",
            ["Anchor", "$r$", "$\\rho$", "Low", "High", "Sign stability", "Fold min", "Fold max"],
            [
                (
                    r.anchor.replace("_mmol_l", "").replace("plt_10e9_l", "Platelets"),
                    r.partial_pearson_r,
                    r.partial_spearman_rho,
                    r.resample_ci_low,
                    r.resample_ci_high,
                    r.sign_stability,
                    r.fold_min_partial_r,
                    r.fold_max_partial_r,
                )
                for r in anchors.itertuples()
            ],
        )
    )
    for suffix, label in [("", "primary"), ("_vs_comparator", "comparator")]:
        tables.append(
            longtable(
                "Separated target standard errors and tail noncoverage rates for the "
                + label
                + " contrast. Training SE is conditional on the shared test cohort; total SE uses the crossed variance estimator.",
                "tab:target_se_" + label,
                ["ID", "Training SE", "Test SE", "Total SE", "Lower miss", "Upper miss"],
                [
                    (
                        ids[r.scenario],
                        r["target_monte_carlo_se" + suffix],
                        r["target_test_cohort_se" + suffix],
                        r["target_total_se" + suffix],
                        r["lower_noncoverage_rate" + suffix],
                        r["upper_noncoverage_rate" + suffix],
                    )
                    for _, r in cal.iterrows()
                ],
            )
        )
    tables.append(
        longtable(
            "Agreement ANOVA mean squares and signed sample differences, retained separately for full predictions (F) and spectral contributions (S). Values are on each fitted model's recorded prediction scale.",
            "tab:agreement_anova",
            ["Fold", "Model", "Part", "Mean diff.", "MS participant", "MS position", "MS error"],
            [
                (
                    int(r.outer_fold),
                    label,
                    part,
                    r[f"{p}_{kind}_icc_mean_diff"],
                    r[f"{p}_{kind}_icc_ms_between_participants"],
                    r[f"{p}_{kind}_icc_ms_between_positions"],
                    r[f"{p}_{kind}_icc_ms_error"],
                )
                for _, r in rep.iterrows()
                for p, label in prefixes
                for kind, part in [("full", "F"), ("spectral", "S")]
            ],
        )
    )
    tables.append(
        longtable(
            "Inner-validation MSEs and selected established procedure in each outer fold. Selection uses inner rather than outer error.",
            "tab:inner_selection",
            ["Fold", "Selected", "Cov.", "Bands", "PCA", "PLS", "Paired"],
            [
                (
                    int(r.outer_fold),
                    models[r.strongest_comparator_name],
                    r.inner_mse_covariate_ridge,
                    r.inner_mse_fixed_band_ridge,
                    r.inner_mse_pca_ridge,
                    r.inner_mse_pls_regression,
                    r.inner_mse_paired_linear_ridge,
                )
                for r in settings.itertuples()
            ],
        )
    )
    tables.append(
        longtable(
            "All sensitivity model errors. Differences between subset populations do not estimate paired effects on an unchanged cohort.",
            "tab:sensitivity_errors",
            ["Setting", "Cov.", "Paired", "Bands", "PCA", "PLS"],
            [
                (r.setting.replace("_", " "), r.mse_covariate, r.mse_paired, r.mse_fixed_band, r.mse_pca, r.mse_pls)
                for r in sens.itertuples()
            ],
            "p{0.36\\textwidth}rrrrr",
        )
    )
    write_text_atomic(OUT / "tables/observed_supplement.tex", "\n".join(tables))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for ax, suffix, title in zip(
        axes, ["", "_vs_comparator"], ["Covariates minus paired", "Selected comparator minus paired"]
    ):
        y = np.arange(len(cal))
        ax.hlines(y, cal["wilson_95_lower" + suffix], cal["wilson_95_upper" + suffix], color="#4477AA")
        ax.scatter(cal["unconditional_coverage" + suffix], y, color="#4477AA", s=15)
        ax.axvline(0.925, color="#AA3377", linestyle="--", label="Lower-bound gate 0.925")
        ax.set(
            yticks=y,
            yticklabels=list(ids.values()),
            xlabel="Coverage and Wilson interval",
            title=title,
            xlim=(0.90, 1.002),
        )
        ax.invert_yaxis()
    axes[0].legend(fontsize=7)
    fig.savefig(OUT / "figures/validation_coverage.png", dpi=220)
    plt.close(fig)
    audit = {
        "review_date": "2026-11-28",
        "source": "Saved study outputs; no model refitting",
        "n_participants": len(pred),
        "max_recomputed_mse_error": max(metric_errors.values()),
        "bootstrap_intervals_reconstructed": 3,
        "merged_reports_match_scenario_sources": True,
        "point_and_bootstrap_csvs_identical": True,
        "cohort_provenance": provenance,
        "report_builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "failed_primary_gate_scenarios": cal.loc[~cal.passes_provisional_gate, "scenario"].tolist(),
        "all_comparator_gates_pass": bool(cal.passes_provisional_gate_vs_comparator.all()),
        "input_sha256": INPUTS,
        "limits": [
            "No patient-level rows exported",
            "Run worktrees were dirty; saved provenance identifies commit and diff hash, not a reconstructed source checkout",
            "No raw-data rerun or independent assay verification",
            "Shared estimated simulation targets make Wilson interpretation approximate",
            "Clinical units remain source-assumed",
        ],
    }
    write_json_atomic(OUT / "results_audit.json", audit)
    print(
        "Verified 7 model MSE/MAE summaries, 3 bootstrap intervals, and all merged simulation rows; wrote aggregate tables, coverage figure, audit."
    )


if __name__ == "__main__":
    main()
