"""Build aggregate reporting tables and audit saved manuscript results locally."""

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = Path(__file__).resolve().parent
PAPER = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "Results_manuscript_ml"
PRIMARY = RESULTS / "cohort_primary_bootstrap"
SENS = RESULTS / "cohort_sensitivity"
CAL = RESULTS / "validation_merged"
GLYCEROL_DIAG = RESULTS / "glycerol_diagnostics"
STAGE2_DEV = RESULTS / "validation_stage2_dev"
INPUTS = {}


class RawTex(str):
    """Preformatted LaTeX fragment passed through table cells without escaping."""


def read_csv(path):
    INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path)


def read_json(path):
    INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text(encoding="utf-8"))


def esc(value):
    return "".join({"_": r"\_", "&": r"\&", "%": r"\%", "#": r"\#"}.get(c, c) for c in str(value))


def fmt(value):
    if isinstance(value, RawTex):
        return str(value)
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "--"
        if 0 < abs(value) < 0.001:
            mantissa, exponent = f"{value:.1e}".split("e")
            return rf"${mantissa}\times10^{{{int(exponent)}}}$"
        rendered = f"{value:.3f}"
        if rendered == "-0.000":
            return "0.000"
        return f"${rendered}$" if rendered.startswith("-") else rendered
    return esc(value)


ENDPOINT_NAMES = {
    "ldl_mmol_l": "LDL-C",
    "hdl_mmol_l": "HDL-C",
    "triglycerides_mmol_l": "Triglycerides",
    "plt_10e9_l": "Platelets",
}
SETTING_NAMES = {
    "primary": "Primary covariates",
    "no_label_trend": "No label trend",
    "quadratic_label_trend": "Quadratic label trend",
    "quadratic_age_and_label": "Quadratic age and label",
    "pre_event_risk_factors": "Pre-stroke risk factors",
    "all_eligible": "All eligible samples",
    "paired_only": "Paired participants only",
    "single_sample": "One sample per participant",
    "three_map_complete": "Three-map-complete samples",
}


def float_table(title, label, headers, rows, widths=None):
    spec = "@{}" + (widths or ("l" + "r" * (len(headers) - 1))) + "@{}"
    lines = [
        r"\begin{table}[!htb]",
        r"\centering",
        r"\caption{" + title + "}",
        r"\label{" + label + "}",
        r"\small",
        r"\begin{tabular}{" + spec + "}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(fmt(v) for v in row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def longtable(title, label, headers, rows, widths=None):
    spec = "@{}" + (widths or ("l" + "r" * (len(headers) - 1))) + "@{}"
    # Keep the caption, header, and first rows together; longtable breaks the rest across pages.
    required_height = min(220, 130 + 13 * len(rows))
    lines = [
        rf"\par\ifdim\dimexpr\pagegoal-\pagetotal\relax<{required_height}pt\newpage\fi",
        r"\begingroup\small",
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
    lines += [r"\bottomrule", r"\end{longtable}\endgroup"]
    return "\n".join(lines)


def replace_inline_table(tex_source, label, replacement):
    esc_label = re.escape(label)
    patterns = [
        rf"\\par\\ifdim[^\n]*\n\\begingroup[^\n]*\n\\begin\{{longtable\}}"
        rf"(?:(?!\\begin\{{longtable\}}).)*?\\label\{{{esc_label}\}}"
        rf"(?:(?!\\end\{{longtable\}}).)*?\\end\{{longtable\}}\\endgroup",
        rf"\\begin\{{table\}}\[!htb\](?:(?!\\begin\{{table\}}).)*?"
        rf"\\label\{{{esc_label}\}}(?:(?!\\end\{{table\}}).)*?\\end\{{table\}}",
    ]
    for pat in patterns:
        updated, count = re.subn(pat, lambda _m: replacement, tex_source, count=1, flags=re.DOTALL)
        if count == 1:
            return updated
    raise ValueError(f"Could not find inline table {label!r} to update")


def build_track1_tables():
    """Build Track-1 aggregate tables from saved outcome-free diagnostics and dev runs."""
    diag = read_json(GLYCEROL_DIAG / "cohort_preanalytical_summary.json")
    fold_dec = read_csv(GLYCEROL_DIAG / "fold_loading_decomposition.csv")
    ret_dec = read_csv(GLYCEROL_DIAG / "retrieval_band_decomposition.csv")
    rep_res = read_csv(GLYCEROL_DIAG / "repeatability_rescue_summary.csv")
    dev_cal = read_csv(STAGE2_DEV / "simulation_calibration_report.csv")
    dev_scen = read_csv(STAGE2_DEV / "simulation_scenarios_summary.csv")

    assert diag["store_parity"]["parity_ok"] is True
    assert diag["cohort_counts"]["n_participants"] == 92
    assert len(fold_dec) == 5 and len(ret_dec) == 5 and len(rep_res) == 16
    assert len(dev_cal) == 7 and len(dev_scen) == 7
    assert not dev_cal.scenario.duplicated().any()
    assert (dev_cal.n_repetitions == 256).all() and (dev_cal.n_bootstraps == 250).all()
    assert (dev_cal.seed_set == "development").all() and not dev_cal.gate_is_confirmatory.any()
    assert (dev_cal.dataset_failure_rate == 0.0).all()

    cc = diag["cohort_counts"]
    sp = diag["store_parity"]
    gd = diag["glycerol_dominance"]
    cl = diag["closure_collapse"]
    am = diag["acquisition_modes"]
    sb = diag["sample_blocks"]
    br = diag["batch_1721_runs"]

    track1_tables = []
    track1_tables.append(
        longtable(
            "Pre-analytical summary for the $N=92$ cohort (88 paired, 4 single-sample, 180 samples, 17,725 retained fingerprint pixels).",
            "tab:glycerol_preanalytical",
            ["Domain", "Measure", "Value"],
            [
                (
                    "Store parity",
                    "Max abs. diff. vs. spectral summaries (FP / C--H)",
                    RawTex(f"{fmt(sp['max_abs_diff_fp_mean'])} / {fmt(sp['max_abs_diff_ch_mean'])}"),
                ),
                (
                    "Cohort counts",
                    "Participants (paired / single-sample); samples",
                    f"{cc['n_participants']} ({cc['n_paired']} / {cc['n_single_sample']}); {cc['n_samples']}",
                ),
                (
                    "Cohort counts",
                    "Retained 1300-block pixels (all / stroke eligible)",
                    f"{cc['n_retained_pixels_1300']:,} / {cc['n_retained_pixels_1300_stroke_eligible']:,}",
                ),
                (
                    "Glycerol dominance",
                    "Empirical FP glycerol area, median (IQR)",
                    f"{gd['fp_empirical_median_pct']:.2f}% ({gd['fp_empirical_iqr_pct'][0]:.2f}--{gd['fp_empirical_iqr_pct'][1]:.2f}%)",
                ),
                (
                    "Glycerol dominance",
                    RawTex(r"Lab-QE FP glycerol area, median; $r(\alpha_{\mathrm{emp}}, \alpha_{\mathrm{lab}})$"),
                    f"{gd['fp_lab_qe_median_pct']:.2f}%; {gd['r_alpha_emp_vs_lab']:.5f}",
                ),
                (
                    "Glycerol dominance",
                    "Empirical C--H glycerol area, median (IQR)",
                    f"{gd['ch_empirical_median_pct']:.2f}% ({gd['ch_empirical_iqr_pct'][0]:.2f}--{gd['ch_empirical_iqr_pct'][1]:.2f}%)",
                ),
                (
                    "Glycerol dominance",
                    RawTex(r"Samples with $851 > 1657$ / $851 \ge 50$ counts"),
                    f"{gd['n_samples_851_gt_1657']}/{cc['n_samples']} / {gd['n_samples_851_ge_50']}/{cc['n_samples']}",
                ),
                (
                    "Dilution distortion",
                    RawTex(r"FP PC1 variance / $|\rho|$ vs.\ bio/glycerol"),
                    f"{cl['fp_pc1_var_pct']:.1f}% / {cl['fp_pc1_abs_rho_bio_over_glyc']:.3f}",
                ),
                (
                    "Dilution distortion",
                    RawTex(r"MFA PC1 variance / $|\rho|$ bio/glyc / $|\rho|$ $\alpha$"),
                    f"{cl['mfa_pc1_var_pct']:.1f}% / {cl['mfa_pc1_abs_rho_bio_over_glyc']:.3f} / {cl['mfa_pc1_abs_rho_alpha']:.3f}",
                ),
                (
                    "Dilution distortion",
                    "Negative 21-window pairs (raw to SNV)",
                    RawTex(rf"{cl['neg_pairs_raw_pct']:.1f}\% $\to$ {cl['neg_pairs_snv_pct']:.1f}\%"),
                ),
                (
                    "Acquisition modes",
                    RawTex(r"Samples (FP / SS) and median $\alpha$ (SS/FP)"),
                    f"{am['n_fp_samples']} / {am['n_ss_samples']}; {am['fp_median_alpha']:.3f} / {am['ss_median_alpha']:.3f} ({am['ss_over_fp_alpha_ratio']:.2f}x)",
                ),
                (
                    "Acquisition modes",
                    "Median 1657 intensity (FP / SS)",
                    f"{am['fp_median_i1657']:.2f} / {am['ss_median_i1657']:.2f}",
                ),
                (
                    "Acquisition modes",
                    RawTex(r"Pairs (SS$\to$SS / FP$\to$FP / mixed)"),
                    f"{am['n_ss_to_ss_pairs']} / {am['n_fp_to_fp_pairs']} / {am['n_mixed_pairs']}",
                ),
                (
                    "Acquisition modes",
                    "Map or block mixing (within-sample / cross-block)",
                    f"{am['within_sample_map_mixing']} / {am['cross_block_mixing']}",
                ),
                (
                    "Sample blocks",
                    RawTex(r"Consecutive pairs; lag-1 bio/glycerol $r$ ($p$)"),
                    RawTex(
                        f"{sb['n_consecutive_pairs']}/{sb['n_total_pairs']}; "
                        f"{fmt(sb['lag1_bio_over_glyc_r'])} ({fmt(sb['lag1_bio_over_glyc_p'])})"
                    ),
                ),
                (
                    "Sample blocks",
                    RawTex(r"Block 200--250 samples (\% SS); female-sex $r$ ($p$)"),
                    RawTex(
                        rf"{sb['block_200_250_n_samples']} ({sb['block_200_250_ss_pct']:.1f}\%); "
                        f"{fmt(sb['block_200_250_sex_female_r'])} ({fmt(sb['block_200_250_sex_female_p'])})"
                    ),
                ),
                (
                    "1721 batch runs",
                    RawTex(r"$\mathrm{SNR} > 5$ counts (samples / participants); FWHM"),
                    RawTex(
                        f"{br['n_samples_snr_gt_5']}/{cc['n_samples']} / "
                        f"{br['n_participants_snr_gt_5']}/{cc['n_participants']}; "
                        rf"{br['fwhm_cm1']:.1f}~\si{{\per\centi\metre}}"
                    ),
                ),
                (
                    "1721 batch runs",
                    "Agreement ICC(A,1) (raw / residualized)",
                    f"{br['icc_a1_raw']:.3f} / {br['icc_a1_residualized']:.3f}",
                ),
                (
                    "1721 batch runs",
                    RawTex(r"Runs test $z$ ($p$): participant / sample"),
                    RawTex(
                        f"{fmt(br['participant_runs_z'])} ({fmt(br['participant_runs_p'])}) / "
                        f"{fmt(br['sample_runs_z'])} ({fmt(br['sample_runs_p'])})"
                    ),
                ),
                (
                    "1721 batch runs",
                    RawTex(r"Within-map spatial CV; $\rho$ vs.\ 851 / 1658"),
                    RawTex(
                        f"{fmt(br['spatial_cv'])}; {fmt(br['spatial_rho_vs_851'])} / {fmt(br['spatial_rho_vs_1658'])}"
                    ),
                ),
                (
                    "1721 batch runs",
                    "Contiguous sample-number run intervals",
                    ", ".join(f"{a}--{b}" for a, b in br["run_sid_intervals"]),
                ),
            ],
            "p{0.20\\textwidth}p{0.44\\textwidth}r",
        )
    )

    track1_tables.append(
        longtable(
            "Outer-fold physical decomposition of paired loadings against the 1721~\\si{\\per\\centi\\metre} batch artifact and glycerol dilution mode.",
            "tab:fold_decomposition",
            [
                "Fold",
                "$\\lambda$",
                "FP peak",
                "$|\\cos_{1721}|$",
                "$|\\cos_{\\mathrm{glyc}}|$",
                "FP $R^2$",
                "C--H peak",
                "$|\\cos_{\\mathrm{CH}}|$",
                "C--H $R^2$",
                "C--H/FP",
            ],
            [
                (
                    int(r["outer_fold"]),
                    r["lambda"],
                    int(round(r["fp_peak_cm1"])),
                    r["fp_abs_cos_1721"],
                    r["fp_abs_cos_closure"],
                    r["fp_r2_joint"],
                    int(round(r["ch_peak_cm1"])),
                    r["ch_abs_cos_closure"],
                    r["ch_r2_4mode"],
                    r["ch_to_fp_loading_ratio"],
                )
                for _, r in fold_dec.iterrows()
            ],
        )
    )

    subset_labels = {
        "all_21_bands": "All 21 windows",
        "10_gly_po4_plus_1721": RawTex(r"10 glycerol/phosphate + 1721~\si{\per\centi\metre}"),
        "10_gly_po4_only": "10 glycerol/phosphate windows",
        "1721_1d_only": RawTex(r"1721~\si{\per\centi\metre} window (1D)"),
        "6_bio_clean": "6 glycerol-silent windows",
    }
    track1_tables.append(
        longtable(
            "Band-subset discriminability and bidirectional top-1 retrieval across 88 paired participants (chance 0.011).",
            "tab:retrieval_decomposition",
            ["Window subset", "Windows", "Discrim.", "Top-1", "Chance", "Top-1 / chance"],
            [
                (
                    subset_labels[r.feature_subset],
                    int(r.n_features),
                    r.discriminability,
                    r.top1_retrieval,
                    r.chance_top1,
                    r.top1_over_chance,
                )
                for r in ret_dec.itertuples()
            ],
        )
    )

    rep_labels = {
        "locked_norm_1802": "Normalized (1,802)",
        "map_r_lab_qe_358": RawTex(r"Map $R_{\mathrm{lab,QE}}$ (358)"),
        "hotspot_weighted_r_lab_qe_358": RawTex(r"Hotspot wt.\ $R_{\mathrm{lab,QE}}$"),
        "spatial_diff_rejected_358": "Spatial diff. (358)",
        "map_r_lab_qe_no_1721_319": RawTex(r"Map $R_{\mathrm{lab,QE}}$, no 1721"),
    }
    stratum_labels = {
        "all_88": "All pairs",
        "fp_to_fp_35": RawTex(r"FP$\to$FP"),
        "ss_to_ss_52": RawTex(r"SS$\to$SS"),
        "clean_66": "Clean (no 1721)",
        "hibio_clean_28": "Hi-Bio clean",
        "hibio_residualized_38": "Hi-Bio resid.",
    }
    track1_tables.append(
        longtable(
            "Repeatability across pre-SNV glycerol subtraction, acquisition-mode strata, and 5$\\times$5 pixel hotspot weighting (88 paired participants).",
            "tab:repeatability_rescue",
            [
                "Representation",
                "Stratum",
                "$n_P$",
                "Ch.",
                "Discrim.",
                "$\\mathrm{tr}W/\\mathrm{tr}T$",
                "PC1 ICC",
                "PC1 \\si{\\per\\centi\\metre}",
                "1658 $>5$",
                "1299/1658 ICC",
            ],
            [
                (
                    rep_labels[r.representation],
                    stratum_labels[r.stratum],
                    int(r.n_pairs),
                    int(r.n_channels),
                    r.discriminability,
                    r.trW_over_trT,
                    r.pc1_icc_a1,
                    int(round(r.pc1_top_wn_cm1)),
                    f"{r.snr1658_gt5_pct:.1f}%" if np.isfinite(r.snr1658_gt5_pct) else "--",
                    r.ratio_1299_1658_icc,
                )
                for r in rep_res.itertuples()
            ],
            "p{0.23\\textwidth}lrrrrrrrr",
        )
    )

    dev_merged = dev_cal.merge(
        dev_scen,
        on=["scenario", "covariate_preset"],
        how="inner",
        validate="one_to_one",
    )
    assert len(dev_merged) == 7
    dev_meta = {
        "s18_glycerol_closure_pre_snv": ("S18", "Glycerol background (pre-SNV)"),
        "s18b_glycerol_pre_snv_subtracted": ("S18b", "Glycerol pre-SNV subtracted"),
        "s19_bimodal_acquisition_regime_omitted": ("S19", "Bimodal mode omitted"),
        "s19b_bimodal_acquisition_regime_modeled": ("S19b", "Bimodal mode adjusted"),
        "s20_nonmonotone_block_drift_consecutive_pairs": ("S20", "Block jump and lag-1 pairs"),
        "s21_intermittent_contiguous_batch_artifact": ("S21", "Contiguous batch runs (1721-like)"),
        "s21b_intermittent_batch_artifact_screened": ("S21b", "Batch runs screened"),
    }
    track1_tables.append(
        longtable(
            "Pre-analytical artifact simulation scenarios S18--S21 ($N=92$, $R=256$ repetitions, $B=250$ studentized bootstrap draws, compact spectral grid). Target P, simulation target $\\Delta_P$; P cover, primary interval coverage; P L, Wilson 95\\% lower bound; Detect P, primary detection rate; $\\Delta_P$, mean dataset-level MSE difference (covariates minus paired); Fail, dataset failure rate.",
            "tab:s18_s21_dev",
            [
                "ID",
                "Scenario",
                "Target P",
                "P cover",
                "P L",
                "Detect P",
                "$\\Delta_P$",
                "Spec.\\ ICC",
                "Recovery $R^2$",
                "Fail",
            ],
            [
                (
                    dev_meta[r.scenario][0],
                    dev_meta[r.scenario][1],
                    r.target_delta_mse,
                    r.unconditional_coverage,
                    r.wilson_95_lower,
                    r.detection_rate,
                    r.mean_delta_mse_paired,
                    r.mean_spectral_icc_a1,
                    r.mean_recovery_r2_ldl_factor,
                    r.dataset_failure_rate,
                )
                for r in dev_merged.itertuples()
            ],
            "lp{0.24\\textwidth}rrrrrrrr",
        )
    )

    track1_summary = {
        "review_date": "2026-12-25",
        "store_parity_ok": bool(sp["parity_ok"]),
        "store_parity_max_abs_diff": float(max(sp["max_abs_diff_fp_mean"], sp["max_abs_diff_ch_mean"])),
        "glycerol_fp_median_pct": float(gd["fp_empirical_median_pct"]),
        "glycerol_ch_median_pct": float(gd["ch_empirical_median_pct"]),
        "ss_over_fp_alpha_ratio": float(am["ss_over_fp_alpha_ratio"]),
        "batch_1721_participant_runs_p": float(br["participant_runs_p"]),
        "batch_1721_sample_runs_p": float(br["sample_runs_p"]),
        "batch_1721_icc_a1_raw": float(br["icc_a1_raw"]),
        "stage2_dev_n_scenarios": int(len(dev_merged)),
        "stage2_dev_n_repetitions": 256,
        "stage2_dev_n_bootstraps": 250,
        "stage2_dev_is_confirmatory": bool(dev_cal.gate_is_confirmatory.any()),
        "stage2_dev_max_dataset_failure_rate": float(dev_cal.dataset_failure_rate.max()),
        "track1_tables_generated": [
            "tab:glycerol_preanalytical",
            "tab:fold_decomposition",
            "tab:retrieval_decomposition",
            "tab:repeatability_rescue",
            "tab:s18_s21_dev",
        ],
    }
    return track1_tables, track1_summary


def upsert_track1_tables(supp_tex, track1_tables):
    """Update existing Track-1 tables in place or insert missing ones once before \\end{document}."""
    missing = []
    for table in track1_tables:
        label = "tab:" + re.search(r"\\label\{tab:([^}]+)\}", table).group(1)
        if re.search(rf"\\label\{{{re.escape(label)}\}}", supp_tex):
            supp_tex = replace_inline_table(supp_tex, label, table)
        else:
            missing.append(table)
    if missing:
        marker = "% TRACK1_GENERATED_TABLES"
        block = "\n\n".join(missing)
        if marker in supp_tex:
            supp_tex = supp_tex.replace(marker, f"{marker}\n{block}", 1)
        elif r"\end{document}" in supp_tex:
            supp_tex = supp_tex.replace(r"\end{document}", f"\n{marker}\n{block}\n\n\\end{{document}}", 1)
        else:
            raise ValueError("Could not find \\end{document} in supplementary.tex")
    return supp_tex


def main():
    from ml_paper.artifacts.build_figures import main as build_figures
    from src.analysis.io_utils import write_json_atomic, write_text_atomic

    INPUTS.clear()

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
        "Low LDL-C/triglyceride correlation",
        "High LDL-C/triglyceride correlation",
        "Map dropout",
        "Omit label trend",
        "High-dimensional technical variation",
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
            "Simulation scenario key.",
            "tab:scenario_key",
            ["ID", "Scenario"],
            [(ids[n], labels[n]) for n in cal.scenario],
            "lp{0.75\\textwidth}",
        )
    )
    tables.append(
        longtable(
            "Simulation coverage. P, primary; C, comparator; L, Wilson lower bound; met, L at least 0.925.",
            "tab:simulation_calibration",
            ["ID", "P cover", "P L", "P met", "C cover", "C L", "C met"],
            [
                (
                    ids[r.scenario],
                    r.unconditional_coverage,
                    r.wilson_95_lower,
                    "Yes" if r.passes_provisional_gate else "No",
                    r.unconditional_coverage_vs_comparator,
                    r.wilson_95_lower_vs_comparator,
                    "Yes" if r.passes_provisional_gate_vs_comparator else "No",
                )
                for r in cal.itertuples()
            ],
        )
    )
    tables.append(
        longtable(
            "Primary-contrast targets and interval diagnostics. Min. coverage is the minimum coverage across the target uncertainty range.",
            "tab:calibration_diagnostics",
            ["ID", "Target", "SE", "Bias", "Width", "Min. coverage", "Detect"],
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
            "Comparator targets and interval diagnostics; positive targets favor the paired model.",
            "tab:comparator_diagnostics",
            ["ID", "Target", "SE", "Bias", "Width", "Min. coverage", "Detect"],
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
            "Performance by simulation scenario and sample size. $\\Delta_P$ and $\\Delta_C$ are means over 1,000 repetitions of the dataset-level point estimates of the MSE difference (covariates minus paired, and selected comparator minus paired), not the simulation targets. Recovery is the $R^2$ for the known simulated factor.",
            "tab:synthetic_scenarios",
            ["ID", "$N$", "$\\Delta_P$", "$\\Delta_C$", r"Spec.\ ICC", "Recovery $R^2$"],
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
            "Detection rates on the simulated signal grid.",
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
        "strongest_comparator": "Selected comparator",
        "band_paired_ridge": "Band-paired",
    }
    primary = float_table(
        r"Held-out LDL-C prediction. Rel.\ red., relative MSE reduction versus covariates; Cal.\ int., calibration intercept.",
        "tab:primary_prediction",
        ["Procedure", "MSE", r"Rel.\ red.", "RMSE", "MAE", r"Cal.\ int.", "Slope"],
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
    main_tex_path = PAPER / "main.tex"
    if main_tex_path.is_file():
        main_tex = main_tex_path.read_text(encoding="utf-8")
        write_text_atomic(main_tex_path, replace_inline_table(main_tex, "tab:primary_prediction", primary))
    prefixes = [
        ("paired", "Paired"),
        ("fixed_band", "Bands"),
        ("pca", "PCA"),
        ("pls", "PLS"),
        ("strongest_comparator", "Selected"),
    ]
    tables.append(
        longtable(
            "Single-sample agreement and spectral scale per fold and procedure. Share, spectral-to-prediction variance ratio.",
            "tab:repeatability_plan",
            ["Fold", "Model", "$n_P$", "Full ICC", r"Spec.\ ICC", "SD($s$)", "Share", "RMSD"],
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
            "Discriminability and bidirectional retrieval per test fold (17 or 18 global candidates; local window of five label ranks).",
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
            "Principal angles (degrees) between fold subspaces; the maximum covers all shared dimensions.",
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
            "Selected paired settings and disagreement diagnostics per fold.",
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
            "Covariate and subset sensitivities. P, covariates minus paired; C, selected comparator minus paired; ranges, studentized bootstrap.",
            "tab:sensitivity_plan",
            ["Setting", "$N$", "$\\Delta_P$", "P low", "P high", "$\\Delta_C$"],
            [
                (
                    SETTING_NAMES[r.setting],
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
            "Participant-partition results; partition 42 is primary.",
            "tab:seeds",
            ["Partition", "MSE cov.", "MSE paired", "$\\Delta_P$", "$\\Delta_C$"],
            [
                (r.outer_seed, r.mse_covariate, r.mse_paired, r.delta_mse_paired, r.delta_vs_strongest_comparator)
                for r in seeds.itertuples()
            ],
        )
    )
    tables.append(
        longtable(
            "Prediction of secondary outcomes. Each outcome used separate inner model selection. RMSE is for the paired model.",
            "tab:secondary",
            ["Outcome", "MSE cov.", "MSE paired", r"Rel.\ red.", "RMSE", "$\\Delta_C$"],
            [
                (
                    ENDPOINT_NAMES[r.endpoint],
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
            "Adjusted associations of the LDL-C-trained spectral contribution with clinical measures.",
            "tab:anchors",
            ["Measure", "$r$", "$\\rho$", "Low", "High", "Sign stability", "Fold min", "Fold max"],
            [
                (
                    ENDPOINT_NAMES[r.anchor],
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
            "Agreement ANOVA mean squares and mean $A/B$ differences for full predictions (F) and spectral contributions (S).",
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
            "Inner-validation MSEs and the selected comparator per outer fold.",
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
            "Model errors in all sensitivity settings.",
            "tab:sensitivity_errors",
            ["Setting", "Cov.", "Paired", "Bands", "PCA", "PLS"],
            [
                (SETTING_NAMES[r.setting], r.mse_covariate, r.mse_paired, r.mse_fixed_band, r.mse_pca, r.mse_pls)
                for r in sens.itertuples()
            ],
            "p{0.36\\textwidth}rrrrr",
        )
    )
    track1_tables, track1_summary = build_track1_tables()
    supp_tex_path = PAPER / "supplementary.tex"
    if supp_tex_path.is_file():
        supp_tex = supp_tex_path.read_text(encoding="utf-8")
        for table in tables:
            label = "tab:" + re.search(r"\\label\{tab:([^}]+)\}", table).group(1)
            supp_tex = replace_inline_table(supp_tex, label, table)
        supp_tex = upsert_track1_tables(supp_tex, track1_tables)
        write_text_atomic(supp_tex_path, supp_tex)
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
        "track1_summary": track1_summary,
        "limits": [
            "No patient-level rows exported",
            "Run worktrees were dirty; saved provenance identifies commit and diff hash, not a reconstructed source checkout",
            "No raw-data rerun or independent assay verification",
            "Shared estimated simulation targets make Wilson interpretation approximate",
            "Clinical units remain source-assumed",
        ],
    }
    write_json_atomic(OUT / "results_audit.json", audit)
    build_figures()
    print(
        "Verified 7 model MSE/MAE summaries, 3 bootstrap intervals, and all merged simulation rows; wrote aggregate tables and single-panel PDF figures."
    )


if __name__ == "__main__":
    main()
