"""Tests for opt-in S18-S21b empirical-pathology synthetic cohorts and Stage-2 YAML config."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from manuscript_ml import load_manuscript_config
from src.analysis.paired_lipid.batched import (
    _check_fast_batch_eligibility,
    _get_dataset_gram_cache,
    _get_gpu_xp,
    _run_batched_multiplicity_draws,
)
from src.analysis.paired_lipid.calibration import _ldl_factor_recovery_r2, run_synthetic_scenario_suite
from src.analysis.paired_lipid.cohort import PairedLipidConfig
from src.analysis.paired_lipid.nested_cv import PreparedExternalTest, evaluate_nested_cohort
from src.analysis.paired_lipid.splits import make_nested_splits
from src.analysis.paired_lipid.synthetic import (
    LABEL_RANGE,
    generate_synthetic_cohort,
    generate_synthetic_external_test,
    generate_synthetic_external_test_arrays,
)


def _gpu_available() -> bool:
    return _get_gpu_xp() is not None


def _scenario_kwargs(raw_cfg: dict, name: str) -> dict:
    for spec in raw_cfg["simulation"]["scenarios"]:
        if spec["scenario"] == name:
            return {k: v for k, v in spec.items() if k not in ("scenario", "covariate_preset")}
    raise KeyError(f"Scenario {name!r} not found")


def test_stage2_yaml_loads_and_validates() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "config" / "manuscript_ml_stage2.yaml"
    cfg, raw = load_manuscript_config(cfg_path)
    assert isinstance(cfg, PairedLipidConfig)
    assert raw["calibration"]["n_test_participants"] == 25000
    assert raw["calibration"]["interval_method"] == "studentized_t"
    assert raw["simulation"]["n_participants_grid"] == [60, 92, 150]
    names = [s["scenario"] for s in raw["simulation"]["scenarios"]]
    assert names == [
        "s18_glycerol_closure_pre_snv",
        "s18b_glycerol_pre_snv_subtracted",
        "s19_bimodal_acquisition_regime_omitted",
        "s19b_bimodal_acquisition_regime_modeled",
        "s20_nonmonotone_block_drift_consecutive_pairs",
        "s21_intermittent_contiguous_batch_artifact",
        "s21b_intermittent_batch_artifact_screened",
    ]


def test_s01_and_s12_invariance_with_opt_in_defaults_off() -> None:
    explicit_defaults = {
        "additive_matrix_scale": 0.0,
        "apply_pre_snv_closure": False,
        "apply_pre_snv_subtraction": False,
        "bimodal_mode_scale": 0.0,
        "include_mode_covariate": False,
        "discrete_block_step": 0.0,
        "consecutive_pair_lag1": 0.0,
        "batch_artifact_fraction": 0.0,
        "batch_artifact_n_runs": 0,
        "screen_runs_artifacts": False,
    }
    s01_kw = {"n_participants": 92, "seed": 42, "compact_grid": True, "signal_strength": 0.85}
    s12_kw = {
        **s01_kw,
        "shared_prep_scale": 1.0,
        "n_nuisance_modes": 16,
        "nuisance_part_scale": 0.60,
        "nuisance_sample_scale": 1.50,
        "nuisance_decay": 0.88,
        "bio_loading_scale": 0.80,
        "bio_sample_noise": 0.20,
        "include_shoulder_in_bio": True,
    }
    for kw in (s01_kw, s12_kw):
        ds_a, tr_a = generate_synthetic_cohort(**kw)
        ds_b, tr_b = generate_synthetic_cohort(**kw, **explicit_defaults)
        assert np.max(np.abs(ds_a.sample_1300 - ds_b.sample_1300)) == 0.0
        assert np.max(np.abs(ds_a.sample_2850 - ds_b.sample_2850)) == 0.0
        assert np.max(np.abs(ds_a.outcomes["ldl_mmol_l"] - ds_b.outcomes["ldl_mmol_l"])) == 0.0
        assert np.max(np.abs(tr_a["z_bio"] - tr_b["z_bio"])) == 0.0

        ext_a = generate_synthetic_external_test_arrays(**kw)
        ext_b = generate_synthetic_external_test_arrays(**kw, **explicit_defaults)
        assert np.max(np.abs(ext_a[0] - ext_b[0])) == 0.0
        assert np.max(np.abs(ext_a[1] - ext_b[1])) == 0.0
        assert np.max(np.abs(ext_a[2] - ext_b[2])) == 0.0
        assert np.max(np.abs(ext_a[4] - ext_b[4])) == 0.0


def test_pathology_parameter_validation() -> None:
    with pytest.raises(ValueError, match="additive_matrix_scale"):
        generate_synthetic_cohort(n_participants=20, compact_grid=True, additive_matrix_scale=-1.0)
    with pytest.raises(ValueError, match="consecutive_pair_lag1"):
        generate_synthetic_cohort(n_participants=20, compact_grid=True, consecutive_pair_lag1=1.0)
    with pytest.raises(ValueError, match="batch_artifact_fraction"):
        generate_synthetic_cohort(n_participants=20, compact_grid=True, batch_artifact_fraction=1.2)
    with pytest.raises(ValueError, match="batch_artifact_n_runs"):
        generate_synthetic_cohort(n_participants=20, compact_grid=True, batch_artifact_n_runs=-2)


def test_s18_closure_collapse_and_s18b_subtraction_recovery() -> None:
    _, raw = load_manuscript_config("config/manuscript_ml_stage2.yaml")
    specs = [
        s
        for s in raw["simulation"]["scenarios"]
        if s["scenario"] in ("s18_glycerol_closure_pre_snv", "s18b_glycerol_pre_snv_subtracted")
    ]
    df = run_synthetic_scenario_suite(
        scenarios=specs,
        n_participants_grid=[92],
        n_repetitions=6,
        compact_grid=True,
        base_seed=1000,
        n_jobs=1,
    )
    row_18 = df.loc[df["scenario"] == "s18_glycerol_closure_pre_snv"].iloc[0]
    row_18b = df.loc[df["scenario"] == "s18b_glycerol_pre_snv_subtracted"].iloc[0]

    assert row_18["mean_delta_mse_paired"] <= 0.0
    assert row_18["mean_spectral_icc_a1"] > 0.75
    assert row_18b["mean_delta_mse_paired"] > 0.20
    assert row_18b["mean_recovery_r2_ldl_factor"] > row_18["mean_recovery_r2_ldl_factor"] + 0.25


def test_s19_mode_shift_and_s19b_streaming_recovery() -> None:
    _, raw = load_manuscript_config("config/manuscript_ml_stage2.yaml")
    specs = [
        s
        for s in raw["simulation"]["scenarios"]
        if s["scenario"] in ("s19_bimodal_acquisition_regime_omitted", "s19b_bimodal_acquisition_regime_modeled")
    ]
    df = run_synthetic_scenario_suite(
        scenarios=specs,
        n_participants_grid=[92],
        n_repetitions=6,
        compact_grid=True,
        base_seed=1000,
        n_jobs=1,
    )
    row_19 = df.loc[df["scenario"] == "s19_bimodal_acquisition_regime_omitted"].iloc[0]
    row_19b = df.loc[df["scenario"] == "s19b_bimodal_acquisition_regime_modeled"].iloc[0]

    assert row_19["mean_delta_mse_paired"] <= 0.05
    assert row_19b["mean_delta_mse_paired"] > row_19["mean_delta_mse_paired"] + 0.30
    assert row_19b["mean_recovery_r2_ldl_factor"] > row_19["mean_recovery_r2_ldl_factor"] + 0.30

    # Verify acquisition_mode metadata attachment and bit-exact streaming parity (no cohort-mean leakage).
    kw19b = _scenario_kwargs(raw, "s19b_bimodal_acquisition_regime_modeled")
    ds19b, _ = generate_synthetic_cohort(n_participants=92, seed=707, compact_grid=True, **kw19b)
    assert "acquisition_mode" in ds19b.covariate_frame.columns
    assert set(ds19b.covariate_frame["acquisition_mode"].unique()).issubset({"FP", "SS"})

    p_ref = PreparedExternalTest.from_dataset(ds19b, "ldl_mmol_l", preset="primary")
    p_str = generate_synthetic_external_test(
        n_participants=92, seed=707, compact_grid=True, endpoint="ldl_mmol_l", preset="primary", **kw19b
    )
    assert np.max(np.abs(p_ref.spec_1300 - p_str.spec_1300)) == 0.0
    assert np.max(np.abs(p_ref.spec_2850 - p_str.spec_2850)) == 0.0
    assert np.max(np.abs(p_ref.part_band_mat - p_str.part_band_mat)) == 0.0


def test_s20_block_jump_and_consecutive_lag1_drift() -> None:
    _, raw = load_manuscript_config("config/manuscript_ml_stage2.yaml")
    kw20 = _scenario_kwargs(raw, "s20_nonmonotone_block_drift_consecutive_pairs")
    ds20, _ = generate_synthetic_cohort(n_participants=92, seed=808, compact_grid=True, **kw20)

    # Early vs late block jump around 0.77 * LABEL_RANGE and positive lag-1 correlation along samples.
    early = ds20.sample_parsed_labels <= 0.77 * LABEL_RANGE
    late = ~early
    assert np.any(early) and np.any(late)
    ratio_851 = np.mean(ds20.sample_1300[:, np.argmin(np.abs(ds20.wavenumbers_1300 - 851.0))])
    assert np.isfinite(ratio_851)

    # Check consecutive-sample lag-1 correlation on an active biological channel (1657 cm^-1).
    ch_1657 = int(np.argmin(np.abs(ds20.wavenumbers_1300 - 1657.0)))
    s_vals = ds20.sample_1300[:, ch_1657]
    lag1_corr = float(np.corrcoef(s_vals[:-1], s_vals[1:])[0, 1])
    assert lag1_corr > 0.25

    res20 = evaluate_nested_cohort(ds20)
    delta20 = res20["comparisons_vs_covariate_ridge"]["paired_linear_ridge"]["delta_mse"]
    assert delta20 < 0.15


def test_s21_fold_principal_angle_split_and_s21b_matched_mask_recovery() -> None:
    _, raw = load_manuscript_config("config/manuscript_ml_stage2.yaml")
    kw21 = _scenario_kwargs(raw, "s21_intermittent_contiguous_batch_artifact")
    kw21b = _scenario_kwargs(raw, "s21b_intermittent_batch_artifact_screened")

    ds21, tr21 = generate_synthetic_cohort(n_participants=92, seed=1000, compact_grid=True, **kw21)
    res21 = evaluate_nested_cohort(ds21)
    max_angle = float(res21["subspace_angles"]["max_principal_angle_deg"].max())
    assert max_angle > 60.0
    r2_21 = _ldl_factor_recovery_r2(res21, tr21["z_bio"][:, 0])

    # S21b: matched channel masking between n=92 training ds and n=2000 test_ds, plus recovery.
    ds21b, tr21b = generate_synthetic_cohort(n_participants=92, seed=1000, compact_grid=True, **kw21b)
    test21b = generate_synthetic_external_test(
        n_participants=2000, seed=9006, compact_grid=True, endpoint="ldl_mmol_l", preset="primary", **kw21b
    )
    mask_train_1300 = np.all(ds21b.sample_1300 == 0.0, axis=0)
    mask_test_1300 = np.all(test21b.spec_1300 == 0.0, axis=0)
    mask_train_2850 = np.all(ds21b.sample_2850 == 0.0, axis=0)
    mask_test_2850 = np.all(test21b.spec_2850 == 0.0, axis=0)
    assert np.any(mask_train_1300)
    assert np.array_equal(mask_train_1300, mask_test_1300)
    assert np.array_equal(mask_train_2850, mask_test_2850)
    # 1721 cm^-1 channel must be masked in S21b.
    ch_1721 = int(np.argmin(np.abs(ds21b.wavenumbers_1300 - 1721.0)))
    assert bool(mask_train_1300[ch_1721])

    res21b = evaluate_nested_cohort(ds21b)
    r2_21b = _ldl_factor_recovery_r2(res21b, tr21b["z_bio"][:, 0])
    delta21b = res21b["comparisons_vs_covariate_ridge"]["paired_linear_ridge"]["delta_mse"]
    assert r2_21b > r2_21 + 0.30
    assert delta21b > 0.20


@pytest.mark.skipif(not _gpu_available(), reason="CuPy/CUDA unavailable")
@pytest.mark.parametrize(
    "scenario_name",
    ["s18_glycerol_closure_pre_snv", "s21_intermittent_contiguous_batch_artifact"],
)
def test_s18_and_s21_exact_fp64_cpu_gpu_parity(scenario_name: str) -> None:
    _, raw = load_manuscript_config("config/manuscript_ml_stage2.yaml")
    kw = _scenario_kwargs(raw, scenario_name)
    ds, _ = generate_synthetic_cohort(n_participants=92, seed=909, compact_grid=True, **kw)
    cfg = PairedLipidConfig()
    outer, inner = make_nested_splits(ds, cfg, cfg.primary_seed)
    rng = np.random.default_rng(42)
    M = np.vstack(
        [np.ones(ds.n_participants)]
        + [np.bincount(rng.integers(0, ds.n_participants, ds.n_participants), minlength=ds.n_participants).astype(float) for _ in range(4)]
    )
    gcache = _get_dataset_gram_cache(ds, cfg)
    assert _check_fast_batch_eligibility(ds, outer, inner, M, cfg, gcache).all()

    y = ds.outcomes[cfg.primary_endpoint]
    d_pair_cpu, d_comp_cpu = _run_batched_multiplicity_draws(ds, y, outer, inner, M, cfg, gcache, use_gpu=False)
    d_pair_gpu, d_comp_gpu = _run_batched_multiplicity_draws(ds, y, outer, inner, M, cfg, gcache, use_gpu=True)

    assert np.max(np.abs(d_pair_cpu - d_pair_gpu)) < 1e-12
    assert np.max(np.abs(d_comp_cpu - d_comp_gpu)) < 1e-12
