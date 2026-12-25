"""Tests for outcome-free paired glycerol and pre-analytical diagnostics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.analyze_paired_glycerol_diagnostics import (
    ALLOWED_CLINICAL_COLUMNS,
    _check_export_privacy,
    _contiguous_run_intervals,
    _wald_wolfowitz_runs,
    load_allowlisted_clinical_master,
    run_diagnostics,
    validate_allowed_columns,
)


def _write_simulated_fixture(tmp_path: Path) -> dict[str, Path]:
    rng = np.random.default_rng(7)
    w1 = np.arange(734.0, 1789.0, 1.0)
    w2 = np.arange(2451.0, 3198.0, 1.0)

    store_dir = tmp_path / "preprocessed"
    store_dir.mkdir(parents=True, exist_ok=True)
    summaries_dir = tmp_path / "spectral_summaries"
    summaries_dir.mkdir(parents=True, exist_ok=True)
    out_dir = tmp_path / "out"

    # Reference glycerol file with an 851 and 1060 peak.
    ref_x = np.arange(700.0, 1820.0, 1.0)
    ref_y = 200.0 * np.exp(-0.5 * ((ref_x - 847.0) / 10.0) ** 2) + 80.0 * np.exp(-0.5 * ((ref_x - 1056.0) / 12.0) ** 2)
    ref_path = tmp_path / "glycerine_ref.txt"
    ref_path.write_text("\n".join(f"{x:.1f}\t{y:.4f}" for x, y in zip(ref_x, ref_y)), encoding="utf-8")

    # 8 stroke participants: 7 paired (14 samples), 1 single (1 sample) => 15 samples; 2 maps/sample/block.
    pids = [f"10{i}" for i in range(1, 9)]
    clin_rows = []
    for idx, pid in enumerate(pids):
        clin_rows.append(
            {
                "participant_key": f"stroke_{pid}",
                "cohort": "stroke",
                "spectral_subject_id": pid,
                "has_spectra": 1,
                "spectral_link_status": "matched",
                "qc_flags": "none",
                "age_years": 60.0 + idx,
                "sex": "female" if idx % 2 == 0 else "male",
                "statin": idx % 2,
                "hypertension": 1,
                "diabetes": 0,
                "atrial_fibrillation": 0,
                "coronary_artery_disease": 0,
                "smoking_status": "never",
                "antiplatelet": 0,
                "anticoagulant": 0,
                # Outcome columns present in CSV, strictly ignored by allowlisted reader.
                "ldl_mmol_l": 3.5 + 0.1 * idx,
                "hdl_mmol_l": 1.4,
                "triglycerides_mmol_l": 1.2,
                "plt_10e9_l": 220.0,
                "moca_baseline": 24,
            }
        )
    # Add 1 identity-flagged stroke record and 1 no-spectra record that must be excluded.
    clin_rows.append(
        {
            **clin_rows[0],
            "participant_key": "stroke_999",
            "spectral_subject_id": "999",
            "qc_flags": "SEX_FOLDER_CONFLICT",
        }
    )
    clin_rows.append(
        {
            **clin_rows[0],
            "participant_key": "stroke_998",
            "spectral_subject_id": "not_available",
            "has_spectra": 0,
            "spectral_link_status": "no_spectra",
        }
    )
    clin_path = tmp_path / "clinical_master.csv"
    pd.DataFrame(clin_rows).to_csv(clin_path, index=False)

    # Subjects parquet includes outcome columns to confirm diagnostics never load them.
    pd.DataFrame({"subject_id": pids, "moca_baseline": [20] * len(pids)}).to_parquet(
        store_dir / "subjects.parquet", index=False
    )

    gly_fp = np.exp(-0.5 * ((w1 - 851.0) / 10.0) ** 2) * 220.0 + np.exp(-0.5 * ((w1 - 1060.0) / 12.0) ** 2) * 80.0
    bio_fp = np.exp(-0.5 * ((w1 - 1658.0) / 12.0) ** 2) * 25.0 + np.exp(-0.5 * ((w1 - 1299.0) / 10.0) ** 2) * 15.0
    peak_1721 = np.exp(-0.5 * ((w1 - 1721.0) / 7.2) ** 2) * 45.0
    gly_ch = np.exp(-0.5 * ((w2 - 2890.0) / 20.0) ** 2) * 300.0

    meas_rows = []
    qc_rows = []
    pix13_list = []
    bc13_list, norm13_list, mids13, sids13 = [], [], [], []
    bc28_list, norm28_list, mids28, sids28 = [], [], [], []

    pix_counter = 0
    sample_counter = 50
    for idx, pid in enumerate(pids):
        n_s = 1 if idx == 7 else 2
        for s_k in range(n_s):
            sample_counter += 1
            mode = "SS" if sample_counter >= 60 else "FP"
            alpha = (1.3 if mode == "SS" else 0.6) + 0.05 * idx
            has_1721 = 60 <= sample_counter <= 64
            for m_idx in range(2):
                mid13 = f"{pid}__{sample_counter}__1300__{mode}__m{m_idx}"
                mid28 = f"{pid}__{sample_counter}__2850__{mode}__m{m_idx}"
                meas_rows.append(
                    {
                        "subject_id": pid,
                        "subject_id_raw": pid,
                        "slide_number": str(sample_counter),
                        "measurement_id": mid13,
                        "spectral_range": "1300",
                        "acquisition_mode": mode,
                        "is_control": False,
                    }
                )
                meas_rows.append(
                    {
                        "subject_id": pid,
                        "subject_id_raw": pid,
                        "slide_number": str(sample_counter),
                        "measurement_id": mid28,
                        "spectral_range": "2850",
                        "acquisition_mode": mode,
                        "is_control": False,
                    }
                )
                # 6 pixels per map for 5x5-like spatial stats
                map_pix = []
                for px in range(6):
                    hot = 0.5 + 0.25 * px
                    sp = alpha * gly_fp + hot * bio_fp + (peak_1721 if has_1721 else 0.0) + rng.normal(0.0, 1.0, len(w1))
                    pix13_list.append(sp)
                    map_pix.append(sp)
                    qc_rows.append(
                        {
                            "measurement_id": mid13,
                            "spectral_range": "1300",
                            "retained": True,
                            "pre_normalization_row": pix_counter,
                        }
                    )
                    pix_counter += 1
                med13 = np.median(np.vstack(map_pix), axis=0)
                bc13_list.append(med13)
                norm13_list.append((med13 - med13.mean()) / max(med13.std(), 1e-12))
                mids13.append(mid13)
                sids13.append(pid)

                med28 = alpha * gly_ch + 20.0 * np.exp(-0.5 * ((w2 - 2852.0) / 10.0) ** 2) + rng.normal(0.0, 1.0, len(w2))
                bc28_list.append(med28)
                area28 = float(np.trapezoid(np.abs(med28), w2))
                norm28_list.append(med28 / max(area28, 1e-12))
                mids28.append(mid28)
                sids28.append(pid)

    pd.DataFrame(meas_rows).to_parquet(store_dir / "measurements.parquet", index=False)
    pd.DataFrame(qc_rows).to_parquet(store_dir / "qc.parquet", index=False)
    np.save(store_dir / "pre_normalization_1300.npy", np.vstack(pix13_list))
    np.save(store_dir / "wavenumbers_1300.npy", w1)
    np.save(store_dir / "wavenumbers_2850.npy", w2)

    norm13_arr = np.vstack(norm13_list)
    norm28_arr = np.vstack(norm28_list)
    # Build participant mean curves matching export_spectral_summaries.py
    part13_means = []
    part28_means = []
    s13_ids = np.asarray(sids13, dtype=str)
    s28_ids = np.asarray(sids28, dtype=str)
    for pid in pids:
        # 2 maps per sample -> median per sample, then mean across samples == mean over samples when maps=2? No, take sample medians.
        p_idx13 = np.flatnonzero(s13_ids == pid)
        s_meds13 = [np.median(norm13_arr[p_idx13[k : k + 2]], axis=0) for k in range(0, len(p_idx13), 2)]
        part13_means.append(np.mean(s_meds13, axis=0))
        p_idx28 = np.flatnonzero(s28_ids == pid)
        s_meds28 = [np.median(norm28_arr[p_idx28[k : k + 2]], axis=0) for k in range(0, len(p_idx28), 2)]
        part28_means.append(np.mean(s_meds28, axis=0))

    css_df = pd.concat(
        [
            pd.DataFrame({"block": 1300, "wavenumber_cm1": w1, "mean": np.mean(part13_means, axis=0)}),
            pd.DataFrame({"block": 2850, "wavenumber_cm1": w2, "mean": np.mean(part28_means, axis=0)}),
        ],
        ignore_index=True,
    )
    css_path = summaries_dir / "cohort_spectral_summary.csv"
    css_df.to_csv(css_path, index=False)

    load_df = pd.DataFrame(
        {
            "block": np.concatenate([np.full(len(w1), 1300), np.full(len(w2), 2850)]),
            "wavenumber_cm1": np.concatenate([w1, w2]),
        }
    )
    for f in range(5):
        load_df[f"fold_{f}"] = np.concatenate(
            [
                (peak_1721 / 1e4) if f in (0, 1, 3) else (gly_fp / 1e5),
                gly_ch / 1e3,
            ]
        )
    load_df.to_csv(summaries_dir / "paired_direction_loadings.csv", index=False)

    fold_set_path = tmp_path / "fold_selected_settings.csv"
    pd.DataFrame(
        {"outer_fold": list(range(5)), "paired_lambda": [0.001, 0.001, 10.0, 0.1, 1.0]}
    ).to_csv(fold_set_path, index=False)

    return {
        "store_dir": store_dir,
        "clin_path": clin_path,
        "summaries_dir": summaries_dir,
        "fold_set_path": fold_set_path,
        "ref_path": ref_path,
        "out_dir": out_dir,
        "css_path": css_path,
        "meas_df": pd.DataFrame(meas_rows),
        "sum_1300": {
            "area_summary": norm13_arr,
            "area_summary_bc": np.vstack(bc13_list),
            "measurement_ids": np.asarray(mids13, dtype=str),
            "subject_ids": s13_ids,
            "feature_names": np.asarray([f"1300__{v:.1f}" for v in w1], dtype=str),
        },
        "sum_2850": {
            "area_summary": norm28_arr,
            "area_summary_bc": np.vstack(bc28_list),
            "measurement_ids": np.asarray(mids28, dtype=str),
            "subject_ids": s28_ids,
            "feature_names": np.asarray([f"2850__{v:.1f}" for v in w2], dtype=str),
        },
    }


@pytest.mark.parametrize(
    "bad_col",
    ["ldl_mmol_l", "hdl_mmol_l", "triglycerides_mmol_l", "plt_10e9_l", "moca_baseline", "aspects", "death", "extra_col"],
)
def test_allowlisted_clinical_master_blocks_outcomes(tmp_path: Path, bad_col: str) -> None:
    """Reject any forbidden outcome column or non-allowlisted column while filtering stroke identity."""
    with pytest.raises(RuntimeError):
        validate_allowed_columns([*ALLOWED_CLINICAL_COLUMNS, bad_col])

    fx = _write_simulated_fixture(tmp_path)
    with pytest.raises(RuntimeError):
        load_allowlisted_clinical_master(fx["clin_path"], usecols=["spectral_subject_id", bad_col])

    clin_df = load_allowlisted_clinical_master(fx["clin_path"])
    assert len(clin_df) == 8
    assert set(clin_df.columns).issubset(set(ALLOWED_CLINICAL_COLUMNS) | {"identity_verified"})


def test_run_diagnostics_simulated_store_and_privacy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify deterministic byte-identical outputs and strict absence of participant IDs or outcomes."""
    fx = _write_simulated_fixture(tmp_path)
    source = SimpleNamespace(source_name="preprocessed", source_path=fx["store_dir"], manifest_hash="test_hash")

    from src.data_preparation import loaders

    monkeypatch.setattr(loaders, "_source", lambda ds=None: source)
    monkeypatch.setattr(loaders, "load_file_index", lambda ds=None: fx["meas_df"])
    monkeypatch.setattr(
        loaders,
        "load_area_summaries",
        lambda ds, code: fx["sum_1300"] if str(code) == "1300" else fx["sum_2850"],
    )

    run_diagnostics(
        clinical_master_path=fx["clin_path"],
        spectral_summaries_dir=fx["summaries_dir"],
        fold_settings_path=fx["fold_set_path"],
        reference_glycerol_path=fx["ref_path"],
        output_dir=fx["out_dir"],
        data_source=source,
    )
    first_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(fx["out_dir"].iterdir())
    }

    run_diagnostics(
        clinical_master_path=fx["clin_path"],
        spectral_summaries_dir=fx["summaries_dir"],
        fold_settings_path=fx["fold_set_path"],
        reference_glycerol_path=fx["ref_path"],
        output_dir=fx["out_dir"],
        data_source=source,
    )
    second_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(fx["out_dir"].iterdir())
    }

    expected_files = {
        "cohort_preanalytical_summary.json",
        "batch_1721_run_profile.csv",
        "fold_loading_decomposition.csv",
        "retrieval_band_decomposition.csv",
        "repeatability_rescue_summary.csv",
    }
    assert set(first_hashes) == expected_files
    assert first_hashes == second_hashes

    summary = json.loads((fx["out_dir"] / "cohort_preanalytical_summary.json").read_text(encoding="utf-8"))
    assert summary["cohort_counts"]["n_participants"] == 8
    assert summary["cohort_counts"]["n_paired"] == 7
    assert summary["cohort_counts"]["n_single_sample"] == 1
    assert summary["cohort_counts"]["n_samples"] == 15
    assert summary["store_parity"]["parity_ok"] is True
    assert summary["batch_1721_runs"]["run_sid_intervals"] == [[60, 64]]

    run_prof = pd.read_csv(fx["out_dir"] / "batch_1721_run_profile.csv")
    assert list(run_prof.columns) == ["sample_label_numeric", "acquisition_mode", "h1721_snr", "is_run_flagged"]
    assert len(run_prof) == 15

    # Confirm zero participant IDs or outcome tokens appear in any exported file.
    for fname in expected_files:
        text = (fx["out_dir"] / fname).read_text(encoding="utf-8")
        _check_export_privacy(text, fname)
        for pid in ("stroke_101", "stroke_108", "101", "108"):
            assert f'"{pid}"' not in text

    with pytest.raises(RuntimeError):
        _check_export_privacy("participant_id,ldl_mmol_l", "leaked.csv")


def test_run_diagnostics_store_parity_guard_and_runs_math(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject summary mismatches above 1e-12 and verify exact Wald-Wolfowitz runs math."""
    clustered = np.array([False] * 10 + [True] * 5 + [False] * 10)
    runs, mu, z, p = _wald_wolfowitz_runs(clustered)
    assert runs == 3
    assert mu > 3.0
    assert z < -2.0
    assert p < 0.05
    assert _contiguous_run_intervals(np.arange(1, 26, dtype=float), clustered, min_len=3) == [[11, 15]]

    fx = _write_simulated_fixture(tmp_path)
    css = pd.read_csv(fx["css_path"])
    css.loc[0, "mean"] += 1e-6
    css.to_csv(fx["css_path"], index=False)

    source = SimpleNamespace(source_name="preprocessed", source_path=fx["store_dir"], manifest_hash="test_hash")
    from src.data_preparation import loaders

    monkeypatch.setattr(loaders, "_source", lambda ds=None: source)
    monkeypatch.setattr(loaders, "load_file_index", lambda ds=None: fx["meas_df"])
    monkeypatch.setattr(
        loaders,
        "load_area_summaries",
        lambda ds, code: fx["sum_1300"] if str(code) == "1300" else fx["sum_2850"],
    )

    with pytest.raises(RuntimeError, match="Store parity check failed"):
        run_diagnostics(
            clinical_master_path=fx["clin_path"],
            spectral_summaries_dir=fx["summaries_dir"],
            fold_settings_path=fx["fold_set_path"],
            reference_glycerol_path=fx["ref_path"],
            output_dir=fx["out_dir"],
            data_source=source,
            dry_run=True,
        )
