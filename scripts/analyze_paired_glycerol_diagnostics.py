"""Outcome-free paired glycerol and pre-analytical diagnostics for the stroke Raman cohort.

Reads strictly an allowlisted set of non-outcome linkage and demographic columns from
``data/clinical_master.csv`` alongside preprocessed spectral stores and saved Stage-1
summary tables, then writes aggregate-only JSON and CSV files to
``Results_manuscript_ml/glycerol_diagnostics/``.
"""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pybaselines import Baseline
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.io_utils import write_csv_atomic, write_json_atomic
from src.analysis.paired_lipid.cohort import parse_sample_label
from src.analysis.paired_lipid.metrics import compute_discriminability_and_retrieval, compute_icc_a1
from src.data_preparation import loaders
from src.metadata.clinical_master import IDENTITY_CONFLICT_FLAGS, MISSING_TOKENS
from src.raman_bands import RAMAN_BANDS

ALLOWED_CLINICAL_COLUMNS: tuple[str, ...] = (
    "participant_key",
    "cohort",
    "spectral_subject_id",
    "has_spectra",
    "spectral_link_status",
    "qc_flags",
    "age_years",
    "sex",
    "statin",
    "hypertension",
    "diabetes",
    "atrial_fibrillation",
    "coronary_artery_disease",
    "smoking_status",
    "antiplatelet",
    "anticoagulant",
)

FORBIDDEN_OUTCOME_COLUMNS: frozenset[str] = frozenset(
    {
        "ldl_mmol_l",
        "hdl_mmol_l",
        "triglycerides_mmol_l",
        "total_cholesterol_mmol_l",
        "plt_10e9_l",
        "moca_baseline",
        "moca_3m",
        "delta_moca",
        "rbans_total_3m",
        "mrs_prestroke",
        "mrs_discharge",
        "mrs_3m",
        "nihss_admission",
        "nihss_24h",
        "aspects",
        "death",
        "death_followup_days",
    }
)

_FORBIDDEN_OUTCOME_PREFIXES: tuple[str, ...] = (
    "ldl_",
    "hdl_",
    "triglycerides_",
    "total_cholesterol_",
    "plt_",
    "moca_",
    "rbans_",
    "mrs_",
    "nihss_",
    "death",
)

_FORBIDDEN_EXPORT_TOKENS: tuple[str, ...] = (
    "participant_id",
    "participant_key",
    "spectral_subject_id",
    "subject_id",
    "study_code",
    "redcap_record_id",
    "ldl_mmol_l",
    "hdl_mmol_l",
    "triglycerides_mmol_l",
    "total_cholesterol_mmol_l",
    "plt_10e9_l",
    "moca_",
    "rbans_",
    "mrs_",
    "nihss_",
    "aspects",
    "death",
)

FLOOR_SIZE = 15
FIT_BANDS = ((812, 870), (905, 938), (1042, 1075), (1104, 1122))
GLYCEROL_SILENT = ((1142, 1175), (1515, 1788))
RATIO_WINDOWS = {1657: (1640, 1675), 1301: (1290, 1325), 851: (836, 874), 1060: (1044, 1078)}
SCORE_WINDOWS = ((1144, 1168), (1288, 1446), (1508, 1540), (1625, 1765))
BAND_1721_CHORD = (1705, 1736, 1717, 1725)
BAND_1658_CHORD = (1625, 1695, 1653, 1661)
BAND_1299_CHORD = (1282, 1320, 1295, 1303)
BAND_1156_CHORD = (1143, 1170, 1152, 1160)
BAND_1527_CHORD = (1508, 1542, 1523, 1531)
BAND_1438_CHORD = (1422, 1458, 1434, 1442)
BAND_1742_CLEAN_CHORD = (1731, 1765, 1738, 1746)

GLY_PO4_BAND_NAMES: tuple[str, ...] = (
    "o_p_o_821",
    "tyrosine_851",
    "c_o_c_sugar_925",
    "beta_sheet_980",
    "c_o_c_n_1060",
    "lipid_cc_1089",
    "po2_cn_1112",
    "ch2_ch3_bend_1465",
    "ch2_asym_stretch_2890",
    "ch3_asym_stretch_2937",
)
BIO_CLEAN_BAND_NAMES: tuple[str, ...] = (
    "carotenoid_1156",
    "amide_iii_1258",
    "ch2_twist_1301",
    "ch2_ch3_scissor_1440",
    "carotenoid_1525",
    "amide_i_1657",
)


def _is_forbidden_column(col_name: str) -> bool:
    norm = str(col_name).strip().lower()
    if norm in FORBIDDEN_OUTCOME_COLUMNS:
        return True
    return any(norm.startswith(prefix) for prefix in _FORBIDDEN_OUTCOME_PREFIXES)


def validate_allowed_columns(columns: Sequence[str]) -> list[str]:
    """Validate that requested or loaded columns contain zero clinical outcome columns."""
    col_list = [str(c) for c in columns]
    forbidden_hits = [c for c in col_list if _is_forbidden_column(c)]
    if forbidden_hits:
        raise RuntimeError(f"Outcome column access blocked: {sorted(forbidden_hits)}")
    disallowed = sorted(set(col_list).difference(ALLOWED_CLINICAL_COLUMNS))
    if disallowed:
        raise RuntimeError(f"Non-allowlisted clinical column requested: {disallowed}")
    return col_list


def load_allowlisted_clinical_master(
    master_path: Path,
    *,
    usecols: Sequence[str] = ALLOWED_CLINICAL_COLUMNS,
) -> pd.DataFrame:
    """Load strictly non-outcome columns from ``clinical_master.csv`` and apply stroke eligibility."""
    validated_cols = validate_allowed_columns(usecols)
    header_cols = pd.read_csv(master_path, nrows=0, encoding="utf-8-sig").columns.tolist()
    missing_req = sorted({"participant_key", "cohort", "spectral_subject_id"}.difference(header_cols))
    if missing_req:
        raise ValueError(f"Clinical master missing required linkage columns: {missing_req}")
    present_cols = [c for c in validated_cols if c in header_cols]
    df = pd.read_csv(
        master_path,
        usecols=present_cols,
        na_values=list(MISSING_TOKENS),
        keep_default_na=True,
        encoding="utf-8-sig",
        dtype={
            "participant_key": "string",
            "cohort": "string",
            "spectral_subject_id": "string",
        },
    )
    validate_allowed_columns(df.columns.tolist())

    has_spec = df.get("has_spectra", pd.Series(0, index=df.index)).fillna(0).astype(int) == 1

    def _has_conflict(val: object) -> bool:
        if pd.isna(val):
            return False
        tokens = {tok.strip() for tok in str(val).split(";") if tok.strip()}
        return bool(tokens & IDENTITY_CONFLICT_FLAGS)

    conflict = df.get("qc_flags", pd.Series("none", index=df.index)).map(_has_conflict)
    link_matched = df.get("spectral_link_status", pd.Series("", index=df.index)).astype(str) == "matched"
    df = df.copy()
    df["identity_verified"] = has_spec & link_matched & (~conflict)
    eligible = df.loc[(df["cohort"].astype(str) == "stroke") & df["identity_verified"]].copy()
    eligible["spectral_subject_id"] = eligible["spectral_subject_id"].astype(str)
    return eligible.sort_values("spectral_subject_id", kind="mergesort").reset_index(drop=True)


def _in_bands(axis: np.ndarray, bands: tuple[tuple[int, int], ...]) -> np.ndarray:
    return np.any([(axis >= lo) & (axis <= hi) for lo, hi in bands], axis=0)


def _window_mean(spectra: np.ndarray, axis: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return spectra[..., (axis >= lo) & (axis <= hi)].mean(axis=-1)


def _local_height(spectra: np.ndarray, axis: np.ndarray, spec: tuple[int, int, int, int]) -> np.ndarray:
    lo, hi, first, last = spec
    left = _window_mean(spectra, axis, lo - 1, lo + 1)
    right = _window_mean(spectra, axis, hi - 1, hi + 1)
    keep = (axis >= first) & (axis <= last)
    line = left[:, None] + (right - left)[:, None] * ((axis[keep] - lo) / (hi - lo))
    return (spectra[:, keep] - line).mean(axis=1)


def _snv(spectra: np.ndarray) -> np.ndarray:
    std = np.maximum(spectra.std(axis=-1, keepdims=True), 1e-12)
    return (spectra - spectra.mean(axis=-1, keepdims=True)) / std


def _zcol(matrix: np.ndarray) -> np.ndarray:
    std = np.maximum(matrix.std(axis=0), 1e-12)
    return (matrix - matrix.mean(axis=0)) / std


def _read_reference_glycerol(ref_path: Path, axis: np.ndarray, *, matched: bool = True) -> np.ndarray:
    rows = []
    for line in ref_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            x_val, y_val = map(float, line.split())
            rows.append((x_val, y_val))
        except ValueError:
            continue
    xr, cr = np.asarray(rows, dtype=float).T
    keep = (xr >= 720.0) & (xr <= 1800.0)
    corrected = cr[keep] - Baseline(xr[keep]).arpls(cr[keep], lam=1e5)[0]
    if not matched:
        return np.interp(axis, xr[keep], corrected)
    shifted = np.interp(axis, xr[keep] + 4.2, corrected)
    response = 0.887 + (1.292 - 0.887) * (axis - 820.0) / (1466.0 - 820.0)
    return shifted * response


def _wald_wolfowitz_runs(binary_seq: np.ndarray) -> tuple[int, float, float, float]:
    b = np.asarray(binary_seq, dtype=bool)
    n1 = int(np.sum(b))
    n0 = int(np.sum(~b))
    n = n1 + n0
    if n < 2 or n1 == 0 or n0 == 0:
        return 1, float("nan"), float("nan"), float("nan")
    runs = 1 + int(np.sum(b[1:] != b[:-1]))
    mu = 1.0 + (2.0 * n1 * n0) / float(n)
    var = (2.0 * n1 * n0 * (2.0 * n1 * n0 - n)) / float(n * n * (n - 1))
    if var <= 0.0:
        return runs, mu, float("nan"), float("nan")
    z = (runs - mu) / math.sqrt(var)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return runs, float(mu), float(z), p


def _contiguous_run_intervals(labels_sorted: np.ndarray, flags_sorted: np.ndarray, min_len: int = 3) -> list[list[int]]:
    intervals: list[list[int]] = []
    flagged_vals = [int(round(v)) for v, f in zip(labels_sorted, flags_sorted) if bool(f) and np.isfinite(v)]
    if not flagged_vals:
        return intervals
    start = flagged_vals[0]
    prev = flagged_vals[0]
    count = 1
    for val in flagged_vals[1:]:
        if val <= prev + 1:
            if val > prev:
                count += 1
            prev = val
        else:
            if count >= min_len:
                intervals.append([start, prev])
            start = val
            prev = val
            count = 1
    if count >= min_len:
        intervals.append([start, prev])
    return intervals


def _residualize_against_design(target: np.ndarray, design: np.ndarray) -> np.ndarray:
    coef, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    return target - design @ coef


def _safe_pearsonr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 2 or np.ptp(x) <= 0.0 or np.ptp(y) <= 0.0:
        return float("nan"), float("nan")
    res = stats.pearsonr(x, y)
    return float(res.statistic), float(res.pvalue)


def _r2_linear(y: np.ndarray, X: np.ndarray) -> float:
    design = np.column_stack([np.ones(len(y), dtype=float), X])
    y_hat = design @ np.linalg.lstsq(design, y, rcond=None)[0]
    denom = float(np.sum((y - np.mean(y)) ** 2))
    if denom <= 1e-18:
        return float("nan")
    return float(1.0 - np.sum((y - y_hat) ** 2) / denom)


def _eval_repeatability_row(
    representation: str,
    stratum: str,
    Z_all: np.ndarray,
    pair_mask: np.ndarray,
    pair_a_idx: np.ndarray,
    pair_b_idx: np.ndarray,
    wavenumbers: np.ndarray | None,
    snr1658_gt5_pct: float,
    median_1658_snr: float,
    ratio_iccs: dict[str, float],
) -> dict[str, Any]:
    ia = pair_a_idx[pair_mask]
    ib = pair_b_idx[pair_mask]
    n_pairs = int(ia.size)
    Z = _zcol(Z_all)
    disc_res = compute_discriminability_and_retrieval(Z[ia], Z[ib])

    diff = Z[ia] - Z[ib]
    means = 0.5 * (Z[ia] + Z[ib])
    tr_w = 0.5 * float(np.mean(np.sum(diff * diff, axis=1)))
    tr_t = float(np.sum(np.var(means, axis=0, ddof=1)))
    tr_w_over_tr_t = tr_w / tr_t if tr_t > 1e-15 else float("nan")

    Z_pair = np.vstack([Z[ia], Z[ib]])
    _, _, vt = np.linalg.svd(Z_pair - Z_pair.mean(axis=0), full_matrices=False)
    pc1_scores = (Z_pair - Z_pair.mean(axis=0)) @ vt[0]
    pc1_icc = float(compute_icc_a1(pc1_scores[:n_pairs], pc1_scores[n_pairs:])["icc_a1"])
    pc1_top_wn = (
        float(wavenumbers[int(np.argmax(np.abs(vt[0])))])
        if wavenumbers is not None and len(wavenumbers) == Z.shape[1]
        else float("nan")
    )

    return {
        "representation": representation,
        "stratum": stratum,
        "n_pairs": n_pairs,
        "n_channels": int(Z.shape[1]),
        "discriminability": float(disc_res["discriminability"]),
        "trW_over_trT": float(tr_w_over_tr_t),
        "pc1_icc_a1": pc1_icc,
        "pc1_top_wn_cm1": pc1_top_wn,
        "snr1658_gt5_pct": float(snr1658_gt5_pct),
        "median_1658_snr": float(median_1658_snr),
        "ratio_1299_1658_icc": float(ratio_iccs["1299/1658"]),
        "ratio_1156_1527_1658_icc": float(ratio_iccs["(1156+1527)/1658"]),
        "ratio_1438_1658_icc": float(ratio_iccs["1438/1658"]),
        "ratio_1742_clean_1658_icc": float(ratio_iccs["1742_clean/1658"]),
    }


def _check_export_privacy(payload_text: str, filename: str) -> None:
    lowered = payload_text.lower()
    for tok in _FORBIDDEN_EXPORT_TOKENS:
        if tok in lowered:
            raise RuntimeError(f"Export safety check failed: token {tok!r} appeared in {filename}")


def run_diagnostics(
    *,
    clinical_master_path: Path,
    spectral_summaries_dir: Path,
    fold_settings_path: Path,
    reference_glycerol_path: Path,
    output_dir: Path,
    data_source: Any | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Compute all outcome-free diagnostics and optionally write aggregate outputs."""
    clin_df = load_allowlisted_clinical_master(clinical_master_path)

    file_index = loaders.load_file_index(data_source)
    if "is_control" in file_index.columns:
        file_index = file_index.loc[~file_index["is_control"].fillna(False).astype(bool)].copy()

    sum_1300 = loaders.load_area_summaries(data_source, "1300")
    sum_2850 = loaders.load_area_summaries(data_source, "2850")

    def _extract_wn(feature_names: np.ndarray) -> np.ndarray:
        return np.fromiter(
            (float(str(fn).rsplit("__", 1)[-1]) for fn in feature_names),
            dtype=float,
            count=len(feature_names),
        )

    w1 = _extract_wn(sum_1300["feature_names"])
    w2 = _extract_wn(sum_2850["feature_names"])

    m13_map = {str(m): i for i, m in enumerate(sum_1300["measurement_ids"])}
    m28_map = {str(m): i for i, m in enumerate(sum_2850["measurement_ids"])}
    raw_id_col = "subject_id_raw" if "subject_id_raw" in file_index.columns else "subject_id"

    within_sample_map_mixing = 0
    cross_block_mixing = 0
    participant_samples: dict[str, list[dict[str, Any]]] = {}

    grouped = file_index.groupby(
        [
            file_index[raw_id_col].astype(str).str.strip(),
            file_index["slide_number"].astype(str).str.strip(),
        ],
        sort=False,
    )
    for (pid, sid), grp in grouped:
        g13 = grp.loc[grp["spectral_range"].astype(str) == "1300"]
        g28 = grp.loc[grp["spectral_range"].astype(str) == "2850"]
        idx13 = [m13_map[str(m)] for m in g13["measurement_id"] if str(m) in m13_map]
        idx28 = [m28_map[str(m)] for m in g28["measurement_id"] if str(m) in m28_map]
        if len(idx13) < 2 or len(idx28) < 2:
            continue
        modes13 = set(g13.loc[g13["measurement_id"].astype(str).isin(m13_map), "acquisition_mode"].astype(str))
        modes28 = set(g28.loc[g28["measurement_id"].astype(str).isin(m28_map), "acquisition_mode"].astype(str))
        if len(modes13) > 1 or len(modes28) > 1:
            within_sample_map_mixing += 1
        if modes13 != modes28:
            cross_block_mixing += 1
        mode_val = sorted(modes13)[0]
        lbl = parse_sample_label(sid)
        mids13 = [str(sum_1300["measurement_ids"][i]) for i in idx13]
        participant_samples.setdefault(str(pid), []).append(
            {
                "sample_id": str(sid),
                "label_num": float(lbl),
                "mode": mode_val,
                "idx13": idx13,
                "idx28": idx28,
                "mids13": mids13,
                "norm13": np.median(sum_1300["area_summary"][idx13], axis=0),
                "norm28": np.median(sum_2850["area_summary"][idx28], axis=0),
                "bc13": np.median(sum_1300["area_summary_bc"][idx13], axis=0),
                "bc28": np.median(sum_2850["area_summary_bc"][idx28], axis=0),
            }
        )

    sample_rows: list[dict[str, Any]] = []
    part_records: list[dict[str, Any]] = []
    for _, row in clin_df.iterrows():
        pid = str(row["spectral_subject_id"])
        slist = sorted(
            participant_samples.get(pid, []),
            key=lambda r: (float("inf") if np.isnan(r["label_num"]) else r["label_num"], r["sample_id"]),
        )[:2]
        if not slist:
            continue
        p_idx = len(part_records)
        part_records.append(
            {
                "p_idx": p_idx,
                "sex": str(row.get("sex", "unknown")).strip().lower(),
                "slist": slist,
            }
        )
        for s_rec in slist:
            sample_rows.append({**s_rec, "p_idx": p_idx, "sex": str(row.get("sex", "unknown")).strip().lower()})

    n_participants = len(part_records)
    n_samples = len(sample_rows)
    n_paired = sum(1 for r in part_records if len(r["slist"]) == 2)
    n_single = sum(1 for r in part_records if len(r["slist"]) == 1)

    S13_norm = np.vstack([r["norm13"] for r in sample_rows])
    S28_norm = np.vstack([r["norm28"] for r in sample_rows])
    S13_bc = np.vstack([r["bc13"] for r in sample_rows])
    S28_bc = np.vstack([r["bc28"] for r in sample_rows])
    p_idx_arr = np.asarray([r["p_idx"] for r in sample_rows], dtype=int)
    sample_modes = np.asarray([r["mode"] for r in sample_rows], dtype=str)
    sample_lbls = np.asarray([r["label_num"] for r in sample_rows], dtype=float)
    sample_sex_f = np.asarray([1.0 if r["sex"] == "female" else 0.0 for r in sample_rows], dtype=float)

    # Store parity against cohort_spectral_summary.csv
    part13_norm = np.vstack([S13_norm[p_idx_arr == p].mean(axis=0) for p in range(n_participants)])
    part28_norm = np.vstack([S28_norm[p_idx_arr == p].mean(axis=0) for p in range(n_participants)])
    part13_bc = np.vstack([S13_bc[p_idx_arr == p].mean(axis=0) for p in range(n_participants)])
    part28_bc = np.vstack([S28_bc[p_idx_arr == p].mean(axis=0) for p in range(n_participants)])

    css_path = spectral_summaries_dir / "cohort_spectral_summary.csv"
    css_df = pd.read_csv(css_path)
    max_diff_fp = float(np.max(np.abs(part13_norm.mean(axis=0) - css_df.loc[css_df["block"] == 1300, "mean"].to_numpy())))
    max_diff_ch = float(np.max(np.abs(part28_norm.mean(axis=0) - css_df.loc[css_df["block"] == 2850, "mean"].to_numpy())))
    parity_ok = max(max_diff_fp, max_diff_ch) < 1e-12
    if not parity_ok:
        raise RuntimeError(f"Store parity check failed: fp={max_diff_fp}, ch={max_diff_ch}")

    # Retained 1300 pixels from qc.parquet
    source = loaders._source(data_source)
    qc_df = pd.read_parquet(
        source.source_path / "qc.parquet",
        columns=["measurement_id", "spectral_range", "retained", "pre_normalization_row"],
    )
    qc13 = qc_df.loc[(qc_df["spectral_range"].astype(str) == "1300") & qc_df["retained"].astype(bool)]
    n_retained_pixels_1300 = int(len(qc13))
    kept_mids13 = {m for r in sample_rows for m in r["mids13"]}
    n_retained_pixels_1300_stroke = int(qc13["measurement_id"].astype(str).isin(kept_mids13).sum())

    # Empirical cohort glycerol floor template across all store participants (no outcome access)
    subj_path = source.source_path / "subjects.parquet"
    if subj_path.exists():
        subj_ids_all = pd.read_parquet(subj_path, columns=["subject_id"])["subject_id"].astype(str).to_numpy()
    else:
        subj_ids_all = np.unique(sum_1300["subject_ids"].astype(str))
    P13_all = np.array([np.median(sum_1300["area_summary_bc"][sum_1300["subject_ids"] == sid], axis=0) for sid in subj_ids_all])
    P28_all = np.array([np.median(sum_2850["area_summary_bc"][sum_2850["subject_ids"] == sid], axis=0) for sid in subj_ids_all])
    win_all = {b: _window_mean(P13_all, w1, *lohi) for b, lohi in RATIO_WINDOWS.items()}
    ratio_all = (win_all[1657] + win_all[1301]) / (win_all[851] + win_all[1060])
    floor_idx = np.argsort(ratio_all)[: min(FLOOR_SIZE, len(ratio_all))]

    fit_mask = _in_bands(w1, FIT_BANDS)
    silent_mask = _in_bands(w1, GLYCEROL_SILENT)
    tpl_emp_fp = np.clip(np.median(P13_all[floor_idx], axis=0), 0.0, None)
    tpl_emp_fp[silent_mask] = 0.0
    tpl_emp_ch = np.clip(np.median(P28_all[floor_idx], axis=0), 0.0, None)
    tpl_lab_fp = _read_reference_glycerol(reference_glycerol_path, w1, matched=True)

    alpha_emp = (S13_bc[:, fit_mask] @ tpl_emp_fp[fit_mask]) / (tpl_emp_fp[fit_mask] @ tpl_emp_fp[fit_mask])
    alpha_lab = (S13_bc[:, fit_mask] @ tpl_lab_fp[fit_mask]) / (tpl_lab_fp[fit_mask] @ tpl_lab_fp[fit_mask])
    share_fp_emp = 100.0 * alpha_emp * float(tpl_emp_fp.sum()) / np.maximum(np.clip(S13_bc, 0.0, None).sum(axis=1), 1e-12)
    share_fp_lab = 100.0 * alpha_lab * float(tpl_lab_fp.sum()) / np.maximum(np.clip(S13_bc, 0.0, None).sum(axis=1), 1e-12)

    active_ch = (w2 >= 2865.0) & (w2 <= 2985.0)
    alpha_ch = (S28_bc[:, active_ch] @ tpl_emp_ch[active_ch]) / np.maximum(tpl_emp_ch[active_ch] @ tpl_emp_ch[active_ch], 1e-12)
    for _ in range(60):
        wt = np.where(S28_bc[:, active_ch] < alpha_ch[:, None] * tpl_emp_ch[active_ch], 0.95, 0.05)
        alpha_ch = (wt * S28_bc[:, active_ch] * tpl_emp_ch[active_ch]).sum(axis=1) / np.maximum(
            (wt * (tpl_emp_ch[active_ch] ** 2)).sum(axis=1), 1e-12
        )
    share_ch_emp = 100.0 * alpha_ch * float(tpl_emp_ch.sum()) / np.maximum(np.clip(S28_bc, 0.0, None).sum(axis=1), 1e-12)

    win_s = {b: _window_mean(S13_bc, w1, *lohi) for b, lohi in RATIO_WINDOWS.items()}
    bio_over_glyc = (win_s[1657] + win_s[1301]) / np.maximum(win_s[851] + win_s[1060], 1e-12)

    # Closure collapse
    part_ratio = np.asarray([bio_over_glyc[p_idx_arr == p].mean() for p in range(n_participants)], dtype=float)
    part_alpha = np.asarray([alpha_emp[p_idx_arr == p].mean() for p in range(n_participants)], dtype=float)
    u_fp, s_fp, _ = np.linalg.svd(part13_norm - part13_norm.mean(axis=0), full_matrices=False)
    fp_pc1_var_pct = float(100.0 * (s_fp[0] ** 2) / np.sum(s_fp**2))
    fp_pc1_abs_rho = float(abs(stats.spearmanr(u_fp[:, 0], part_ratio).statistic))

    X1_p = part13_norm - part13_norm.mean(axis=0)
    X2_p = part28_norm - part28_norm.mean(axis=0)
    e1_p = float(np.linalg.eigvalsh(X1_p @ X1_p.T)[-1])
    e2_p = float(np.linalg.eigvalsh(X2_p @ X2_p.T)[-1])
    Z_mfa_p = np.hstack([X1_p / math.sqrt(e1_p), X2_p / math.sqrt(e2_p)])
    u_mfa, s_mfa, _ = np.linalg.svd(Z_mfa_p, full_matrices=False)
    mfa_pc1_var_pct = float(100.0 * (s_mfa[0] ** 2) / np.sum(s_mfa**2))
    mfa_pc1_abs_rho_ratio = float(abs(stats.spearmanr(u_mfa[:, 0], part_ratio).statistic))
    mfa_pc1_abs_rho_alpha = float(abs(stats.spearmanr(u_mfa[:, 0], part_alpha).statistic))

    tri_idx = np.triu_indices(len(RAMAN_BANDS), k=1)
    band_raw_p = np.column_stack(
        [
            _window_mean(part13_bc if b.bounds[1] < 2000 else part28_bc, w1 if b.bounds[1] < 2000 else w2, *b.bounds)
            for b in RAMAN_BANDS.values()
        ]
    )
    band_snv_p = np.column_stack(
        [
            _window_mean(part13_norm if b.bounds[1] < 2000 else part28_norm, w1 if b.bounds[1] < 2000 else w2, *b.bounds)
            for b in RAMAN_BANDS.values()
        ]
    )
    neg_pairs_raw_pct = float(100.0 * np.mean(np.corrcoef(band_raw_p, rowvar=False)[tri_idx] < 0.0))
    neg_pairs_snv_pct = float(100.0 * np.mean(np.corrcoef(band_snv_p, rowvar=False)[tri_idx] < 0.0))

    # Pair indices & acquisition modes
    pair_a_list, pair_b_list, pair_modes = [], [], []
    offset = 0
    for rec in part_records:
        if len(rec["slist"]) == 2:
            pair_a_list.append(offset)
            pair_b_list.append(offset + 1)
            pair_modes.append(f"{rec['slist'][0]['mode']}->{rec['slist'][1]['mode']}")
        offset += len(rec["slist"])
    pair_a_idx = np.asarray(pair_a_list, dtype=int)
    pair_b_idx = np.asarray(pair_b_list, dtype=int)
    pair_mode_arr = np.asarray(pair_modes, dtype=str)

    n_ss_to_ss = int(np.sum(pair_mode_arr == "SS->SS"))
    n_fp_to_fp = int(np.sum(pair_mode_arr == "FP->FP"))
    n_mixed_pairs = int(len(pair_mode_arr) - n_ss_to_ss - n_fp_to_fp)
    fp_mask = sample_modes == "FP"
    ss_mask = sample_modes == "SS"
    fp_med_alpha = float(np.median(alpha_emp[fp_mask]))
    ss_med_alpha = float(np.median(alpha_emp[ss_mask]))

    # Sample blocks & consecutive pairs
    n_consec = int(np.sum(np.abs(sample_lbls[pair_b_idx] - sample_lbls[pair_a_idx]) == 1.0))
    part_lbls = np.asarray([np.mean([s["label_num"] for s in r["slist"]]) for r in part_records], dtype=float)
    part_sex_f = np.asarray([1.0 if r["sex"] == "female" else 0.0 for r in part_records], dtype=float)
    order_p = np.argsort(part_lbls, kind="stable")
    rk_ratio = stats.rankdata(part_ratio[order_p])
    rk_alpha = stats.rankdata(part_alpha[order_p])
    lag1_ratio_r, lag1_ratio_p = _safe_pearsonr(rk_ratio[1:], rk_ratio[:-1])
    lag1_alpha_r, lag1_alpha_p = _safe_pearsonr(rk_alpha[1:], rk_alpha[:-1])

    block200_s = sample_lbls >= 200.0
    block200_p = part_lbls >= 200.0
    b200_sex_r, b200_sex_p = _safe_pearsonr(block200_p.astype(float), part_sex_f)

    # 1721 cm^-1 contiguous-run batch artifact
    noise_1300 = S13_bc[:, -20:].std(axis=1)
    h1721 = _local_height(S13_bc, w1, BAND_1721_CHORD)
    snr1721 = h1721 / np.maximum(noise_1300, 1e-12)
    flag_1721_s = snr1721 > 5.0
    flag_1721_p = np.asarray([np.any(flag_1721_s[p_idx_arr == p]) for p in range(n_participants)], dtype=bool)
    order_s = np.argsort(sample_lbls, kind="stable")
    _, _, sample_runs_z, sample_runs_p = _wald_wolfowitz_runs(flag_1721_s[order_s])
    _, _, part_runs_z, part_runs_p = _wald_wolfowitz_runs(flag_1721_p[order_p])
    run_intervals = _contiguous_run_intervals(sample_lbls[order_s], flag_1721_s[order_s], min_len=3)

    diff_1721 = S13_bc[flag_1721_s].mean(axis=0) - S13_bc[~flag_1721_s].mean(axis=0)
    win17_mask = (w1 >= 1690.0) & (w1 <= 1760.0)
    pk_17_val = float(np.max(diff_1721[win17_mask]))
    above_half = w1[win17_mask][diff_1721[win17_mask] >= 0.5 * pk_17_val]
    fwhm_1721 = float(above_half[-1] - above_half[0]) if len(above_half) >= 2 else float("nan")

    icc_1721_raw = float(compute_icc_a1(h1721[pair_a_idx], h1721[pair_b_idx])["icc_a1"])
    design_s = np.column_stack(
        [
            np.ones(n_samples, dtype=float),
            alpha_emp,
            bio_over_glyc,
            (sample_modes == "SS").astype(float),
            block200_s.astype(float),
            sample_lbls,
        ]
    )
    h1721_res = _residualize_against_design(h1721, design_s)
    icc_1721_res = float(compute_icc_a1(h1721_res[pair_a_idx], h1721_res[pair_b_idx])["icc_a1"])

    # Spatial orthogonality inside 5x5 maps of flagged samples
    pix13 = np.load(source.source_path / "pre_normalization_1300.npy", mmap_mode="r")
    qc_by_mid = {str(mid): grp["pre_normalization_row"].to_numpy(dtype=int) for mid, grp in qc13.groupby("measurement_id")}
    flagged_mids = [m for i, r in enumerate(sample_rows) if flag_1721_s[i] for m in r["mids13"]]
    rhos_851, rhos_1658, cvs_1721 = [], [], []
    for mid in flagged_mids:
        rows_pix = qc_by_mid.get(mid)
        if rows_pix is None or len(rows_pix) < 5:
            continue
        sp = np.asarray(pix13[rows_pix], dtype=float)
        p17 = _local_height(sp, w1, BAND_1721_CHORD)
        p851 = _window_mean(sp, w1, *RATIO_WINDOWS[851])
        p1658 = _local_height(sp, w1, BAND_1658_CHORD)
        rhos_851.append(float(stats.spearmanr(p17, p851).statistic))
        rhos_1658.append(float(stats.spearmanr(p17, p1658).statistic))
        if float(np.mean(p17)) > 0.0:
            cvs_1721.append(float(np.std(p17, ddof=1) / np.mean(p17)))

    # Anonymous 1721 run profile (zero participant IDs!)
    run_profile_df = pd.DataFrame(
        {
            "sample_label_numeric": sample_lbls[order_s],
            "acquisition_mode": sample_modes[order_s],
            "h1721_snr": snr1721[order_s],
            "is_run_flagged": flag_1721_s[order_s].astype(bool),
        }
    )

    # 2. Five-fold loading decomposition
    fold_load_df = pd.read_csv(spectral_summaries_dir / "paired_direction_loadings.csv")
    fold_set_df = pd.read_csv(fold_settings_path).set_index("outer_fold")
    f13_df = fold_load_df.loc[fold_load_df["block"] == 1300]
    f28_df = fold_load_df.loc[fold_load_df["block"] == 2850]

    v_1721_fp = S13_norm[flag_1721_s].mean(axis=0) - S13_norm[~flag_1721_s].mean(axis=0)
    v_1721_fp /= np.linalg.norm(v_1721_fp)
    v_clo_fp = np.linalg.svd(S13_norm - S13_norm.mean(axis=0), full_matrices=False)[2][0]
    v_clo_ch = np.linalg.svd(S28_norm - S28_norm.mean(axis=0), full_matrices=False)[2][0]
    v_1721_ch = S28_norm[flag_1721_s].mean(axis=0) - S28_norm[~flag_1721_s].mean(axis=0)
    v_1721_ch /= np.maximum(np.linalg.norm(v_1721_ch), 1e-12)
    v_mode_ch = S28_norm[ss_mask].mean(axis=0) - S28_norm[fp_mask].mean(axis=0)
    v_mode_ch /= np.maximum(np.linalg.norm(v_mode_ch), 1e-12)
    v_sex_ch = S28_norm[sample_sex_f > 0.5].mean(axis=0) - S28_norm[sample_sex_f <= 0.5].mean(axis=0)
    v_sex_ch /= np.maximum(np.linalg.norm(v_sex_ch), 1e-12)

    X_fp_joint = np.column_stack([v_1721_fp, v_clo_fp])
    X_ch_4mode = np.column_stack([v_clo_ch, v_1721_ch, v_mode_ch, v_sex_ch])
    fold_rows = []
    for f in range(5):
        col = f"fold_{f}"
        f13 = f13_df[col].to_numpy(dtype=float)
        f28 = f28_df[col].to_numpy(dtype=float)
        fp_max = float(np.max(np.abs(f13)))
        ch_max = float(np.max(np.abs(f28)))
        fold_rows.append(
            {
                "outer_fold": int(f),
                "lambda": float(fold_set_df.loc[f, "paired_lambda"]),
                "fp_peak_cm1": float(w1[int(np.argmax(np.abs(f13)))]),
                "fp_abs_cos_1721": float(abs(np.dot(f13, v_1721_fp) / np.linalg.norm(f13))),
                "fp_abs_cos_closure": float(abs(np.dot(f13, v_clo_fp) / np.linalg.norm(f13))),
                "fp_r2_joint": _r2_linear(f13, X_fp_joint),
                "ch_peak_cm1": float(w2[int(np.argmax(np.abs(f28)))]),
                "ch_abs_cos_closure": float(abs(np.dot(f28, v_clo_ch) / np.linalg.norm(f28))),
                "ch_r2_4mode": _r2_linear(f28, X_ch_4mode),
                "fp_max_abs_loading": fp_max,
                "ch_max_abs_loading": ch_max,
                "ch_to_fp_loading_ratio": float(ch_max / max(fp_max, 1e-18)),
            }
        )
    fold_decomp_df = pd.DataFrame(fold_rows)

    # 3. Retrieval band decomposition
    all_band_names = list(RAMAN_BANDS.keys())
    band_idx_map = {n: i for i, n in enumerate(all_band_names)}
    band_mat_raw = np.column_stack(
        [
            _window_mean(S13_norm if b.bounds[1] < 2000 else S28_norm, w1 if b.bounds[1] < 2000 else w2, *b.bounds)
            for b in RAMAN_BANDS.values()
        ]
    )
    band_mat_std = _zcol(band_mat_raw)
    retrieval_subsets: list[tuple[str, tuple[str, ...]]] = [
        ("all_21_bands", tuple(all_band_names)),
        ("10_gly_po4_plus_1721", (*GLY_PO4_BAND_NAMES, "lipid_carbonyl_1721")),
        ("10_gly_po4_only", GLY_PO4_BAND_NAMES),
        ("1721_1d_only", ("lipid_carbonyl_1721",)),
        ("6_bio_clean", BIO_CLEAN_BAND_NAMES),
    ]
    retrieval_rows = []
    for sub_name, cols in retrieval_subsets:
        sel = [band_idx_map[c] for c in cols]
        d_res = compute_discriminability_and_retrieval(band_mat_std[pair_a_idx][:, sel], band_mat_std[pair_b_idx][:, sel])
        top1 = float(d_res["retrieval_top1"])
        chance = float(d_res["retrieval_chance"])
        retrieval_rows.append(
            {
                "feature_subset": sub_name,
                "n_features": len(sel),
                "discriminability": float(d_res["discriminability"]),
                "top1_retrieval": top1,
                "chance_top1": chance,
                "top1_over_chance": float(top1 / chance) if chance > 0 else float("nan"),
            }
        )
    retrieval_df = pd.DataFrame(retrieval_rows)

    # 4. Repeatability rescue & 5x5 pixel physics
    R_lab = S13_bc - alpha_lab[:, None] * tpl_lab_fp
    mask_358 = _in_bands(w1, SCORE_WINDOWS)
    mask_319 = mask_358 & ~((w1 >= 1702.0) & (w1 <= 1740.0))

    h1658_map = _local_height(R_lab, w1, BAND_1658_CHORD)
    snr1658_map = h1658_map / np.maximum(noise_1300, 1e-12)

    # Pixel-hotspot weighting & spatial differencing from pre_normalization_1300.npy
    hot_list, diff_list = [], []
    for rec in sample_rows:
        map_hot = []
        map_diff = []
        for mid in rec["mids13"]:
            rows_pix = qc_by_mid.get(mid)
            if rows_pix is None or len(rows_pix) == 0:
                continue
            sp = np.asarray(pix13[rows_pix], dtype=float)
            h16_pix = _local_height(sp, w1, BAND_1658_CHORD)
            w_hot = np.clip(h16_pix, 0.0, None)
            w_hot = w_hot / w_hot.sum() if float(w_hot.sum()) > 0.0 else np.full(len(sp), 1.0 / len(sp))
            map_hot.append(w_hot @ sp)

            order_pix = np.argsort(h16_pix, kind="stable")
            k25 = max(1, len(sp) // 4)
            bot = sp[order_pix[:k25]].mean(axis=0)
            top = sp[order_pix[-k25:]].mean(axis=0)
            beta_851 = float(np.dot(top[fit_mask], bot[fit_mask]) / max(np.dot(bot[fit_mask], bot[fit_mask]), 1e-12))
            map_diff.append(top - beta_851 * bot)
        hot_list.append(np.median(np.vstack(map_hot), axis=0))
        diff_list.append(np.median(np.vstack(map_diff), axis=0))

    S13_hot = np.vstack(hot_list)
    S13_sdiff = np.vstack(diff_list)
    alpha_hot = (S13_hot[:, fit_mask] @ tpl_lab_fp[fit_mask]) / (tpl_lab_fp[fit_mask] @ tpl_lab_fp[fit_mask])
    R_hot = S13_hot - alpha_hot[:, None] * tpl_lab_fp

    h1658_hot = _local_height(R_hot, w1, BAND_1658_CHORD)
    snr1658_hot = h1658_hot / np.maximum(S13_hot[:, -20:].std(axis=1), 1e-12)
    h1658_sdiff = _local_height(S13_sdiff, w1, BAND_1658_CHORD)
    snr1658_sdiff = h1658_sdiff / np.maximum(S13_sdiff[:, -20:].std(axis=1), 1e-12)

    # Ratios on R_lab
    h1299 = _local_height(R_lab, w1, BAND_1299_CHORD)
    h1156 = _local_height(R_lab, w1, BAND_1156_CHORD)
    h1527 = _local_height(R_lab, w1, BAND_1527_CHORD)
    h1438 = _local_height(R_lab, w1, BAND_1438_CHORD)
    h1742_clean = _local_height(R_lab, w1, BAND_1742_CLEAN_CHORD)

    denom_1658 = np.maximum(h1658_map, 1e-6)
    bio_ratios = {
        "1299/1658": h1299 / denom_1658,
        "(1156+1527)/1658": (h1156 + h1527) / denom_1658,
        "1438/1658": h1438 / denom_1658,
        "1742_clean/1658": h1742_clean / denom_1658,
    }

    def _ratio_iccs(mask: np.ndarray) -> dict[str, float]:
        ia = pair_a_idx[mask]
        ib = pair_b_idx[mask]
        return {k: float(compute_icc_a1(vals[ia], vals[ib])["icc_a1"]) for k, vals in bio_ratios.items()}

    all_88_mask = np.ones(n_paired, dtype=bool)
    fp_pair_mask = pair_mode_arr == "FP->FP"
    ss_pair_mask = pair_mode_arr == "SS->SS"
    clean_pair_mask = (~flag_1721_s[pair_a_idx]) & (~flag_1721_s[pair_b_idx])
    hibio_pair_mask = (h1658_map[pair_a_idx] >= 20.0) & (h1658_map[pair_b_idx] >= 20.0)
    hibio_clean_mask = clean_pair_mask & hibio_pair_mask

    Z_1802 = np.hstack([S13_norm, S28_norm])
    Z_358 = _snv(R_lab[:, mask_358])
    Z_319 = _snv(R_lab[:, mask_319])
    Z_319_res = _residualize_against_design(Z_319, np.column_stack([design_s, np.log1p(np.clip(h1658_map, 0.0, None))]))
    Z_hot_358 = _snv(R_hot[:, mask_358])
    Z_sdiff_358 = _snv(S13_sdiff[:, mask_358])

    wn_1802 = np.concatenate([w1, w2])
    wn_358 = w1[mask_358]
    wn_319 = w1[mask_319]

    def _snr_stats_for_mask(snr_arr: np.ndarray, p_mask: np.ndarray) -> tuple[float, float]:
        s_idx = np.concatenate([pair_a_idx[p_mask], pair_b_idx[p_mask]]) if p_mask.sum() < n_paired else np.arange(n_samples)
        return float(100.0 * np.mean(snr_arr[s_idx] > 5.0)), float(np.median(snr_arr[s_idx]))

    empty_ratios = {k: float("nan") for k in bio_ratios}
    rep_rows = []
    for st_name, st_mask in (("all_88", all_88_mask), ("fp_to_fp_35", fp_pair_mask), ("ss_to_ss_52", ss_pair_mask)):
        r_iccs = _ratio_iccs(st_mask)
        s_gt5, s_med = _snr_stats_for_mask(snr1658_map, st_mask)
        rep_rows.append(
            _eval_repeatability_row(
                "locked_norm_1802", st_name, Z_1802, st_mask, pair_a_idx, pair_b_idx, wn_1802, float("nan"), float("nan"), empty_ratios
            )
        )
        rep_rows.append(
            _eval_repeatability_row(
                "map_r_lab_qe_358", st_name, Z_358, st_mask, pair_a_idx, pair_b_idx, wn_358, s_gt5, s_med, r_iccs
            )
        )
        h_gt5, h_med = _snr_stats_for_mask(snr1658_hot, st_mask)
        rep_rows.append(
            _eval_repeatability_row(
                "hotspot_weighted_r_lab_qe_358", st_name, Z_hot_358, st_mask, pair_a_idx, pair_b_idx, wn_358, h_gt5, h_med, empty_ratios
            )
        )
        sd_gt5, sd_med = _snr_stats_for_mask(snr1658_sdiff, st_mask)
        rep_rows.append(
            _eval_repeatability_row(
                "spatial_diff_rejected_358", st_name, Z_sdiff_358, st_mask, pair_a_idx, pair_b_idx, wn_358, sd_gt5, sd_med, empty_ratios
            )
        )

    for st_name, st_mask, Z_mat in (
        ("all_88", all_88_mask, Z_319),
        ("clean_66", clean_pair_mask, Z_319),
        ("hibio_clean_28", hibio_clean_mask, Z_319),
        ("hibio_residualized_38", hibio_pair_mask, Z_319_res),
    ):
        s_gt5, s_med = _snr_stats_for_mask(snr1658_map, st_mask)
        rep_rows.append(
            _eval_repeatability_row(
                "map_r_lab_qe_no_1721_319", st_name, Z_mat, st_mask, pair_a_idx, pair_b_idx, wn_319, s_gt5, s_med, _ratio_iccs(st_mask)
            )
        )

    repeat_df = pd.DataFrame(rep_rows)

    summary_payload: dict[str, Any] = {
        "cohort_counts": {
            "n_participants": int(n_participants),
            "n_paired": int(n_paired),
            "n_single_sample": int(n_single),
            "n_samples": int(n_samples),
            "n_retained_pixels_1300": int(n_retained_pixels_1300),
            "n_retained_pixels_1300_stroke_eligible": int(n_retained_pixels_1300_stroke),
        },
        "store_parity": {
            "max_abs_diff_fp_mean": max_diff_fp,
            "max_abs_diff_ch_mean": max_diff_ch,
            "parity_ok": bool(parity_ok),
        },
        "glycerol_dominance": {
            "fp_empirical_median_pct": float(np.median(share_fp_emp)),
            "fp_empirical_iqr_pct": [float(x) for x in np.percentile(share_fp_emp, [25.0, 75.0])],
            "fp_lab_qe_median_pct": float(np.median(share_fp_lab)),
            "r_alpha_emp_vs_lab": float(np.corrcoef(alpha_emp, alpha_lab)[0, 1]),
            "ch_empirical_median_pct": float(np.median(share_ch_emp)),
            "ch_empirical_iqr_pct": [float(x) for x in np.percentile(share_ch_emp, [25.0, 75.0])],
            "n_samples_851_gt_1657": int(np.sum(win_s[851] > win_s[1657])),
            "n_samples_851_ge_50": int(np.sum(win_s[851] >= 50.0)),
        },
        "closure_collapse": {
            "fp_pc1_var_pct": fp_pc1_var_pct,
            "fp_pc1_abs_rho_bio_over_glyc": fp_pc1_abs_rho,
            "mfa_pc1_var_pct": mfa_pc1_var_pct,
            "mfa_pc1_abs_rho_bio_over_glyc": mfa_pc1_abs_rho_ratio,
            "mfa_pc1_abs_rho_alpha": mfa_pc1_abs_rho_alpha,
            "neg_pairs_raw_pct": neg_pairs_raw_pct,
            "neg_pairs_snv_pct": neg_pairs_snv_pct,
        },
        "acquisition_modes": {
            "n_fp_samples": int(np.sum(fp_mask)),
            "n_ss_samples": int(np.sum(ss_mask)),
            "n_ss_to_ss_pairs": n_ss_to_ss,
            "n_fp_to_fp_pairs": n_fp_to_fp,
            "n_mixed_pairs": n_mixed_pairs,
            "fp_median_alpha": fp_med_alpha,
            "ss_median_alpha": ss_med_alpha,
            "ss_over_fp_alpha_ratio": float(ss_med_alpha / max(fp_med_alpha, 1e-12)),
            "fp_median_i1657": float(np.median(win_s[1657][fp_mask])),
            "ss_median_i1657": float(np.median(win_s[1657][ss_mask])),
            "within_sample_map_mixing": int(within_sample_map_mixing),
            "cross_block_mixing": int(cross_block_mixing),
        },
        "sample_blocks": {
            "n_consecutive_pairs": n_consec,
            "n_total_pairs": int(n_paired),
            "lag1_bio_over_glyc_r": float(lag1_ratio_r),
            "lag1_bio_over_glyc_p": float(lag1_ratio_p),
            "lag1_alpha_r": float(lag1_alpha_r),
            "lag1_alpha_p": float(lag1_alpha_p),
            "block_200_250_n_samples": int(np.sum(block200_s)),
            "block_200_250_ss_pct": float(100.0 * np.mean(sample_modes[block200_s] == "SS")) if np.any(block200_s) else 0.0,
            "block_200_250_sex_female_r": float(b200_sex_r),
            "block_200_250_sex_female_p": float(b200_sex_p),
        },
        "batch_1721_runs": {
            "n_samples_snr_gt_5": int(np.sum(flag_1721_s)),
            "n_participants_snr_gt_5": int(np.sum(flag_1721_p)),
            "fwhm_cm1": fwhm_1721,
            "icc_a1_raw": icc_1721_raw,
            "icc_a1_residualized": icc_1721_res,
            "participant_runs_z": float(part_runs_z),
            "participant_runs_p": float(part_runs_p),
            "sample_runs_z": float(sample_runs_z),
            "sample_runs_p": float(sample_runs_p),
            "spatial_rho_vs_851": float(np.nanmedian(rhos_851)) if rhos_851 else float("nan"),
            "spatial_rho_vs_1658": float(np.nanmedian(rhos_1658)) if rhos_1658 else float("nan"),
            "spatial_cv": float(np.nanmedian(cvs_1721)) if cvs_1721 else float("nan"),
            "run_sid_intervals": run_intervals,
        },
    }

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        files_to_write: list[tuple[str, Any]] = [
            ("cohort_preanalytical_summary.json", summary_payload),
            ("batch_1721_run_profile.csv", run_profile_df),
            ("fold_loading_decomposition.csv", fold_decomp_df),
            ("retrieval_band_decomposition.csv", retrieval_df),
            ("repeatability_rescue_summary.csv", repeat_df),
        ]
        for fname, obj in files_to_write:
            out_path = output_dir / fname
            if fname.endswith(".json"):
                write_json_atomic(out_path, obj)
            else:
                write_csv_atomic(obj, out_path, index=False)
            _check_export_privacy(out_path.read_text(encoding="utf-8"), fname)

    return {
        "summary": summary_payload,
        "batch_1721_run_profile": run_profile_df,
        "fold_loading_decomposition": fold_decomp_df,
        "retrieval_band_decomposition": retrieval_df,
        "repeatability_rescue_summary": repeat_df,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "Results_manuscript_ml" / "glycerol_diagnostics",
    )
    parser.add_argument(
        "--clinical-master",
        type=Path,
        default=ROOT / "data" / "clinical_master.csv",
    )
    parser.add_argument(
        "--spectral-summaries-dir",
        type=Path,
        default=ROOT / "Results_manuscript_ml" / "spectral_summaries",
    )
    parser.add_argument(
        "--fold-settings",
        type=Path,
        default=ROOT / "Results_manuscript_ml" / "cohort_primary_bootstrap" / "fold_selected_settings.csv",
    )
    parser.add_argument(
        "--reference-glycerol",
        type=Path,
        default=ROOT / "spectra_manuscript" / "glycerol_analysis_report" / "glycerine 10s_10_quarts.txt",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    out = run_diagnostics(
        clinical_master_path=args.clinical_master,
        spectral_summaries_dir=args.spectral_summaries_dir,
        fold_settings_path=args.fold_settings,
        reference_glycerol_path=args.reference_glycerol,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
    )
    print(
        f"Outcome-free diagnostics complete: "
        f"N={out['summary']['cohort_counts']['n_participants']}, "
        f"samples={out['summary']['cohort_counts']['n_samples']}, "
        f"parity_ok={out['summary']['store_parity']['parity_ok']}"
    )


if __name__ == "__main__":
    main()
