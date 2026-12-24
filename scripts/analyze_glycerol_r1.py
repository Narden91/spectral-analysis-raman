"""Glycerol background and biological signal in the unnormalized Raman spectra (revision R1).

Reads the preprocessed store and two laboratory reference scans, then writes
``glycerol_r1_results.json`` and two main-text figures. Every glycerol number in
the R1 manuscript, SI, and reply is taken from that JSON file.
"""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pybaselines import Baseline
from scipy import stats
from scipy.optimize import linear_sum_assignment, minimize
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.analysis import control_vs_disease_ml as ml
from src.data_preparation import loaders
from src.data_preparation.manifest import load_manifest

REPORT = ROOT / "spectra_manuscript" / "glycerol_analysis_report"
SEED = 42
FLOOR_SIZE = 15
FIT_BANDS = ((812, 870), (905, 938), (1042, 1075), (1104, 1122))
# Pure glycerol has no Raman peak in these ranges, so the template is set to zero there.
GLYCEROL_SILENT = ((1142, 1175), (1515, 1788))
RATIO_WINDOWS = {1657: (1640, 1675), 1301: (1290, 1325), 851: (836, 874), 1060: (1044, 1078)}
SILENT_SCORE_WINDOWS = ((1144, 1168), (1515, 1540), (1625, 1765))
SCORE_WINDOWS = ((1144, 1168), (1288, 1446), (1508, 1540), (1625, 1765))
# band -> (chord start, chord end, first and last averaged channel)
DETECTION = {
    1156: (1143, 1170, 1152, 1160),
    1525: (1508, 1542, 1521, 1529),
    1657: (1625, 1695, 1653, 1661),
    1744: (1722, 1768, 1740, 1748),
}
EMPTY_CENTERS = (1586, 1595, 1604, 1613, 1700, 1706, 1712, 1772)
# The 21 curated windows of Table S11; the last three belong to the C-H block.
CURATED_WINDOWS = (
    (773, 796), (812, 832), (836, 874), (900, 938), (965, 995), (1044, 1078), (1082, 1098),
    (1105, 1120), (1145, 1165), (1240, 1280), (1290, 1325), (1430, 1445), (1450, 1475),
    (1510, 1535), (1550, 1560), (1640, 1675), (1710, 1730), (1735, 1755),
    (2845, 2860), (2870, 2910), (2925, 2945),
)
# Ranges of the main-text Table 3.
ASSIGNED_RANGES = (
    (810, 900), (1000, 1010), (1058, 1100), (1120, 1137), (1145, 1165), (1230, 1285),
    (1290, 1325), (1415, 1488), (1508, 1540), (1550, 1560), (1620, 1690), (1725, 1765),
)
CH_WINDOWS = {2853: (2845, 2860), 2890: (2870, 2910), 2937: (2925, 2945)}


def in_bands(axis: np.ndarray, bands: tuple[tuple[int, int], ...]) -> np.ndarray:
    return np.any([(axis >= lo) & (axis <= hi) for lo, hi in bands], axis=0)


def window_mean(spectra: np.ndarray, axis: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return spectra[..., (axis >= lo) & (axis <= hi)].mean(axis=-1)


def local_height(spectra: np.ndarray, axis: np.ndarray, spec: tuple[int, int, int, int]) -> np.ndarray:
    """Mean height above the straight line joining the two chord ends (3-channel means)."""
    lo, hi, first, last = spec
    left, right = window_mean(spectra, axis, lo - 1, lo + 1), window_mean(spectra, axis, hi - 1, hi + 1)
    keep = (axis >= first) & (axis <= last)
    line = left[:, None] + (right - left)[:, None] * ((axis[keep] - lo) / (hi - lo))
    return (spectra[:, keep] - line).mean(axis=1)


def least_squares_scale(spectra: np.ndarray, template: np.ndarray, keep: np.ndarray) -> np.ndarray:
    return spectra[:, keep] @ template[keep] / (template[keep] @ template[keep])


def partial_spearman(value: np.ndarray, group: np.ndarray, covariates: list[np.ndarray], keep: np.ndarray) -> dict:
    keep = keep & np.all([np.isfinite(c) for c in covariates], axis=0)
    design = np.column_stack([np.ones(keep.sum()), *[stats.rankdata(c[keep]) for c in covariates]])

    def residual(x: np.ndarray) -> np.ndarray:
        ranks = stats.rankdata(x[keep])
        return ranks - design @ np.linalg.lstsq(design, ranks, rcond=None)[0]

    r = float(np.corrcoef(residual(value), residual(group))[0, 1])
    dof = int(keep.sum()) - 2 - len(covariates)
    p = float(2 * stats.t.sf(abs(r) * np.sqrt(dof / (1 - r**2)), dof))
    return {"r": r, "p": p, "n": int(keep.sum())}


def windows_below_q05(values: list[np.ndarray], group: np.ndarray, covariates: list[np.ndarray], keep: np.ndarray) -> dict:
    """Number of windows associated with stroke after Benjamini-Hochberg correction."""
    tests = [partial_spearman(v, group, covariates, keep) for v in values]
    q = stats.false_discovery_control([t["p"] for t in tests])
    return {"n_q_below_0.05": int((q < 0.05).sum()), "min_q": float(q.min()), "max_abs_r": max(abs(t["r"]) for t in tests), "n": tests[0]["n"]}


def residual_band(residual: np.ndarray, axis: np.ndarray, noise: np.ndarray, y: np.ndarray, lo: int, hi: int) -> dict[str, Any]:
    """Position, detection, and cohort direction of the strongest residual band in one Table 3 range."""
    near = (axis >= lo - 4) & (axis <= hi + 4)
    median = np.median(residual[y == 0], axis=0)[near]
    excess = median - np.interp(axis[near], [lo - 4, hi + 4], [median[0], median[-1]])
    position = int(axis[near][excess.argmax()])
    known = [spec for band, spec in DETECTION.items() if lo <= band <= hi]
    height = local_height(residual, axis, known[0] if known else (position - 14, position + 14, position - 4, position + 4))
    detected = height > 3 * noise
    test = contrast(height, y)
    return {
        "position": position, "control_percent": 100 * float(detected[y == 0].mean()), "stroke_percent": 100 * float(detected[y == 1].mean()),
        "auc_separation": test["auc_separation"], "lower_in_stroke": test["lower_in_stroke"], "p": test["p"],
    }


def assignment_status(empirical: dict[str, Any], laboratory: dict[str, Any]) -> str:
    """Descriptive label: one position with both templates, then detection in at least half of the controls with both."""
    if abs(empirical["position"] - laboratory["position"]) > 5:
        return "no"
    return "yes" if min(empirical["control_percent"], laboratory["control_percent"]) >= 50 else "weak"


def contrast(value: np.ndarray, y: np.ndarray, rng: np.random.Generator | None = None) -> dict[str, Any]:
    case, control = value[y == 1], value[y == 0]
    auc = roc_auc_score(y, value)
    out: dict[str, Any] = {
        "control_median": float(np.median(control)),
        "stroke_median": float(np.median(case)),
        "ratio": float(np.median(case) / np.median(control)),
        "p": float(stats.mannwhitneyu(case, control).pvalue),
        "auc_separation": float(max(auc, 1 - auc)),
        "lower_in_stroke": bool(auc < 0.5),
    }
    if rng is not None:
        ratios, aucs = [], []
        labels = np.r_[np.ones(len(case)), np.zeros(len(control))]
        for _ in range(2000):
            a, b = rng.choice(case, len(case)), rng.choice(control, len(control))
            ratios.append(np.median(a) / np.median(b))
            boot = roc_auc_score(labels, np.r_[a, b])
            aucs.append(1 - boot if auc < 0.5 else boot)
        out["ratio_ci95"] = np.percentile(ratios, [2.5, 97.5]).tolist()
        out["auc_ci95"] = np.percentile(aucs, [2.5, 97.5]).tolist()
    return out


def read_reference(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a WITec text export, skipping header lines and one corrupted row."""
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            x, value = map(float, line.split())
        except ValueError:
            continue
        rows.append((x, value))
    axis, counts = np.asarray(rows).T
    return axis, counts


def reference_glycerol(axis: np.ndarray, matched: bool = True) -> np.ndarray:
    """Baseline-corrected laboratory glycerol on the cohort grid, with the linear detector-response factor."""
    x, counts = read_reference(REPORT / "glycerine 10s_10_quarts.txt")
    keep = (x >= 720) & (x <= 1800)
    corrected = counts[keep] - Baseline(x[keep]).arpls(counts[keep], lam=1e5)[0]
    if not matched:
        return np.interp(axis, x[keep], corrected)
    spectrum = np.interp(axis, x[keep] + 4.2, corrected)
    response = 0.887 + (1.292 - 0.887) * (axis - 820) / (1466 - 820)
    return spectrum * response


def participant_medians(code: str, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    areas = loaders.load_area_summaries(None, code)
    axis = np.load(ROOT / "data" / "preprocessed" / f"wavenumbers_{code}.npy")
    spectra = np.array([np.median(areas["area_summary_bc"][areas["subject_ids"] == s], axis=0) for s in ids])
    return spectra, axis, areas


def salt_scan() -> dict[str, float]:
    """Local heights (counts) of the phosphate positions in the dry-salt scan, with the dark-region noise SD."""
    x, counts = read_reference(REPORT / "buffer 10s.txt")
    x, order = np.unique(x, return_index=True)
    grid = np.arange(900, 2001)
    scan = np.interp(grid, x, counts[order])
    positions = {"990": (970, 1010, 988, 992), "1078": (1050, 1100, 1075, 1081)}
    return {
        **{k: float(local_height(scan[None], grid, spec)[0]) for k, spec in positions.items()},
        "noise_sd_1800_2000": float(scan[grid >= 1800].std()),
    }


def matched_pairs(age: np.ndarray, sex: np.ndarray, y: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """1:1 exact-sex pairs with an age difference of at most five years; returns a participant mask."""
    cases, controls = np.flatnonzero(eligible & (y == 1)), np.flatnonzero(eligible & (y == 0))
    gap = np.abs(age[cases][:, None] - age[controls][None])
    cost = np.where((gap <= 5) & (sex[cases][:, None] == sex[controls][None]), gap, 1e4)
    rows, cols = linear_sum_assignment(cost)
    good = cost[rows, cols] < 1e4
    mask = np.zeros(len(y), dtype=bool)
    mask[cases[rows[good]]] = mask[controls[cols[good]]] = True
    return mask


def nested_cv(
    features: np.ndarray, y: np.ndarray, sex: np.ndarray, n_jobs: int, components: list[int] | None = None
) -> tuple[dict, np.ndarray]:
    """Primary PLS-DA protocol of the paper: 5x10 nested CV and a locked sex-stratified permutation test."""
    cfg = dict(ml._ml_cfg(ml._cfg()))
    if components is not None:
        cfg["pls_components_grid"] = components
    # Class-by-sex outer folds, as in the main pipeline; the default splitter balances class only.
    plan = ml._locked_joint_stratified_split_plan(
        y, sex, n_outer_splits=5, n_outer_repeats=int(cfg.get("n_outer_repeats", 10)), random_state=SEED
    )
    oof = ml._run_repeated_nested_cv("pls_da", features, y, ml_cfg=cfg, n_jobs=n_jobs, outer_split_plan=plan)
    metrics = ml._aggregate_repeat_metrics(oof)
    locked = ml._fixed_plan_balanced_accuracy("pls_da", features, y, ml_cfg=cfg, outer_cv=plan[0])
    p, draws = ml.run_permutation_test(
        "pls_da", features, y, observed_balanced_accuracy=locked, strata=sex, ml_cfg=cfg,
        n_jobs=n_jobs, random_state=SEED, outer_split_plan=plan[:1],
    )
    score = oof.groupby("subject_index")["y_score"].mean().to_numpy()
    summary = {
        "balanced_accuracy": metrics["balanced_accuracy_mean"], "roc_auc": metrics["roc_auc_mean"],
        "locked_balanced_accuracy": locked, "p_sex_stratified": float(p), "n_draws": len(draws),
        "n_features": features.shape[1],
    }
    return summary, score


def snv(spectra: np.ndarray) -> np.ndarray:
    return (spectra - spectra.mean(axis=1, keepdims=True)) / spectra.std(axis=1, keepdims=True)


def spatial_coupling(axis: np.ndarray) -> dict[str, float]:
    """Median within-area Spearman correlation between Table S11 window means."""
    data = loaders.load_file_index(None)  # validates the store identity before the pixel read
    del data
    store = ROOT / "data" / "preprocessed"
    qc = pd.read_parquet(store / "qc.parquet", columns=["spectral_range", "retained", "measurement_id", "pre_normalization_row"])
    qc = qc[(qc["spectral_range"].astype(str) == "1300") & qc["retained"]]
    pixels = np.load(store / "pre_normalization_1300.npy")
    means = {b: window_mean(pixels, axis, *w) for b, w in {**RATIO_WINDOWS, 1440: (1430, 1445)}.items()}
    out: dict[str, list[float]] = {"851_1060": [], "851_1657": [], "1440_1657": []}
    for _, group in qc.groupby("measurement_id"):
        rows = group["pre_normalization_row"].to_numpy()
        if len(rows) < 10:
            continue
        for key in out:
            a, b = map(int, key.split("_"))
            out[key].append(stats.spearmanr(means[a][rows], means[b][rows])[0])
    return {**{k: float(np.nanmedian(v)) for k, v in out.items()}, "n_areas": len(out["851_1060"])}


def drift_adjusted_ratio(log_ratio: np.ndarray, y: np.ndarray, number: np.ndarray, kernel: str | None) -> dict[str, Any]:
    """Stroke-to-control ratio from a REML fit with smooth covariance over sample number (none if ``kernel`` is None)."""
    design = np.column_stack([np.ones(len(y)), y])
    gap = np.abs(number[:, None] - number[None])
    correlation = {
        "exponential": lambda s: np.exp(-gap / s),
        "matern32": lambda s: (1 + np.sqrt(3) * gap / s) * np.exp(-np.sqrt(3) * gap / s),
        "squared_exponential": lambda s: np.exp(-0.5 * (gap / s) ** 2),
    }
    low, high = np.array([-6, -6, 0.7]), np.array([4, 4, 5.5])  # log noise, log drift variance, log length

    def fit(theta: np.ndarray) -> tuple[float, float, float, float]:
        theta = np.clip(theta, low, high)
        cov = np.exp(theta[0]) * np.eye(len(y))
        if kernel:
            cov = cov + np.exp(theta[1]) * correlation[kernel](np.exp(theta[2]))
        root = np.linalg.cholesky(cov)
        a, b = np.linalg.solve(root, design), np.linalg.solve(root, log_ratio)
        info = a.T @ a
        beta = np.linalg.solve(info, a.T @ b)
        loss = np.log(np.diag(root)).sum() + 0.5 * np.linalg.slogdet(info)[1] + 0.5 * ((b - a @ beta) ** 2).sum()
        return float(loss), float(beta[1]), float(np.sqrt(np.linalg.inv(info)[1, 1])), float(np.exp(theta[2]))

    start = np.log(log_ratio.var())
    runs = [minimize(lambda q: fit(q)[0], [start - 0.5, start - 0.5, s], method="Nelder-Mead", options={"maxiter": 2000}) for s in (2, 3.5, 5)]
    _, beta, se, length = fit(min(runs, key=lambda q: q.fun).x)
    return {"ratio": float(np.exp(beta)), "ci95": np.exp([beta - 1.96 * se, beta + 1.96 * se]).tolist(), "length": length if kernel else None}


def circular_shift_p(value: np.ndarray, y: np.ndarray, number: np.ndarray) -> float:
    """Share of rotations of the cohort sequence with a rank difference at least as large as observed."""
    order = np.argsort(number, kind="stable")
    ranks, labels = stats.rankdata(value[order]), y[order]
    shift = np.array([abs(ranks[np.roll(labels, k) == 1].mean() - ranks.mean()) for k in range(len(ranks))])
    return float((shift >= shift[0] - 1e-9).mean())


def sample_position(
    ids: np.ndarray, y: np.ndarray, ratio: np.ndarray, alpha: np.ndarray, height_1657: np.ndarray,
    curated: list[np.ndarray], spectra: np.ndarray, collected: np.ndarray,
) -> dict[str, Any]:
    """Check whether the cohort difference can be separated from the sample number (post hoc)."""
    meta = pd.read_parquet(ROOT / "data" / "preprocessed" / "measurements.parquet", columns=["subject_id", "slide_number"]).astype(str)
    meta["number"] = pd.to_numeric(meta["slide_number"].str.extract(r"(\d+)")[0])
    samples = meta.drop_duplicates(["subject_id", "number"])
    number = samples.groupby("subject_id")["number"].mean().reindex(ids).to_numpy(dtype=float)
    numbers = samples.groupby("subject_id")["number"].agg(["min", "max", "size"]).reindex(ids)
    pairs = numbers[numbers["size"] == 2]
    block = {
        "controls_1_43": (y == 0) & (number < 44), "stroke_44_191": (y == 1) & (number < 192),
        "controls_192_199": (y == 0) & (number >= 192), "stroke_200_250": (y == 1) & (number >= 192),
    }
    early, late, stroke = block["controls_1_43"], block["controls_192_199"], y == 1
    dated = ~np.isnat(collected)
    same_date = early & dated & np.isin(collected, collected[late & dated])
    log_ratio, kept = np.log(ratio), ~late
    ranks = stats.rankdata(ratio[stroke][np.argsort(number[stroke], kind="stable")])
    observed = float(np.corrcoef(ranks[1:], ranks[:-1])[0, 1])
    rng = np.random.default_rng(SEED)
    permuted = np.array([np.corrcoef(q[1:], q[:-1])[0, 1] for q in (rng.permutation(ranks) for _ in range(5000))])
    train = number < 192
    scaler = StandardScaler().fit(spectra[train])
    holdout = {}
    for k in (2, 3, 5):
        model = PLSRegression(k, scale=False).fit(scaler.transform(spectra[train]), y[train])
        holdout[str(k)] = float(roc_auc_score(y[~train], model.predict(scaler.transform(spectra[~train])).ravel()))

    def direction(value: np.ndarray, controls: np.ndarray) -> float:
        return np.sign(stats.mannwhitneyu(value[stroke], value[controls]).statistic - stroke.sum() * controls.sum() / 2)

    kernels = ("exponential", "matern32", "squared_exponential")
    return {
        "blocks": {
            name: {
                "n": int(m.sum()), "first": int(numbers["min"][m].min()), "last": int(numbers["max"][m].max()),
                "ratio_quartiles": np.percentile(ratio[m], [25, 50, 75]).tolist(),
                "alpha_median": float(np.median(alpha[m])), "height_1657_median": float(np.median(height_1657[m])),
            }
            for name, m in block.items()
        },
        "consecutive_pairs": [int((pairs["max"] - pairs["min"] == 1).sum()), len(pairs)],
        "control_number_vs_date": {"rho": float(stats.spearmanr(number[~stroke & dated], collected[~stroke & dated].astype("int64"))[0]), "n": int((~stroke & dated).sum())},
        "late_vs_same_date_controls": {
            "n": [int(late.sum()), int(same_date.sum())], "medians": [float(np.median(ratio[late])), float(np.median(ratio[same_date]))],
            "p": float(stats.mannwhitneyu(ratio[late], ratio[same_date]).pvalue),
        },
        "late_vs_early_alpha_p": float(stats.mannwhitneyu(alpha[late], alpha[early]).pvalue),
        "stroke_lag1": {"r": observed, "p": float((1 + (permuted >= observed).sum()) / (1 + len(permuted)))},
        "stroke_to_control_ratio": {
            group: {str(k): drift_adjusted_ratio(log_ratio[m], y[m], number[m], k) for k in (None, *kernels)}
            for group, m in (("all", np.ones(len(y), dtype=bool)), ("without_controls_192_199", kept))
        },
        "circular_shift_p": {
            "ratio": circular_shift_p(ratio, y, number), "ratio_without_controls_192_199": circular_shift_p(ratio[kept], y[kept], number[kept]),
            "windows_below_0.05": sum(circular_shift_p(v, y, number) < 0.05 for v in curated),
        },
        "windows_reversed_vs_late_controls": sum(bool(direction(v, late) != direction(v, early)) for v in curated),
        "holdout_from_192": {"n_train": int(train.sum()), "n_test_control": int((~train & ~stroke).sum()), "n_test_stroke": int((~train & stroke).sum()), "roc_auc_by_components": holdout},
    }


def analyze(n_jobs: int) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    rng = np.random.default_rng(SEED)
    subjects = pd.read_parquet(ROOT / "data" / "preprocessed" / "subjects.parquet")
    ids = subjects["subject_id"].astype(str).to_numpy()
    y = (~subjects["is_control"].to_numpy(dtype=bool)).astype(int)
    # The store drops ages for participants with discordant sex labels; the clinical master keeps them.
    master = pd.read_csv(ROOT / "data" / "clinical_master.csv", dtype={"spectral_subject_id": str})
    clinical = master[master["has_spectra"] == 1].set_index("spectral_subject_id").reindex(ids)
    age = pd.to_numeric(clinical["age_years"], errors="coerce").to_numpy(dtype=float)
    spectral_sex = subjects["gender"].astype(str).to_numpy(dtype=object).astype(str)
    clinical_sex = clinical["sex"].astype(str).to_numpy(dtype=object).astype(str)
    female = (clinical_sex == "female").astype(float)
    S, w, areas = participant_medians("1300", ids)
    C, wc, areas_ch = participant_medians("2850", ids)
    files = loaders.load_file_index(None).set_index("measurement_id")
    area_mode = files.loc[areas["measurement_ids"], "acquisition_mode"].astype(str).to_numpy(dtype=object).astype(str)
    mode = np.array([area_mode[areas["subject_ids"] == s][0] for s in ids])
    is_fp = (mode == "FP").astype(float)
    everyone = np.isfinite(age)

    window = {b: window_mean(S, w, *lohi) for b, lohi in RATIO_WINDOWS.items()}
    ratio = (window[1657] + window[1301]) / (window[851] + window[1060])
    floor = np.argsort(ratio)[:FLOOR_SIZE]
    silent = in_bands(w, GLYCEROL_SILENT)
    template = np.clip(np.median(S[floor], axis=0), 0, None)
    template[silent] = 0
    fit = in_bands(w, FIT_BANDS)
    alpha = least_squares_scale(S, template, fit)
    residual = S - alpha[:, None] * template
    share = 100 * alpha * template.sum() / np.clip(S, 0, None).sum(axis=1)
    noise = S[:, -20:].std(axis=1)

    reference = reference_glycerol(w)
    alpha_ref = least_squares_scale(S, reference, fit)
    residual_ref = S - alpha_ref[:, None] * reference

    share_ref = 100 * alpha_ref * reference.sum() / np.clip(S, 0, None).sum(axis=1)
    ranges = {}
    for lo, hi in ASSIGNED_RANGES:
        pair = [residual_band(r, w, noise, y, lo, hi) for r in (residual, residual_ref)]
        ranges[f"{lo}-{hi}"] = {"template": pair[0], "laboratory": pair[1], "resolved": assignment_status(*pair), "fit_channel_percent": 100 * float(fit[(w >= lo) & (w <= hi)].mean())}

    heights = {b: local_height(S, w, spec) for b, spec in DETECTION.items()}
    hits = np.array([h > 3 * noise for h in heights.values()])
    empty = {c: local_height(S, w, (c - 14, min(c + 14, 1787), c - 4, c + 4)) > 3 * noise for c in EMPTY_CENTERS}
    load = np.log1p(np.clip(heights[1657], 0, None))

    def covariate(name: str) -> np.ndarray:
        return pd.to_numeric(clinical[name], errors="coerce").to_numpy(dtype=float)

    smoking = clinical["smoking_status"].astype(str).to_numpy(dtype=object).astype(str)
    all_shared = [
        age, female, is_fp,
        *map(covariate, ("hypertension", "diabetes", "statin", "atrial_fibrillation", "coronary_artery_disease", "antiplatelet", "anticoagulant")),
        *[(smoking == level).astype(float) for level in ("former", "current")],
    ]
    adjusted = {
        "age_sex": [age, female],
        "age_sex_mode": [age, female, is_fp],
        "age_sex_mode_htn_dm_statin": [age, female, is_fp, *[pd.to_numeric(clinical[c], errors="coerce").to_numpy(dtype=float) for c in ("hypertension", "diabetes", "statin")]],
        "all_shared_covariates_mode": all_shared,
    }

    def adjust(value: np.ndarray) -> dict[str, dict]:
        return {name: partial_spearman(value, y, cov, everyone) for name, cov in adjusted.items()}

    concordant = everyone & (spectral_sex == clinical_sex)
    pairs = matched_pairs(age, clinical_sex, y, concordant)
    subset = {
        "mode_FP": mode == "FP", "mode_SS": mode == "SS",
        "women": spectral_sex == "female", "age_sex_matched": pairs,
    }

    glycerol_ch = np.clip(np.median(C[floor], axis=0), 0, None)
    active = (wc >= 2865) & (wc <= 2985)
    alpha_ch = least_squares_scale(C, glycerol_ch, active)
    for _ in range(60):  # asymmetric weights keep the template below the measured spectrum
        weight = np.where(C[:, active] < alpha_ch[:, None] * glycerol_ch[active], 0.95, 0.05)
        alpha_ch = (weight * C[:, active] * glycerol_ch[active]).sum(1) / (weight * glycerol_ch[active] ** 2).sum(1)
    residual_ch = C - alpha_ch[:, None] * glycerol_ch

    score_channels = in_bands(w, SCORE_WINDOWS)
    inputs = {
        "empirical_template": (snv(residual[:, score_channels]), None),
        "empirical_template_two_components": (snv(residual[:, score_channels]), [2]),
        "laboratory_template": (snv(residual_ref[:, score_channels]), None),
        "same_windows_unsubtracted": (snv(S[:, score_channels]), None),
        "glycerol_free_bands_unsubtracted": (snv(S[:, in_bands(w, SILENT_SCORE_WINDOWS)]), None),
    }
    models = {}
    for name, (features, components) in inputs.items():
        summary, score = nested_cv(features, y, spectral_sex, n_jobs, components)
        models[name] = {
            **summary,
            "score_age_sex": partial_spearman(score, y, [age, female], everyone),
            "score_age_sex_load_alpha": partial_spearman(score, y, [age, female, load, alpha], everyone),
        }
    normalized = np.array([np.median(areas["area_summary"][areas["subject_ids"] == s], axis=0) for s in ids])
    left, singular, _ = np.linalg.svd(normalized - normalized.mean(axis=0), full_matrices=False)
    normalized_ch = np.array([np.median(areas_ch["area_summary"][areas_ch["subject_ids"] == s], axis=0) for s in ids])
    curated = [window_mean(normalized if hi < 2000 else normalized_ch, w if hi < 2000 else wc, lo, hi) for lo, hi in CURATED_WINDOWS]
    all_participants = np.ones(len(y), dtype=bool)
    canonical = snv(S)
    canonical_alpha = least_squares_scale(canonical, template, fit)

    sample = files.loc[areas["measurement_ids"], "sample_id"].astype(str).to_numpy(dtype=object).astype(str)
    replicate: dict[str, list[float]] = {}
    for s in ids[y == 1]:
        for name in np.unique(sample[areas["subject_ids"] == s]):
            med = np.median(areas["area_summary_bc"][(areas["subject_ids"] == s) & (sample == name)], axis=0)[None]
            m = {b: window_mean(med, w, *lohi)[0] for b, lohi in RATIO_WINDOWS.items()}
            replicate.setdefault(s, []).append((m[1657] + m[1301]) / (m[851] + m[1060]))
    paired = np.array([v for v in replicate.values() if len(v) == 2])

    results = {
        "n": {"stroke": int(y.sum()), "control": int((y == 0).sum()), "floor_stroke": int(y[floor].sum()), "matched_pairs": int(pairs.sum() // 2)},
        "store_manifest_hash": load_manifest(ROOT / "data" / "preprocessed" / "manifest.json")["manifest_hash"],
        "glycerol_share_percent": {
            "quartiles": np.percentile(share, [25, 50, 75]).tolist(), "max": float(share.max()), "n_above_100": int((share > 100).sum()),
            "stroke_median": float(np.median(share[y == 1])), "control_median": float(np.median(share[y == 0])),
        },
        "glycerol_share_percent_laboratory": {
            "quartiles": np.percentile(share_ref, [25, 50, 75]).tolist(), "n_above_100": int((share_ref > 100).sum()),
            "stroke_median": float(np.median(share_ref[y == 1])), "control_median": float(np.median(share_ref[y == 0])),
        },
        "assigned_ranges": ranges,
        "template_vs_laboratory_r": float(np.corrcoef(template, reference)[0, 1]),
        "template_vs_uncorrected_laboratory_r": float(np.corrcoef(template, reference_glycerol(w, matched=False))[0, 1]),
        "alpha": {**contrast(alpha, y, rng), "adjusted": adjust(alpha)},
        "alpha_laboratory": contrast(alpha_ref, y),
        "alpha_after_snv": {"r_with_alpha": float(np.corrcoef(canonical_alpha, alpha)[0, 1]), "p": float(stats.mannwhitneyu(canonical_alpha[y == 1], canonical_alpha[y == 0]).pvalue)},
        "alpha_by_mode_median": {m: float(np.median(alpha[mode == m])) for m in ("FP", "SS")},
        "mode_counts": {m: {"stroke": int(((mode == m) & (y == 1)).sum()), "control": int(((mode == m) & (y == 0)).sum())} for m in ("FP", "SS")},
        "biological_to_glycerol_ratio": {
            **contrast(ratio, y, rng), "adjusted": adjust(ratio),
            "subsets": {k: {**contrast(ratio[m], y[m]), "n": int(m.sum())} for k, m in subset.items()},
            "replicate_spearman": float(stats.spearmanr(paired[:, 0], paired[:, 1])[0]), "n_replicate_pairs": len(paired),
        },
        # Conditioning on the ratio cannot show unchanged composition: it is built from four of these windows.
        "curated_windows_partial_spearman": {
            "unadjusted": windows_below_q05(curated, y, [], all_participants),
            "mode": windows_below_q05(curated, y, [is_fp], all_participants),
            "age_sex_mode": windows_below_q05(curated, y, [age, female, is_fp], everyone),
            "ratio": windows_below_q05(curated, y, [ratio], all_participants),
            "age_sex_mode_ratio": windows_below_q05(curated, y, [age, female, is_fp, ratio], everyone),
        },
        "fingerprint_pc1": {"variance_percent": float(100 * singular[0] ** 2 / (singular**2).sum()), "abs_spearman_with_ratio": float(abs(stats.spearmanr(left[:, 0], ratio)[0]))},
        "dry_salt_scan": salt_scan(),
        "detection_unsubtracted": {
            "bands": {str(b): {**contrast(heights[b], y), "control_percent": 100 * float(hits[k][y == 0].mean()), "stroke_percent": 100 * float(hits[k][y == 1].mean()), "adjusted": adjust(heights[b])} for k, b in enumerate(DETECTION)},
            "at_least_one": {"control": int(hits.any(0)[y == 0].sum()), "stroke": int(hits.any(0)[y == 1].sum())},
            "at_least_two": {"control": int((hits.sum(0) >= 2)[y == 0].sum()), "stroke": int((hits.sum(0) >= 2)[y == 1].sum())},
            "empty_window_percent": {str(c): 100 * float(v.mean()) for c, v in empty.items()},
            "any_empty_window": int(np.array(list(empty.values())).any(0).sum()),
            "laboratory_glycerol_height_relative_to_852": {str(b): float(local_height(reference[None], w, spec)[0] / reference[w == 852][0]) for b, spec in DETECTION.items()},
        },
        "residual_bands": {str(c): {"template": contrast(window_mean(residual, w, c - 2, c + 2), y), "laboratory": contrast(window_mean(residual_ref, w, c - 2, c + 2), y)} for c in (1156, 1266, 1299, 1438, 1527, 1658, 1742)},
        "ch_region": {
            "raw": {str(b): contrast(window_mean(C, wc, *lohi), y) for b, lohi in CH_WINDOWS.items()},
            "divided_by_ch_glycerol_scale": {str(b): contrast(window_mean(C, wc, *lohi) / alpha_ch, y) for b, lohi in CH_WINDOWS.items()},
            "residual_2851": contrast(window_mean(residual_ch, wc, 2849, 2853), y),
        },
        "window_plsda": models,
        "sample_position": sample_position(
            ids, y, ratio, alpha, heights[1657], curated, np.hstack([normalized, normalized_ch]),
            pd.to_datetime(clinical["blood_collection_date"], errors="coerce").to_numpy(dtype="datetime64[ns]"),
        ),
        "spatial_spearman": spatial_coupling(w),
    }
    return results, {"S": S, "w": w, "y": y, "template": template * np.median(alpha), "reference": reference * np.median(alpha_ref), "residual": residual, "residual_ref": residual_ref, "ratio": ratio, "subsets": np.array([np.ones(len(y), bool), subset["women"], pairs]), "hits": hits, "empty": np.array(list(empty.values()))}


def draw(d: dict[str, np.ndarray], results: dict[str, Any], path: Path) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    blue, orange, gray = "#0072B2", "#D55E00", "#555555"
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.2), layout="constrained")
    groups = ((0, blue, "Control"), (1, orange, "Stroke"))
    ax = axes[0, 0]
    for g, color, name in groups:
        ax.plot(d["w"], np.median(d["S"][d["y"] == g], axis=0), color=color, lw=1.1, label=name)
    ax.plot(d["w"], d["template"], color=gray, lw=1, ls="--", label="Glycerol template")
    ax.set(xlabel="Raman shift (cm$^{-1}$)", ylabel="Counts, not normalized", xlim=(734, 1788))
    ax.set_ylim(top=430)
    ax.legend(frameon=False, loc="upper center", ncol=3, columnspacing=1.0, handlelength=1.5)
    ax = axes[0, 1]
    keep = d["w"] >= 1500
    for g, color, _ in groups:
        low, mid, high = np.percentile(d["S"][d["y"] == g][:, keep], [25, 50, 75], axis=0)
        ax.fill_between(d["w"][keep], low, high, color=color, alpha=0.15, lw=0)
        ax.plot(d["w"][keep], mid, color=color, lw=1.1)
    ax.axhline(0, color=gray, lw=0.8, ls="--")
    for x in (1525, 1657, 1744):
        ax.annotate(str(x), (x, 0.93), xycoords=("data", "axes fraction"), ha="center", color="#222222")
    ax.set(xlabel="Raman shift (cm$^{-1}$)", ylabel="Counts, no subtraction", xlim=(1500, 1788))
    ax = axes[1, 0]
    det = results["detection_unsubtracted"]["bands"]
    x = np.arange(len(det))
    for g, color, _ in groups:
        ax.bar(x + (g - 0.5) * 0.38, [b["control_percent" if g == 0 else "stroke_percent"] for b in det.values()], 0.36, color=color)
        ax.bar(4 + (g - 0.5) * 0.38, 100 * d["hits"].any(0)[d["y"] == g].mean(), 0.36, color=color)
        ax.bar(5 + (g - 0.5) * 0.38, 100 * d["empty"][:, d["y"] == g].mean(), 0.36, color=color)
    ax.set_xticks(range(6), [*det, "Any\nband", "Peak-free\nwindows"])
    ax.set(ylabel="Participants above 3 SD (%)", ylim=(0, 100))
    ax = axes[1, 1]
    rng = np.random.default_rng(SEED)
    for k, member in enumerate(d["subsets"]):
        for g, color, _ in groups:
            v = d["ratio"][member & (d["y"] == g)]
            pos = k + (g - 0.5) * 0.4
            ax.scatter(pos + rng.uniform(-0.1, 0.1, len(v)), v, s=7, color=color, alpha=0.5, lw=0)
            ax.hlines(np.median(v), pos - 0.15, pos + 0.15, color="#111111", lw=1.6)
    ax.set_yscale("log")
    ax.set_xticks([0, 1, 2], ["All\nparticipants", "Women", "Age- and\nsex-matched"])
    ax.set(ylabel="Biological-to-glycerol ratio", xlim=(-0.5, 2.5))
    for letter, ax in zip("ABCD", axes.flat, strict=True):
        ax.set_title(letter, loc="left", fontweight="bold", fontsize=10)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def draw_supplement(d: dict[str, np.ndarray], path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(6.6, 6.2), layout="constrained", sharex=True)
    axes[0].plot(d["w"], d["template"], color="#111111", lw=1.1, label="Empirical template")
    axes[0].plot(d["w"], d["reference"], color="#CC79A7", lw=1.1, ls="--", label="Laboratory glycerol")
    for ax, key in zip(axes[1:], ("residual", "residual_ref"), strict=True):
        for g, color, name in ((0, "#0072B2", "Control"), (1, "#D55E00", "Stroke")):
            low, mid, high = np.percentile(d[key][d["y"] == g], [25, 50, 75], axis=0)
            ax.fill_between(d["w"], low, high, color=color, alpha=0.15, lw=0)
            ax.plot(d["w"], mid, color=color, lw=1.1, label=name)
        ax.axhline(0, color="#555555", lw=0.8, ls="--")
    titles = ("Glycerol spectra", "Residual, empirical template", "Residual, laboratory glycerol")
    for letter, title, ax in zip("ABC", titles, axes, strict=True):
        ax.set_title(f"{letter}  {title}", loc="left", fontweight="bold", fontsize=9)
        ax.set(ylabel="Counts", xlim=(734, 1788))
        ax.legend(frameon=False, loc="upper right")
    axes[-1].set_xlabel("Raman shift (cm$^{-1}$)")
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    results, arrays = analyze(args.n_jobs)
    (REPORT / "glycerol_r1_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    draw(arrays, results, ROOT / "spectra_manuscript" / "figures" / "glycerol_biological_signal.pdf")
    draw_supplement(arrays, ROOT / "spectra_manuscript" / "figures" / "glycerol_residuals.pdf")


if __name__ == "__main__":
    main()
