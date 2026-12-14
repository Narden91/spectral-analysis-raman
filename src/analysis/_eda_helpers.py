"""Shared helpers for single-range and whole-spectrum EDA runners."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import matplotlib
import matplotlib.figure

matplotlib.use("Agg")  # non-interactive backend for headless/batch runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.analysis.spectral_loader import load_subject_spectra
from src.io_utils import write_text_atomic

logger = logging.getLogger(__name__)


def _save_fig(fig: matplotlib.figure.Figure, name: str, out_dir: Path) -> None:
    path = out_dir / name
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.debug("Saved: %s", path)


def _log_phase(title: str) -> None:
    logger.info("\n  -- %s", title)


def _write_pca_pc1_dominance_report(
    output_dir: Path,
    *,
    model_name: str,
    model_type: str,
    pca_result: dict,
    n_items: int,
    item_label: str,
    preprocessing_context: str,
    score_plot: str,
    loading_plot: str,
    wavenumbers: np.ndarray | None = None,
) -> None:
    pc1_ratio = float(pca_result.get("pc1_variance_ratio", np.nan))
    if not np.isfinite(pc1_ratio) or pc1_ratio <= 0.8:
        return

    ev = np.asarray(pca_result.get("explained_variance_ratio", []), dtype=float)
    cum = np.asarray(pca_result.get("cumulative_variance", []), dtype=float)
    top_lines: list[str] = []
    if wavenumbers is not None and np.asarray(pca_result.get("loadings")).size:
        pc1_loadings = np.asarray(pca_result["loadings"][0], dtype=float)
        top_idx = np.argsort(np.abs(pc1_loadings))[-10:][::-1]
        top_lines = [
            f"- {float(wavenumbers[idx]):.1f} cm-1: loading {pc1_loadings[idx]:+.4f}"
            for idx in top_idx
        ]

    lines = [
        f"# {model_name} PC1 Dominance Report",
        "",
        f"- Model name: {model_name}",
        f"- Model type: {model_type}",
        f"- {item_label}: {n_items}",
        f"- PC1 variance: {pc1_ratio * 100:.1f}%",
        (
            f"- Cumulative variance (PC1-PC3): {float(cum[min(2, len(cum) - 1)]) * 100:.1f}%"
            if len(cum)
            else "- Cumulative variance (PC1-PC3): N/A"
        ),
        f"- Preprocessing context: {preprocessing_context}",
        f"- Score plot: {score_plot}",
        f"- Loading plot: {loading_plot}",
        "",
        "This is a QC finding. Dominant PC1 may reflect baseline/background structure, normalization effects, concentration differences, technical structure, subject structure, or true broad variance.",
        "",
    ]
    if len(ev):
        lines.extend(
            [
                "## Variance Table",
                "",
                "| PC | Explained variance | Cumulative variance |",
                "|---|---:|---:|",
            ]
        )
        for i in range(min(3, len(ev))):
            lines.append(f"| PC{i + 1} | {ev[i] * 100:.1f}% | {cum[i] * 100:.1f}% |")
        lines.append("")
    if top_lines:
        lines.extend(["## Top loading wavenumbers", "", *top_lines, ""])

    write_text_atomic(output_dir / "pc1_dominance_report.md", "\n".join(lines))


def _estimate_variance_decomposition(
    df_index: pd.DataFrame,
    spectral_range: str,
    groups: dict[str, np.ndarray],
    *,
    subject_spectra_loader: Callable[[pd.DataFrame, str, str], tuple[np.ndarray, np.ndarray]] = load_subject_spectra,
) -> tuple[float, float, float]:
    """ANOVA-style variance decomposition of canonical subject-level means."""
    all_mat = np.vstack(list(groups.values()))
    n_subjects = all_mat.shape[0]
    total_var = np.nanmean(np.nanvar(all_mat, axis=0, ddof=0))
    if not np.isfinite(total_var) or total_var == 0:
        return (np.nan, 0.0, 0.0)

    grand_mean = np.nanmean(all_mat, axis=0)
    inter_group_var = sum(
        v.shape[0] / n_subjects * np.nanmean((np.nanmean(v, axis=0) - grand_mean) ** 2)
        for v in groups.values()
    )
    inter_subject_var = total_var - inter_group_var

    if spectral_range == "both":
        logger.info(
            "Measurement noise not estimated for whole-spectra: area-level SNV already applied"
        )
        return (
            np.nan,
            float(max(inter_subject_var, 0.0) / total_var * 100),
            float(inter_group_var / total_var * 100),
        )

    noise_var = np.nan
    try:
        rng = np.random.default_rng(42)
        sample_sids = rng.choice(
            df_index["subject_id"].unique(),
            size=min(
                int(config.get("analysis", {}).get("noise_sample_subjects", 8)),
                df_index["subject_id"].nunique(),
            ),
            replace=False,
        )
        pix_vars: list[float] = []
        for sid in sample_sids:
            _, pixel_spectra = subject_spectra_loader(df_index, sid, spectral_range)
            if pixel_spectra.size == 0 or pixel_spectra.shape[0] < 2:
                continue
            pix_var = np.nanmean(np.nanvar(pixel_spectra, axis=0, ddof=1))
            if not np.isfinite(pix_var):
                continue
            pix_vars.append(float(pix_var / pixel_spectra.shape[0]))
        if pix_vars:
            raw_noise_var = float(np.mean(pix_vars))
            if not np.isfinite(raw_noise_var):
                raw_noise_var = np.nan
            if raw_noise_var > inter_subject_var:
                logger.warning(
                    "Estimated measurement noise variance (%.2e) exceeds inter-subject variance (%.2e). "
                    "Capping noise to inter-subject variance.",
                    raw_noise_var,
                    inter_subject_var,
                )
            noise_var = min(raw_noise_var, inter_subject_var)
    except (OSError, ValueError, KeyError) as exc:
        logger.warning("Technical/spatial sampling variance unavailable: %s", exc)

    bio_subject_var = max(inter_subject_var - noise_var, 0.0)
    return (
        float(noise_var / total_var * 100),
        float(bio_subject_var / total_var * 100),
        float(inter_group_var / total_var * 100),
    )
