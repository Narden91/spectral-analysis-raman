"""Export cohort-level spectral summaries and paired direction loadings for manuscript figures.

Only aggregates over participants are written (means, quartiles, standard deviations, tertile
means, fold loadings); no participant-level spectrum leaves this script. The loadings come from one
refit of the primary point evaluation, which is checked against the stored primary MSEs before
anything is written.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "Results_manuscript_ml" / "spectral_summaries"
STORED_ERRORS = ROOT / "Results_manuscript_ml" / "cohort_primary_point" / "comparator_errors_and_differences.csv"


def block_frame(block: str, wn: np.ndarray, sample: np.ndarray, part: np.ndarray, a_idx: np.ndarray,
                b_idx: np.ndarray, tertile: np.ndarray) -> pd.DataFrame:
    diff = sample[a_idx] - sample[b_idx]
    frame = pd.DataFrame({
        "block": block,
        "wavenumber_cm1": wn,
        "mean": part.mean(axis=0),
        "q25": np.quantile(part, 0.25, axis=0),
        "q75": np.quantile(part, 0.75, axis=0),
        "between_participant_sd": part.std(axis=0, ddof=1),
        # Within-participant SD of one sample, estimated from paired differences.
        "within_participant_sd": np.sqrt(np.mean(diff**2, axis=0) / 2.0),
        "mean_ab_difference": diff.mean(axis=0),
    })
    frame["sd_ratio"] = frame.between_participant_sd / frame.within_participant_sd
    for t in (1, 2, 3):
        frame[f"mean_tertile_{t}"] = part[tertile == t].mean(axis=0)
    frame["tertile_3_minus_1"] = frame.mean_tertile_3 - frame.mean_tertile_1
    return frame


def main() -> None:
    from manuscript_ml import load_manuscript_config
    from src.analysis.io_utils import write_csv_atomic, write_json_atomic
    from src.analysis.paired_lipid.cohort import load_paired_cohort_from_store
    from src.analysis.paired_lipid.nested_cv import evaluate_nested_cohort

    cfg, _ = load_manuscript_config()
    ds, _ = load_paired_cohort_from_store(ROOT / "data" / "clinical_master.csv", cfg=cfg)
    if (ds.n_participants, ds.n_samples) != (92, 180):
        raise ValueError(f"Unexpected cohort size {(ds.n_participants, ds.n_samples)}")

    # Participant spectra: equal-weight average of eligible samples.
    counts = ds.participant_sample_counts.astype(float)[:, None]
    part = {}
    for block, sample in (("1300", ds.sample_1300), ("2850", ds.sample_2850)):
        acc = np.zeros((ds.n_participants, sample.shape[1]))
        np.add.at(acc, ds.sample_participant_idx, sample)
        part[block] = acc / counts

    y = np.asarray(ds.outcomes[cfg.primary_endpoint], dtype=float)
    cuts = np.quantile(y, [1 / 3, 2 / 3])
    tertile = 1 + (y > cuts[0]).astype(int) + (y > cuts[1]).astype(int)
    a_idx, b_idx = ds.pair_sample_a_indices, ds.pair_sample_b_indices
    summary = pd.concat([
        block_frame("1300", ds.wavenumbers_1300, ds.sample_1300, part["1300"], a_idx, b_idx, tertile),
        block_frame("2850", ds.wavenumbers_2850, ds.sample_2850, part["2850"], a_idx, b_idx, tertile),
    ], ignore_index=True)

    res = evaluate_nested_cohort(ds, cfg=cfg)
    stored = pd.read_csv(STORED_ERRORS).set_index("comparison")["mse_model"]
    refit = {f"{m}_vs_covariate_ridge": v["mse_model"] for m, v in res["comparisons_vs_covariate_ridge"].items()}
    gaps = {k: abs(refit[k] - stored[k]) for k in refit if k in stored.index}
    if not gaps or max(gaps.values()) > 1e-9:
        raise ValueError(f"Refit does not reproduce stored MSEs: {gaps}")

    # First paired direction per fold (QR keeps v1's direction in column 0). Sign is set so that
    # the high-minus-low LDL-C tertile difference projects positively, making signs comparable.
    contrast = summary.tertile_3_minus_1.to_numpy()
    loadings = summary[["block", "wavenumber_cm1"]].copy()
    n_dirs = []
    for f, basis in enumerate(res["paired_subspace_bases"]):
        v = basis[:, 0] / np.linalg.norm(basis[:, 0])
        loadings[f"fold_{f}"] = v if float(v @ contrast) >= 0 else -v
        n_dirs.append(int(basis.shape[1]))

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv_atomic(OUT / "cohort_spectral_summary.csv", summary, index=False)
    write_csv_atomic(OUT / "paired_direction_loadings.csv", loadings, index=False)
    write_json_atomic(OUT / "spectral_summary_manifest.json", {
        "description": "Aggregate cohort spectral summaries and fold-wise first paired direction; no participant rows",
        "n_participants": int(ds.n_participants),
        "n_samples": int(ds.n_samples),
        "n_pairs": int(a_idx.size),
        "tertile_counts": {str(t): int(np.sum(tertile == t)) for t in (1, 2, 3)},
        "ldl_tertile_cutpoints": [float(c) for c in cuts],
        "retained_directions_per_fold": n_dirs,
        "max_abs_mse_gap_vs_stored": float(max(gaps.values())),
        "exporter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    print(json.dumps({"tertiles": [int(np.sum(tertile == t)) for t in (1, 2, 3)], "dirs": n_dirs,
                      "max_mse_gap": max(gaps.values())}))


if __name__ == "__main__":
    main()
