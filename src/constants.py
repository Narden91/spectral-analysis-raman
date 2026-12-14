from __future__ import annotations

import numpy as np

# Spectral-range codes used as store keys and file-name suffixes.
SPECTRAL_RANGES = ("1300", "2850")

CANONICAL_REGION_BOUNDS = {
    "fingerprint": (734.0, 1788.0),
    "ch_stretch": (2451.0, 3197.0),
}


def infer_concatenated_range_split_index(
    wavenumbers: np.ndarray,
    *,
    expected_ch_stretch_start: float | None = None,
) -> int:
    """Infer the boundary between concatenated fingerprint and CH-stretch ranges.

    Whole-spectrum mode concatenates the fingerprint and CH-stretch regions,
    creating one gap much larger than the within-range channel spacing.
    """
    axis = np.asarray(wavenumbers, dtype=float)
    if axis.ndim != 1 or axis.size < 3:
        raise ValueError("wavenumbers must be a 1D array with at least 3 values")
    if not np.all(np.diff(axis) > 0):
        raise ValueError("wavenumbers must be strictly increasing")

    gaps = np.diff(axis)
    max_gap_index = int(np.argmax(gaps))
    max_gap = float(gaps[max_gap_index])
    typical_gap = float(np.nanmedian(np.abs(gaps)))
    if not np.isfinite(typical_gap) or typical_gap <= 0:
        raise ValueError("Could not determine typical wavenumber spacing")
    if max_gap <= typical_gap * 5.0:
        raise ValueError("No concatenated spectral-range boundary detected")

    ch_start = (
        CANONICAL_REGION_BOUNDS["ch_stretch"][0]
        if expected_ch_stretch_start is None
        else float(expected_ch_stretch_start)
    )
    split_index = max_gap_index + 1
    if abs(float(axis[split_index]) - ch_start) >= 200.0:
        raise ValueError(
            "Detected concatenated spectral-range boundary is implausibly far from the "
            "expected CH-stretch start"
        )

    return split_index
