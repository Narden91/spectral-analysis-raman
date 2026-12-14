"""Compatibility re-exports for ``src.raman_bands``."""

from __future__ import annotations

from src.raman_bands import (
    RAMAN_BANDS,
    RamanBand,
    biochemical_class_map,
    configured_band_windows,
    region_feature_columns,
    validate_configured_bands,
)

__all__ = [
    "RAMAN_BANDS",
    "RamanBand",
    "biochemical_class_map",
    "configured_band_windows",
    "region_feature_columns",
    "validate_configured_bands",
]
