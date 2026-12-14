"""Compatibility re-exports for ``src.io_utils``."""

from __future__ import annotations

from src.io_utils import (
    _atomic_temp_path,
    _replace_atomic,
    load_csv_or_empty,
    write_csv_atomic,
    write_json_atomic,
    write_npz_atomic,
    write_parquet_atomic,
    write_text_atomic,
)

__all__ = [
    "_atomic_temp_path",
    "_replace_atomic",
    "load_csv_or_empty",
    "write_csv_atomic",
    "write_json_atomic",
    "write_npz_atomic",
    "write_parquet_atomic",
    "write_text_atomic",
]
