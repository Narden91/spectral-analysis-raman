"""Cohort-aware subject identifier disambiguation."""

from __future__ import annotations

import pandas as pd


def disambiguate_subject_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Split conflicting bare subject IDs into stable cohort-aware subject IDs."""
    if df.empty or "subject_id" not in df.columns:
        return df.copy()

    out = df.copy()
    out["subject_id"] = out["subject_id"].astype(str).str.strip()
    if "subject_id_raw" in out.columns:
        out["subject_id_raw"] = out["subject_id_raw"].astype(str).str.strip()
        return out

    out["subject_id_raw"] = out["subject_id"]

    gender_series = pd.Series("unknown", index=out.index, dtype="object")
    if "gender" in out.columns:
        gender_series = out["gender"].astype(str).str.strip().str.lower()
        gender_series = gender_series.replace({"": "unknown", "nan": "unknown"})

    if "is_control" not in out.columns:
        return out

    conflicting_ids: set[str] = set()
    probe = pd.DataFrame(
        {
            "subject_id_raw": out["subject_id_raw"].astype(str),
            "is_control": out["is_control"],
            "gender": gender_series,
        }
    )
    for subject_id_raw, subject_df in probe.groupby("subject_id_raw", sort=False):
        n_groups = subject_df["is_control"].dropna().astype(bool).nunique()
        n_sexes = subject_df["gender"].dropna().nunique()
        if n_groups > 1 or n_sexes > 1:
            conflicting_ids.add(str(subject_id_raw))

    if not conflicting_ids:
        return out

    condition_series = out["is_control"].map(
        lambda value: "control" if bool(value) else "disease" if pd.notna(value) else "unknown"
    )
    mask = out["subject_id_raw"].isin(conflicting_ids)
    out.loc[mask, "subject_id"] = (
        condition_series.loc[mask].astype(str)
        + "_"
        + gender_series.loc[mask].astype(str)
        + "_"
        + out.loc[mask, "subject_id_raw"].astype(str)
    )
    return out
