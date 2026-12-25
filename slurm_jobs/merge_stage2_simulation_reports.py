"""Merge per-scenario Stage-2 simulation reports after cluster runs finish.

Targets ``Results_manuscript_ml/validation_stage2/<scenario>/`` using
``config/manuscript_ml_stage2.yaml`` and writes merged CSVs, ``merge_manifest.json``,
and ``run_provenance_validation_stage2.json`` atomically via ``src.analysis.io_utils``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from slurm_jobs.check_job_inventory import load_scenarios  # noqa: E402
from src.analysis.io_utils import write_csv_atomic, write_json_atomic  # noqa: E402

DEFAULT_STAGE2_CONFIG = REPO_ROOT / "config" / "manuscript_ml_stage2.yaml"
DEFAULT_VALIDATION_ROOT = REPO_ROOT / "Results_manuscript_ml" / "validation_stage2"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "Results_manuscript_ml" / "validation_stage2_merged"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_scenario_csv(path: Path, scenario: str, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label} for {scenario}: {path}")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"Empty {label} for {scenario}: {path}")
    if "scenario" not in frame.columns:
        frame.insert(0, "scenario", scenario)
    else:
        observed = set(frame["scenario"].astype(str))
        if observed != {scenario}:
            raise ValueError(f"{path} scenario column is {sorted(observed)}, expected {{{scenario}}}")
    frame.insert(0, "source_dir", str(path.parent))
    return frame


def merge_stage2_simulation_reports(
    validation_root: Path = DEFAULT_VALIDATION_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    config_path: Path = DEFAULT_STAGE2_CONFIG,
    allow_partial: bool = False,
) -> dict[str, Path]:
    """Concatenate completed Stage-2 scenario outputs and write provenance atomically."""
    scenarios = load_scenarios(config_path)
    missing: list[str] = []
    calibration_frames: list[pd.DataFrame] = []
    suite_frames: list[pd.DataFrame] = []
    sources: list[dict[str, Any]] = []

    for scenario in scenarios:
        scenario_dir = validation_root / scenario
        calibration_path = scenario_dir / "simulation_calibration_report.csv"
        suite_path = scenario_dir / "simulation_scenarios_summary.csv"
        if not calibration_path.is_file() or not suite_path.is_file():
            missing.append(scenario)
            continue
        calibration_frames.append(_read_scenario_csv(calibration_path, scenario, "calibration report"))
        suite_frames.append(_read_scenario_csv(suite_path, scenario, "scenario suite"))
        prov_path = scenario_dir / "run_provenance_simulation_calibration.json"
        prov_summary: dict[str, Any] | None = None
        if prov_path.is_file():
            prov_raw = json.loads(prov_path.read_text(encoding="utf-8"))
            prov_summary = {
                "config_sha256": prov_raw.get("config_sha256"),
                "git_commit": prov_raw.get("git_commit"),
                "stage_settings": prov_raw.get("stage_settings"),
            }
        sources.append(
            {
                "scenario": scenario,
                "directory": str(scenario_dir),
                "calibration_sha256": _sha256_file(calibration_path),
                "suite_sha256": _sha256_file(suite_path),
                "provenance": str(prov_path) if prov_path.is_file() else "",
                "provenance_sha256": _sha256_file(prov_path) if prov_path.is_file() else "",
                "provenance_summary": prov_summary,
            }
        )

    if missing and not allow_partial:
        raise FileNotFoundError(
            "Refusing to merge a partial Stage-2 campaign. Missing scenarios: " + ", ".join(missing)
        )
    if not calibration_frames:
        raise FileNotFoundError(f"No completed Stage-2 scenario reports under {validation_root}")

    output_dir.mkdir(parents=True, exist_ok=True)
    calibration = pd.concat(calibration_frames, ignore_index=True)
    suite = pd.concat(suite_frames, ignore_index=True)

    calibration_out = write_csv_atomic(
        calibration,
        output_dir / "simulation_calibration_report.csv",
        index=False,
    )
    suite_out = write_csv_atomic(
        suite,
        output_dir / "simulation_scenarios_summary.csv",
        index=False,
    )

    manifest = {
        "config_path": str(config_path),
        "config_sha256": _sha256_file(config_path),
        "validation_root": str(validation_root),
        "n_scenarios_expected": len(scenarios),
        "n_scenarios_merged": len(sources),
        "missing_scenarios": missing,
        "allow_partial": bool(allow_partial),
        "sources": sources,
        "note": (
            "Concatenation of independently run Stage-2 scenario jobs. "
            "Per-scenario provenance stays in each source directory."
        ),
    }
    manifest_out = write_json_atomic(output_dir / "merge_manifest.json", manifest)

    provenance_payload = {
        "stage": "validation_stage2",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_path": str(config_path),
        "config_sha256": _sha256_file(config_path),
        "validation_root": str(validation_root),
        "output_dir": str(output_dir),
        "allow_partial": bool(allow_partial),
        "n_scenarios_expected": len(scenarios),
        "n_scenarios_merged": len(sources),
        "missing_scenarios": missing,
        "scenarios_merged": [entry["scenario"] for entry in sources],
        "sources": sources,
        "merged_outputs_sha256": {
            "simulation_calibration_report.csv": _sha256_file(calibration_out),
            "simulation_scenarios_summary.csv": _sha256_file(suite_out),
            "merge_manifest.json": _sha256_file(manifest_out),
        },
        "python": sys.version,
    }
    provenance_out = write_json_atomic(
        output_dir / "run_provenance_validation_stage2.json",
        provenance_payload,
    )

    return {
        "simulation_calibration_report": calibration_out,
        "simulation_scenarios_summary": suite_out,
        "merge_manifest": manifest_out,
        "run_provenance_validation_stage2": provenance_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge per-scenario Stage-2 simulation reports.")
    parser.add_argument("--validation-root", type=Path, default=DEFAULT_VALIDATION_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_STAGE2_CONFIG)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Merge completed scenarios and list the missing ones.",
    )
    args = parser.parse_args(argv)
    try:
        outputs = merge_stage2_simulation_reports(
            args.validation_root,
            args.output_dir,
            config_path=args.config,
            allow_partial=args.allow_partial,
        )
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    for key, path in outputs.items():
        print(f"wrote {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
