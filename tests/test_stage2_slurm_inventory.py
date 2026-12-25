"""Inventory, LF-ending, submit-helper, and merge checks for Stage-2 Slurm scripts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from manuscript_ml import load_manuscript_config
from slurm_jobs.check_job_inventory import load_scenarios
from slurm_jobs.merge_stage2_simulation_reports import (
    DEFAULT_STAGE2_CONFIG,
    merge_stage2_simulation_reports,
)
from slurm_jobs.merge_stage2_simulation_reports import (
    main as merge_stage2_main,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
JOB_DIR = REPO_ROOT / "slurm_jobs"
STAGE2_CONFIG = REPO_ROOT / "config" / "manuscript_ml_stage2.yaml"
SBATCH_NAME_RE = re.compile(r"^#SBATCH --job-name=(\S+)\s*$", re.MULTILINE)


def test_stage2_config_loads_seven_scenarios() -> None:
    cfg, raw = load_manuscript_config(STAGE2_CONFIG)
    assert cfg.primary_endpoint == "ldl_mmol_l"
    assert raw["calibration"]["n_test_participants"] == 25000
    assert raw["calibration"]["interval_method"] == "studentized_t"
    assert raw["simulation"]["n_participants_grid"] == [60, 92, 150]
    scenarios = load_scenarios(STAGE2_CONFIG)
    assert len(scenarios) == 7
    assert scenarios[0] == "s18_glycerol_closure_pre_snv"
    assert scenarios[-1] == "s21b_intermittent_batch_artifact_screened"


def test_stage2_sbatch_scripts_match_config_one_to_one() -> None:
    scenarios = load_scenarios(STAGE2_CONFIG)
    expected = {f"05_stage2_simulation_{name}.sbatch": name for name in scenarios}
    present = sorted(p.name for p in JOB_DIR.glob("05_stage2_simulation_*.sbatch"))
    assert present == sorted(expected)

    # Confirm zero overlap with Stage-1 02_simulation_*.sbatch names.
    stage1_names = {p.name for p in JOB_DIR.glob("02_simulation_*.sbatch")}
    assert stage1_names.isdisjoint(present)

    seen_job_names: set[str] = set()
    for script_name, scenario in expected.items():
        text = (JOB_DIR / script_name).read_text(encoding="utf-8")
        assert text.startswith("#!/usr/bin/env bash\n")
        assert "set -euo pipefail" in text
        assert "SLURM_SUBMIT_DIR" in text
        assert "config/manuscript_ml_stage2.yaml" in text
        assert "Results_manuscript_ml/validation_stage2" in text
        assert 'source "${SCRIPT_DIR}/env.sh"' in text
        assert f'ms_ml_run_simulation_scenario "{scenario}"' in text

        match = SBATCH_NAME_RE.search(text)
        assert match is not None, f"Missing job name in {script_name}"
        job_name = match.group(1)
        assert job_name not in seen_job_names
        seen_job_names.add(job_name)

        for directive in (
            "--cpus-per-task=",
            "--mem=",
            "--time=",
            "--output=Results_manuscript_ml/slurm_logs/%x-%j.out",
            "--error=Results_manuscript_ml/slurm_logs/%x-%j.err",
            "--mail-type=FAIL,END,TIME_LIMIT",
            "--mail-user=emanuele.nardone@uef.fi",
        ):
            assert directive in text


def test_stage2_shell_and_sbatch_files_use_lf_only() -> None:
    files = sorted(JOB_DIR.glob("05_stage2_simulation_*.sbatch")) + [
        JOB_DIR / "submit_05_stage2_simulation.sh",
    ]
    assert len(files) == 8
    for path in files:
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF found in {path.name}"
        assert b"\r" not in raw, f"CR found in {path.name}"


def _resolve_bash_executable() -> str | None:
    """Return a POSIX/MSYS bash path, avoiding Windows System32 WSL bash."""
    if os.name != "nt":
        return shutil.which("bash")
    candidates = [
        Path.home() / "scoop" / "shims" / "bash.exe",
        Path("C:/Program Files/Git/bin/bash.exe"),
        Path("C:/Program Files/Git/usr/bin/bash.exe"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    which_bash = shutil.which("bash")
    if which_bash and "system32" not in which_bash.lower():
        return which_bash
    return None


def test_submit_stage2_requires_approval_and_supports_dry_run() -> None:
    bash_exe = _resolve_bash_executable()
    if bash_exe is None:
        pytest.skip("No non-WSL POSIX/MSYS bash executable found on Windows")

    refused = subprocess.run(
        [bash_exe, "slurm_jobs/submit_05_stage2_simulation.sh", "--dry-run"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode == 2
    assert "--approve" in refused.stderr

    preview = subprocess.run(
        [bash_exe, "slurm_jobs/submit_05_stage2_simulation.sh", "--approve", "--dry-run"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert preview.returncode == 0, preview.stderr
    assert "7 job(s) would be submitted." in preview.stdout
    for scenario in load_scenarios(STAGE2_CONFIG):
        assert f"05_stage2_simulation_{scenario}.sbatch" in preview.stdout

    subset = subprocess.run(
        [bash_exe, "slurm_jobs/submit_05_stage2_simulation.sh", "--approve", "--dry-run", "s21b"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert subset.returncode == 0, subset.stderr
    assert "1 job(s) would be submitted." in subset.stdout
    assert "05_stage2_simulation_s21b_intermittent_batch_artifact_screened.sbatch" in subset.stdout


def _write_fixture_scenario(
    validation_root: Path,
    scenario: str,
    *,
    cal_scenario: str | None = None,
) -> None:
    sc_dir = validation_root / scenario
    sc_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scenario": [cal_scenario or scenario],
            "coverage": [0.951],
            "wilson_ci_low": [0.935],
            "dataset_failure_rate": [0.0],
        }
    ).to_csv(sc_dir / "simulation_calibration_report.csv", index=False)
    pd.DataFrame(
        {
            "scenario": [scenario],
            "n_participants": [92],
            "mean_delta_mse_paired": [0.04],
        }
    ).to_csv(sc_dir / "simulation_scenarios_summary.csv", index=False)
    (sc_dir / "run_provenance_simulation_calibration.json").write_text(
        json.dumps(
            {
                "stage": "simulation_calibration",
                "config_sha256": hashlib.sha256(DEFAULT_STAGE2_CONFIG.read_bytes()).hexdigest(),
                "git_commit": "fixture",
                "stage_settings": {"n_calibration_reps": 1000, "n_bootstraps": 2000},
            }
        ),
        encoding="utf-8",
    )


def test_merge_stage2_requires_all_scenarios_unless_partial(tmp_path: Path) -> None:
    validation_root = tmp_path / "validation_stage2"
    _write_fixture_scenario(validation_root, "s18_glycerol_closure_pre_snv")

    with pytest.raises(FileNotFoundError, match="Missing scenarios"):
        merge_stage2_simulation_reports(validation_root, tmp_path / "merged")

    outputs = merge_stage2_simulation_reports(
        validation_root,
        tmp_path / "merged",
        allow_partial=True,
    )
    prov = json.loads(outputs["run_provenance_validation_stage2"].read_text(encoding="utf-8"))
    assert prov["stage"] == "validation_stage2"
    assert prov["n_scenarios_expected"] == 7
    assert prov["n_scenarios_merged"] == 1
    assert len(prov["missing_scenarios"]) == 6
    assert prov["allow_partial"] is True


def test_merge_stage2_rejects_mismatched_scenario(tmp_path: Path) -> None:
    validation_root = tmp_path / "validation_stage2"
    _write_fixture_scenario(
        validation_root,
        "s18_glycerol_closure_pre_snv",
        cal_scenario="wrong_scenario",
    )
    with pytest.raises(ValueError, match="scenario column"):
        merge_stage2_simulation_reports(validation_root, tmp_path / "merged", allow_partial=True)


def test_merge_stage2_complete_campaign_and_cli(tmp_path: Path) -> None:
    validation_root = tmp_path / "validation_stage2"
    merged_dir = tmp_path / "validation_stage2_merged"
    scenarios = load_scenarios(STAGE2_CONFIG)
    for sc in scenarios:
        _write_fixture_scenario(validation_root, sc)

    rc = merge_stage2_main(
        [
            "--validation-root",
            str(validation_root),
            "--output-dir",
            str(merged_dir),
            "--config",
            str(STAGE2_CONFIG),
        ]
    )
    assert rc == 0

    cal_df = pd.read_csv(merged_dir / "simulation_calibration_report.csv")
    suite_df = pd.read_csv(merged_dir / "simulation_scenarios_summary.csv")
    assert list(cal_df["scenario"]) == scenarios
    assert list(suite_df["scenario"]) == scenarios

    prov = json.loads((merged_dir / "run_provenance_validation_stage2.json").read_text(encoding="utf-8"))
    assert prov["stage"] == "validation_stage2"
    assert prov["n_scenarios_expected"] == 7
    assert prov["n_scenarios_merged"] == 7
    assert prov["missing_scenarios"] == []
    assert prov["scenarios_merged"] == scenarios
    assert prov["config_sha256"] == hashlib.sha256(STAGE2_CONFIG.read_bytes()).hexdigest()
    assert set(prov["merged_outputs_sha256"]) == {
        "simulation_calibration_report.csv",
        "simulation_scenarios_summary.csv",
        "merge_manifest.json",
    }

    bad_rc = merge_stage2_main(
        [
            "--validation-root",
            str(tmp_path / "does_not_exist"),
            "--output-dir",
            str(merged_dir),
        ]
    )
    assert bad_rc == 1
    assert sys.executable  # keep import clean
