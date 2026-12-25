#!/usr/bin/env bash
# Stage 05: Stage-2 empirical-pathology simulations (S18-S21b) using
# config/manuscript_ml_stage2.yaml and Results_manuscript_ml/validation_stage2/.
# Requires --approve before submitting 1,000-replicate cluster jobs.
#
#   export SBATCH_ACCOUNT=project_2019570 SBATCH_PARTITION=small
#   bash slurm_jobs/submit_05_stage2_simulation.sh --approve --dry-run
#   bash slurm_jobs/submit_05_stage2_simulation.sh --approve
#   bash slurm_jobs/submit_05_stage2_simulation.sh --approve s18 s21

set -euo pipefail

JOB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${JOB_DIR}/.." && pwd)"
export MS_ML_CONFIG="${MS_ML_CONFIG:-${REPO_ROOT}/config/manuscript_ml_stage2.yaml}"
export MS_ML_VALIDATION_ROOT="${MS_ML_VALIDATION_ROOT:-${REPO_ROOT}/Results_manuscript_ml/validation_stage2}"

# shellcheck source=env.sh
source "${JOB_DIR}/env.sh"

DRY_RUN=0
FORCE=0
APPROVE=0
SELECT=()

usage() {
  echo "Usage: bash slurm_jobs/submit_05_stage2_simulation.sh --approve [--dry-run] [--force] [scenario_substring ...]"
}

for arg in "$@"; do
  case "${arg}" in
    --dry-run) DRY_RUN=1 ;;
    --force) FORCE=1 ;;
    --approve) APPROVE=1 ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "Unknown option: ${arg}" >&2; usage >&2; exit 2 ;;
    *) SELECT+=("${arg}") ;;
  esac
done

if [[ "${APPROVE}" -ne 1 ]]; then
  echo "Refusing to submit Stage-2 1,000-replicate validation jobs without --approve." >&2
  echo "Stage-2 cluster jobs use config/manuscript_ml_stage2.yaml and require explicit --approve." >&2
  exit 2
fi

if [[ ! -f "${MS_ML_CONFIG}" ]]; then
  echo "FAIL: missing config ${MS_ML_CONFIG}" >&2
  exit 1
fi
if [[ ! -f "${MS_ML_REPO_ROOT}/manuscript_ml/run_simulation_calibration.py" ]]; then
  echo "FAIL: missing runner ${MS_ML_REPO_ROOT}/manuscript_ml/run_simulation_calibration.py" >&2
  exit 1
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
  if ! command -v sbatch >/dev/null 2>&1; then
    echo "FAIL: sbatch is not on PATH; run on a Slurm login node or pass --dry-run" >&2
    exit 1
  fi
fi

mapfile -t all_scripts < <(find "${JOB_DIR}" -maxdepth 1 -name '05_stage2_simulation_*.sbatch' -printf '%f\n' | sort)
if [[ "${#all_scripts[@]}" -eq 0 ]]; then
  echo "FAIL: no matching 05_stage2_simulation_*.sbatch scripts" >&2
  exit 1
fi

scripts=()
if [[ "${#SELECT[@]}" -eq 0 ]]; then
  scripts=("${all_scripts[@]}")
else
  for script in "${all_scripts[@]}"; do
    keep=0
    for token in "${SELECT[@]}"; do
      if [[ "${script}" == *"${token}"* ]]; then
        keep=1
        break
      fi
    done
    if [[ "${keep}" -eq 1 ]]; then
      scripts+=("${script}")
    fi
  done
fi

if [[ "${#scripts[@]}" -eq 0 ]]; then
  echo "FAIL: no Stage-2 .sbatch scripts matched selection: ${SELECT[*]}" >&2
  exit 1
fi

echo "Stage-2 1,000-replicate validation jobs (config/manuscript_ml_stage2.yaml)."
mkdir -p "${MS_ML_LOG_DIR}"
cd "${MS_ML_REPO_ROOT}"

submitted_count=0
for script in "${scripts[@]}"; do
  scenario="${script#05_stage2_simulation_}"
  scenario="${scenario%.sbatch}"
  job_name="$(sed -n 's/^#SBATCH --job-name=//p' "${JOB_DIR}/${script}")"
  active=""
  if command -v squeue >/dev/null 2>&1; then
    active="$(squeue --me -h -n "${job_name}" -o '%i' 2>/dev/null | head -n 1 || true)"
  fi
  if [[ -n "${active}" ]]; then
    echo "skip ${script}: ${job_name} is already queued or running (job ${active})"
    continue
  fi
  out_dir="${MS_ML_VALIDATION_ROOT}/${scenario}"
  if [[ "${FORCE}" -eq 0 ]] && compgen -G "${out_dir}/run_provenance_*.json" > /dev/null; then
    echo "skip ${script}: finished (${out_dir#"${MS_ML_REPO_ROOT}/"}); --force to rerun"
    continue
  fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "would submit ${script} (config=${MS_ML_CONFIG#"${MS_ML_REPO_ROOT}/"}, out=${out_dir#"${MS_ML_REPO_ROOT}/"})"
  else
    job_id="$(ms_ml_sbatch --parsable "${JOB_DIR}/${script}")"
    echo "submitted ${script} as job ${job_id}"
  fi
  submitted_count=$((submitted_count + 1))
done

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "${submitted_count} job(s) would be submitted."
else
  echo "${submitted_count} job(s) submitted."
fi
