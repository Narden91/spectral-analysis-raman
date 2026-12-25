#!/usr/bin/env bash
# Stage-2 simulation experiment: s20_nonmonotone_block_drift_consecutive_pairs.
# Uses config/manuscript_ml_stage2.yaml and writes to Results_manuscript_ml/validation_stage2/s20_nonmonotone_block_drift_consecutive_pairs.
# Submit from the repository root after checking config/manuscript_ml_stage2.yaml.
#SBATCH --job-name=sim-s2-s20_nonmonotone_block_drift_consecutive_pairs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=Results_manuscript_ml/slurm_logs/%x-%j.out
#SBATCH --error=Results_manuscript_ml/slurm_logs/%x-%j.err
#SBATCH --mail-type=FAIL,END,TIME_LIMIT
#SBATCH --mail-user=emanuele.nardone@uef.fi

set -euo pipefail
# Slurm executes a spool copy of this file, so BASH_SOURCE is not slurm_jobs/.
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/slurm_jobs/env.sh" ]]; then
  SCRIPT_DIR="${SLURM_SUBMIT_DIR}/slurm_jobs"
else
  SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
fi
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export MS_ML_CONFIG="${MS_ML_CONFIG:-${REPO_ROOT}/config/manuscript_ml_stage2.yaml}"
export MS_ML_VALIDATION_ROOT="${MS_ML_VALIDATION_ROOT:-${REPO_ROOT}/Results_manuscript_ml/validation_stage2}"
# shellcheck source=env.sh
source "${SCRIPT_DIR}/env.sh"
ms_ml_enter_repo
ms_ml_run_simulation_scenario "s20_nonmonotone_block_drift_consecutive_pairs"
