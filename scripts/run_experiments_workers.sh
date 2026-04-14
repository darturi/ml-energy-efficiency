#!/bin/bash
#
# Submits the num_workers=4 GFlowNet experiment suite as a single sbatch job.
# Results go to /home/slurm/comp597/students/$USER/results_workers/
#
# Usage:
#   bash scripts/run_experiments_workers.sh
#
# Outputs:
#   CSVs  -> /home/slurm/comp597/students/$USER/results_workers/
#   Log   -> ~/gflownet_experiments_workers_<jobid>.out

# ---------------------------------------------------------------------------
# Paths and slurm config
# ---------------------------------------------------------------------------

SCRIPTS_DIR=$(readlink -f -n "$(dirname "$0")")
REPO_DIR=$(readlink -f -n "${SCRIPTS_DIR}/..")

module load slurm

. "${REPO_DIR}/config/default_sbatch_config.sh"

if [[ -f "${COMP597_SLURM_CONFIG}" ]]; then
    . "${COMP597_SLURM_CONFIG}"
fi

# ---------------------------------------------------------------------------
# Time limit — all runs execute sequentially in one job.
# Override by setting EXPERIMENTS_TIME_LIMIT before running this script.
# ---------------------------------------------------------------------------

TIME_LIMIT="${EXPERIMENTS_TIME_LIMIT:-6:00:00}"

LOG="${HOME}/gflownet_experiments_workers_%j.out"

# ---------------------------------------------------------------------------
# Submit single job
# ---------------------------------------------------------------------------

JOB_ID=$(sbatch \
    --output="${LOG}" \
    --partition="${COMP597_SLURM_PARTITION}" \
    --mem="${COMP597_SLURM_MIN_MEM}" \
    --time="${TIME_LIMIT}" \
    --ntasks="${COMP597_SLURM_NTASKS}" \
    --account="${COMP597_SLURM_ACCOUNT}" \
    --nodelist="${COMP597_SLURM_NODELIST}" \
    --cpus-per-task="${COMP597_SLURM_CPUS_PER_TASK}" \
    --qos="${COMP597_SLURM_QOS}" \
    --gpus="${COMP597_SLURM_NUM_GPUS}" \
    --export=ALL,COMP597_SLURM_SCRIPTS_DIR="${SCRIPTS_DIR}" \
    --parsable \
    "${SCRIPTS_DIR}/run_experiments_job_workers.sh")

echo "Submitted job ${JOB_ID}"
echo "Monitor : squeue --account=${COMP597_SLURM_ACCOUNT} --user=${USER}"
echo "Log     : ${HOME}/gflownet_experiments_workers_${JOB_ID}.out"
