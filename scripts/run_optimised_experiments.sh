#!/bin/bash
#
# Submits all optimised GFlowNet experiment permutations as a SINGLE sbatch job.
# All 9 runs (3 modes x 3 repetitions) execute sequentially inside one job,
# staying within the QOS 2-job-per-user limit.
#
# Optimisations vs baseline:
#   - num_workers=2  (parallel trajectory sampling + pickle serialisation)
#   - torch.autocast bfloat16 (mixed precision on forward pass)
#   - torch.compile reduce-overhead (GNN compilation)
#
# Usage:
#   bash scripts/run_optimised_experiments.sh
#
# Outputs:
#   CSVs  -> /home/slurm/comp597/students/$USER/results_optimised/
#   Log   -> ~/gflownet_optimised_experiments_<jobid>.out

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
# Time limit — all 9 runs execute sequentially in one job.
# Override by setting EXPERIMENTS_TIME_LIMIT before running this script.
# ---------------------------------------------------------------------------

TIME_LIMIT="${EXPERIMENTS_TIME_LIMIT:-4:00:00}"

# Log lands in home dir (guaranteed writable from any node)
LOG="${HOME}/gflownet_optimised_experiments_%j.out"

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
    "${SCRIPTS_DIR}/run_optimised_experiments_job.sh")

echo "Submitted job ${JOB_ID}"
echo "Monitor : squeue --account=${COMP597_SLURM_ACCOUNT} --user=${USER}"
echo "Log     : ${HOME}/gflownet_optimised_experiments_${JOB_ID}.out"
