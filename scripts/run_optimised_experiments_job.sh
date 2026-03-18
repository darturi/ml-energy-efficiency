#!/bin/bash
#
# Job script: runs all optimised GFlowNet experiment permutations sequentially.
# Submitted by run_optimised_experiments.sh — do not run directly.
#
# Optimisations enabled vs baseline:
#   - num_workers=2  (parallel trajectory sampling + pickle serialisation)
#   - torch.autocast bfloat16 (mixed precision on forward pass)
#   - torch.compile reduce-overhead (GNN compilation)

# ---------------------------------------------------------------------------
# Paths and environment (mirrors job.sh setup)
# ---------------------------------------------------------------------------

SCRIPTS_DIR=${COMP597_SLURM_SCRIPTS_DIR:-$(readlink -f -n "$(dirname "$0")")}
REPO_DIR=$(readlink -f -n "${SCRIPTS_DIR}/..")

. "${REPO_DIR}/config/default_job_config.sh"

if [[ -f "${COMP597_JOB_CONFIG}" ]]; then
    . "${COMP597_JOB_CONFIG}"
fi

. "${SCRIPTS_DIR}/conda_init.sh"
conda activate "${COMP597_JOB_CONDA_ENV_PREFIX}"

# ---------------------------------------------------------------------------
# Experiment settings — edit these as needed
# ---------------------------------------------------------------------------

RESULTS_DIR="/home/slurm/comp597/students/${USER}/results_optimised"
NUM_RUNS=3
BATCH_SIZES=(512 256 128)
NUM_STEPS=10000
MAX_DURATION_S=300
NUM_WORKERS=4
SEEDS=(0 10 20)

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

mkdir -p "${RESULTS_DIR}"
cd "${REPO_DIR}"

echo "======================================================"
echo "GFlowNet Optimised Experiments"
echo "Results    : ${RESULTS_DIR}"
echo "Modes      : timing + finegrained (flat) + finegrained (per-phase)"
echo "Batch sizes: ${BATCH_SIZES[*]}"
echo "Steps/run  : ${NUM_STEPS}"
echo "Runs/combo : ${NUM_RUNS}"
echo "Workers    : ${NUM_WORKERS}"
echo "Seed       : ${SEEDS[*]}"
echo "======================================================"
echo ""

# ---------------------------------------------------------------------------
# Run all permutations sequentially
# ---------------------------------------------------------------------------

for BATCH_SIZE in "${BATCH_SIZES[@]}"; do
    OUTPUT_DIR="${RESULTS_DIR}/bs${BATCH_SIZE}"
    mkdir -p "${OUTPUT_DIR}"

    # --- Loop 1: timing-only (lowest overhead, enables overhead verification) ---
    for RUN in $(seq 0 $((NUM_RUNS - 1))); do
        echo "------------------------------------------------------"
        echo "Starting  batch_size=${BATCH_SIZE}  mode=timing  run=${RUN}  $(date)"
        echo "------------------------------------------------------"
        python3 launch.py \
            --model gflownet --data gflownet --trainer_stats gflownet \
            --trainer_stats_configs.gflownet.mode timing \
            --trainer_stats_configs.gflownet.output_dir "${OUTPUT_DIR}" \
            --trainer_stats_configs.gflownet.run_num "${RUN}" \
            --trainer_stats_configs.gflownet.poll_interval_ms 500 \
            --model_configs.gflownet.batch_size "${BATCH_SIZE}" \
            --model_configs.gflownet.num_training_steps "${NUM_STEPS}" \
            --model_configs.gflownet.max_duration_s "${MAX_DURATION_S}" \
            --model_configs.gflownet.num_workers "${NUM_WORKERS}" \
            --model_configs.gflownet.seed "${SEEDS[${RUN}]}"
        echo "Finished  batch_size=${BATCH_SIZE}  mode=timing  run=${RUN}  $(date)"
        echo ""
    done

    # --- Loop 2: flat finegrained (phase=all; provides timelines + step_energy) ---
    for RUN in $(seq 0 $((NUM_RUNS - 1))); do
        echo "------------------------------------------------------"
        echo "Starting  batch_size=${BATCH_SIZE}  mode=finegrained(all)  run=${RUN}  $(date)"
        echo "------------------------------------------------------"
        python3 launch.py \
            --model gflownet --data gflownet --trainer_stats gflownet \
            --trainer_stats_configs.gflownet.mode finegrained \
            --trainer_stats_configs.gflownet.output_dir "${OUTPUT_DIR}" \
            --trainer_stats_configs.gflownet.run_num "${RUN}" \
            --trainer_stats_configs.gflownet.poll_interval_ms 100 \
            --model_configs.gflownet.batch_size "${BATCH_SIZE}" \
            --model_configs.gflownet.num_training_steps "${NUM_STEPS}" \
            --model_configs.gflownet.max_duration_s "${MAX_DURATION_S}" \
            --model_configs.gflownet.num_workers "${NUM_WORKERS}" \
            --model_configs.gflownet.seed "${SEEDS[${RUN}]}"
        echo "Finished  batch_size=${BATCH_SIZE}  mode=finegrained(all)  run=${RUN}  $(date)"
        echo ""
    done

    # --- Loop 3: per-phase finegrained (mirrors baseline) ---
    for PHASE in forward backward optimizer; do
        PHASE_DIR="${RESULTS_DIR}/bs${BATCH_SIZE}/phase_${PHASE}"
        mkdir -p "${PHASE_DIR}"
        for RUN in $(seq 0 $((NUM_RUNS - 1))); do
            echo "------------------------------------------------------"
            echo "Starting  batch_size=${BATCH_SIZE}  mode=finegrained  phase=${PHASE}  run=${RUN}  $(date)"
            echo "------------------------------------------------------"
            python3 launch.py \
                --model gflownet --data gflownet --trainer_stats gflownet \
                --trainer_stats_configs.gflownet.mode finegrained \
                --trainer_stats_configs.gflownet.phase "${PHASE}" \
                --trainer_stats_configs.gflownet.output_dir "${PHASE_DIR}" \
                --trainer_stats_configs.gflownet.run_num "${RUN}" \
                --trainer_stats_configs.gflownet.poll_interval_ms 500 \
                --model_configs.gflownet.batch_size "${BATCH_SIZE}" \
                --model_configs.gflownet.num_training_steps "${NUM_STEPS}" \
                --model_configs.gflownet.max_duration_s "${MAX_DURATION_S}" \
                --model_configs.gflownet.num_workers "${NUM_WORKERS}" \
                --model_configs.gflownet.seed "${SEEDS[${RUN}]}"
            echo "Finished  batch_size=${BATCH_SIZE}  mode=finegrained  phase=${PHASE}  run=${RUN}  $(date)"
            echo ""
        done
    done
done

echo "======================================================"
echo "All optimised experiments complete.  $(date)"
echo "Results : ${RESULTS_DIR}"
echo "======================================================"
