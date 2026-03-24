#!/bin/bash
#
# Job script: runs all GFlowNet experiment permutations sequentially.
# Submitted by run_experiments.sh — do not run directly.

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

RESULTS_DIR="/home/slurm/comp597/students/${USER}/results"
NUM_RUNS=3
MODES=("timing" "energy")

# Large batch sizes to find the GPU-compute-bound regime.
BATCH_SIZES=(512 256 128)

# Seeds for each run. Seed 0 is known-stable; update others once stable seeds are identified.
SEEDS=(0 10 20)

# Safety cap — time limit (MAX_DURATION_S) will stop training first.
NUM_STEPS=10000

# 5-minute run limit per the course instructions.
MAX_DURATION_S=300

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

mkdir -p "${RESULTS_DIR}"
cd "${REPO_DIR}"

echo "======================================================"
echo "GFlowNet Experiments"
echo "Results    : ${RESULTS_DIR}"
echo "Modes      : ${MODES[*]} + finegrained (per-phase)"
echo "Batch sizes: ${BATCH_SIZES[*]}"
echo "Steps cap  : ${NUM_STEPS}"
echo "Duration   : ${MAX_DURATION_S}s per run"
echo "Runs/combo : ${NUM_RUNS}"
echo "Seeds      : ${SEEDS[*]}"
echo "======================================================"
echo ""

# ---------------------------------------------------------------------------
# Run all permutations sequentially
# ---------------------------------------------------------------------------

for BATCH_SIZE in "${BATCH_SIZES[@]}"; do
    OUTPUT_DIR="${RESULTS_DIR}/bs${BATCH_SIZE}"
    mkdir -p "${OUTPUT_DIR}"

    # --- timing and energy modes ---
    for MODE in "${MODES[@]}"; do
        for RUN in $(seq 0 $((NUM_RUNS - 1))); do

            echo "------------------------------------------------------"
            echo "Starting  batch_size=${BATCH_SIZE}  mode=${MODE}  run=${RUN}  $(date)"
            echo "------------------------------------------------------"

            python3 launch.py \
                --model gflownet \
                --data gflownet \
                --trainer_stats gflownet \
                --trainer_stats_configs.gflownet.mode "${MODE}" \
                --trainer_stats_configs.gflownet.output_dir "${OUTPUT_DIR}" \
                --trainer_stats_configs.gflownet.run_num "${RUN}" \
                --trainer_stats_configs.gflownet.poll_interval_ms 500 \
                --model_configs.gflownet.batch_size "${BATCH_SIZE}" \
                --model_configs.gflownet.num_training_steps "${NUM_STEPS}" \
                --model_configs.gflownet.max_duration_s "${MAX_DURATION_S}" \
                --model_configs.gflownet.seed "${SEEDS[${RUN}]}"

            echo "Finished  batch_size=${BATCH_SIZE}  mode=${MODE}  run=${RUN}  $(date)"
            echo ""
        done
    done

    # --- phase-isolated finegrained runs ---
    for PHASE in forward backward optimizer; do
        PHASE_DIR="${RESULTS_DIR}/bs${BATCH_SIZE}/phase_${PHASE}"
        mkdir -p "${PHASE_DIR}"

        for RUN in $(seq 0 $((NUM_RUNS - 1))); do

            echo "------------------------------------------------------"
            echo "Starting  batch_size=${BATCH_SIZE}  mode=finegrained  phase=${PHASE}  run=${RUN}  $(date)"
            echo "------------------------------------------------------"

            python3 launch.py \
                --model gflownet \
                --data gflownet \
                --trainer_stats gflownet \
                --trainer_stats_configs.gflownet.mode finegrained \
                --trainer_stats_configs.gflownet.phase "${PHASE}" \
                --trainer_stats_configs.gflownet.output_dir "${PHASE_DIR}" \
                --trainer_stats_configs.gflownet.run_num "${RUN}" \
                --trainer_stats_configs.gflownet.poll_interval_ms 500 \
                --model_configs.gflownet.batch_size "${BATCH_SIZE}" \
                --model_configs.gflownet.num_training_steps "${NUM_STEPS}" \
                --model_configs.gflownet.max_duration_s "${MAX_DURATION_S}" \
                --model_configs.gflownet.seed "${SEEDS[${RUN}]}"

            echo "Finished  batch_size=${BATCH_SIZE}  mode=finegrained  phase=${PHASE}  run=${RUN}  $(date)"
            echo ""
        done
    done

    # --- combined finegrained run (canonical timeline + CUDA-synced step energy) ---
    for RUN in $(seq 0 $((NUM_RUNS - 1))); do
        ALL_DIR="${RESULTS_DIR}/bs${BATCH_SIZE}/finegrained_all"
        mkdir -p "${ALL_DIR}"

        echo "------------------------------------------------------"
        echo "Starting  batch_size=${BATCH_SIZE}  mode=finegrained  phase=all  run=${RUN}  $(date)"
        echo "------------------------------------------------------"

        python3 launch.py \
            --model gflownet \
            --data gflownet \
            --trainer_stats gflownet \
            --trainer_stats_configs.gflownet.mode finegrained \
            --trainer_stats_configs.gflownet.phase all \
            --trainer_stats_configs.gflownet.output_dir "${ALL_DIR}" \
            --trainer_stats_configs.gflownet.run_num "${RUN}" \
            --trainer_stats_configs.gflownet.poll_interval_ms 500 \
            --model_configs.gflownet.batch_size "${BATCH_SIZE}" \
            --model_configs.gflownet.num_training_steps "${NUM_STEPS}" \
            --model_configs.gflownet.max_duration_s "${MAX_DURATION_S}" \
            --model_configs.gflownet.seed "${SEEDS[${RUN}]}"

        echo "Finished  batch_size=${BATCH_SIZE}  mode=finegrained  phase=all  run=${RUN}  $(date)"
        echo ""
    done
done

echo "======================================================"
echo "All experiments complete.  $(date)"
echo "Results : ${RESULTS_DIR}"
echo "======================================================"
