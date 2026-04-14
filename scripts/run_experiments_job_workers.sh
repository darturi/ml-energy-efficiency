#!/bin/bash
#
# Job script: runs all GFlowNet experiment permutations sequentially with num_workers=4.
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

RESULTS_DIR="/home/slurm/comp597/students/${USER}/results_workers"
NUM_RUNS=3
MODES=("timing" "energy")
NUM_WORKERS=4

BATCH_SIZES=(256 128 64)

# Seeds for each run. Seed 0 is known-stable; update others once stable seeds are identified.
SEEDS=(30 10 20)

# Per-batch-size step counts derived from results_mar_26 (mean steps completed in 600 s
# across 3 seeds, then scaled by 0.5 to target ~300 s / 5-minute runs, rounded up to
# the nearest 5 to guarantee no run falls short of 5 minutes).
#
#   results_mar_26 step counts (all seeds consistent — no bimodal behaviour):
#     BS256: mean(246, 244, 247) = 245.7 in 600 s  →  245.7 × 0.5 = 122.8  → 125
#     BS128: mean(417, 417, 416) = 416.7 in 600 s  →  416.7 × 0.5 = 208.3  → 210
#     BS64:  mean(691, 689)      ≈ 690   in 600 s  →  690   × 0.5 = 345    → 350
#
#   NOTE: With num_workers=4, runs may complete faster than ~305 s if the CPU
#   bottleneck is significantly reduced. Adjust step counts if needed.
#   Safety cap (MAX_DURATION_S=600) remains 2× the target — well clear of normal runs.
declare -A STEPS_PER_BS=([256]=125 [128]=210 [64]=350)

# Safety wall-clock cap (2× the target duration). Bounds runaway slow seeds without
# affecting normal runs. Set to 0 to disable.
MAX_DURATION_S=600

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

mkdir -p "${RESULTS_DIR}"
cd "${REPO_DIR}"

echo "======================================================"
echo "GFlowNet Experiments (num_workers=${NUM_WORKERS})"
echo "Results    : ${RESULTS_DIR}"
echo "Modes      : ${MODES[*]} + finegrained (per-phase)"
echo "Batch sizes: ${BATCH_SIZES[*]}"
echo "Steps/BS   : 256=${STEPS_PER_BS[256]} (~305s)  128=${STEPS_PER_BS[128]} (~303s)  64=${STEPS_PER_BS[64]} (~304s)"
echo "Safety cap : ${MAX_DURATION_S}s per run"
echo "Runs/combo : ${NUM_RUNS}"
echo "Seeds      : ${SEEDS[*]}"
echo "Workers    : ${NUM_WORKERS}"
echo "======================================================"
echo ""

# ---------------------------------------------------------------------------
# Run all permutations sequentially
# ---------------------------------------------------------------------------

for BATCH_SIZE in "${BATCH_SIZES[@]}"; do
    OUTPUT_DIR="${RESULTS_DIR}/bs${BATCH_SIZE}"
    mkdir -p "${OUTPUT_DIR}"
    NUM_STEPS="${STEPS_PER_BS[$BATCH_SIZE]}"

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
                --model_configs.gflownet.num_workers "${NUM_WORKERS}" \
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
                --model_configs.gflownet.num_workers "${NUM_WORKERS}" \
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
            --model_configs.gflownet.num_workers "${NUM_WORKERS}" \
            --model_configs.gflownet.seed "${SEEDS[${RUN}]}"

        echo "Finished  batch_size=${BATCH_SIZE}  mode=finegrained  phase=all  run=${RUN}  $(date)"
        echo ""
    done
done

echo "======================================================"
echo "All experiments complete.  $(date)"
echo "Results : ${RESULTS_DIR}"
echo "======================================================"
