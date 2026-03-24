# Measurement Explanation

This document describes every metric collected during GFlowNet training experiments: what it measures, exactly where in the codebase it is collected, the libraries involved, and an assessment against the stated course requirements.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Hook Call Sites in the Training Loop](#2-hook-call-sites-in-the-training-loop)
3. [Measurement Mode: `timing`](#3-measurement-mode-timing)
4. [Measurement Mode: `energy`](#4-measurement-mode-energy)
5. [Measurement Mode: `finegrained`](#5-measurement-mode-finegrained)
   - [5a. GPU / CPU / Memory Timeline](#5a-gpu--cpu--memory-timeline)
   - [5b. Phase Timing Bars](#5b-phase-timing-bars)
   - [5c. Per-Step Energy (Inferred)](#5c-per-step-energy-inferred)
   - [5d. Loss Per Step](#5d-loss-per-step)
   - [5e. Reward Per Step](#5e-reward-per-step)
6. [Legacy `codecarbon` TrainerStats](#6-legacy-codecarbon-trainerstats)
7. [Experiment Script Configuration](#7-experiment-script-configuration)
8. [Libraries Reference](#8-libraries-reference)
9. [Requirements Validation](#9-requirements-validation)
10. [Known Gaps and Caveats](#10-known-gaps-and-caveats)

---

## 1. Architecture Overview

All measurement logic lives behind an abstract interface defined in `src/trainer/stats/base.py:6`. The interface (`TrainerStats`) declares lifecycle hooks that the training loop calls at fixed points. The active implementation is selected via the `--trainer_stats` CLI flag.

For all GFlowNet experiments, `--trainer_stats gflownet` is used, which routes to `src/trainer/stats/gflownet_stats.py`. Within that file, the sub-mode is selected by `--trainer_stats_configs.gflownet.mode` (timing | energy | finegrained), producing one of three concrete classes:

| Mode | Class | File |
|---|---|---|
| `timing` | `_GFlowNetTimingStats` | `src/trainer/stats/gflownet_stats.py:63` |
| `energy` | `_GFlowNetEnergyStats` | `src/trainer/stats/gflownet_stats.py:90` |
| `finegrained` | `_GFlowNetFineGrainedStats` | `src/trainer/stats/gflownet_stats.py:164` |

The factory function that selects the class is `construct_trainer_stats()` at `src/trainer/stats/gflownet_stats.py:20`.

Configuration for the gflownet stats is defined in `src/config/trainer_stats/gflownet/config.py`. The relevant parameters are:

| CLI flag | Default | Purpose |
|---|---|---|
| `--trainer_stats_configs.gflownet.mode` | `timing` | Selects measurement mode |
| `--trainer_stats_configs.gflownet.output_dir` | `./gflownet_stats` | CSV output directory |
| `--trainer_stats_configs.gflownet.run_num` | `0` | Integer index stamped onto output filenames |
| `--trainer_stats_configs.gflownet.poll_interval_ms` | `500.0` | NVML/psutil polling interval (finegrained only) |
| `--trainer_stats_configs.gflownet.phase` | `all` | Which phase to time in finegrained mode |
| `--trainer_stats_configs.gflownet.project_name` | `comp597-gflownet` | CodeCarbon project label (energy mode) |

---

## 2. Hook Call Sites in the Training Loop

The hooks are called from two files: `GFlowNetTrainer.train()` for the train-level hooks, and `InstrumentedSEHFragTrainer.train_batch()` / `InstrumentedSEHFragTrainer.step()` for the per-step and per-phase hooks. Both classes are defined in `src/models/gflownet/model.py`.

| Hook | File | Line | What surrounds it |
|---|---|---|---|
| `start_train()` | `model.py` | 73 | Called immediately before `gfn_trainer.run()` |
| `stop_train()` | `model.py` | 83 | Called in `finally` block after training ends or is interrupted |
| `log_stats()` | `model.py` | 84 | Called immediately after `stop_train()` |
| `start_step()` | `model.py` | 221 | Top of `train_batch()`, before any phase work |
| `start_forward()` | `model.py` | 223 | Immediately before `compute_batch_losses()` |
| `stop_forward()` | `model.py` | 228 | In `finally` block wrapping `compute_batch_losses()` |
| `start_backward()` | `model.py` | 262 | Immediately before `loss.backward()` |
| `stop_backward()` | `model.py` | 266 | In `finally` block wrapping `loss.backward()` |
| `start_optimizer_step()` | `model.py` | 275 | Immediately before `opt.step()` |
| `stop_optimizer_step()` | `model.py` | 283 | In `finally` block wrapping both optimizers and LR schedulers |
| `stop_step()` | `model.py` | 246 | In outer `finally` block of `train_batch()` |
| `log_loss()` | `model.py` | 254 | After `stop_step()`, receives `loss.detach()` |
| `log_reward()` | `model.py` | 255 | After `log_loss()`, receives reward float from `info` dict |

**Important**: Several GPU operations execute outside the hook boundaries and are not captured by any phase timer:

- **Gradient clipping** (`self.clip_grad_callback`): runs between `stop_backward()` and `start_optimizer_step()` — `model.py:271-273`
- **EMA update of sampling model**: runs after `stop_optimizer_step()` — `model.py:286-288`
- **`self.algo.step()`**: runs after `stop_optimizer_step()` and before `stop_step()` — `model.py:233`

The sum of phase times (forward + backward + optimizer) will therefore always be less than the step time.

---

## 3. Measurement Mode: `timing`

**Purpose**: Lowest-overhead end-to-end wall-clock measurement. No per-step instrumentation.

**Class**: `_GFlowNetTimingStats` — `src/trainer/stats/gflownet_stats.py:63`

**How it works**: Records two timestamps using `time.perf_counter()`:
- `start_train()` (`gflownet_stats.py:71`): stores `self._start`
- `stop_train()` (`gflownet_stats.py:73`): stores `self._end`

All other hooks (`start_step`, `start_forward`, etc.) are no-ops inherited from `_BaseGFlowNetStats`.

**Library**: Python standard library `time.perf_counter()` — monotonic high-resolution clock, sub-microsecond precision on Linux.

**Output file**: `run_N_timing.csv`

| Column | Type | Description |
|---|---|---|
| `elapsed_s` | float | Total training duration in seconds (`self._end - self._start`) |

The file contains a single data row. There are no per-step or per-phase measurements in this mode.

---

## 4. Measurement Mode: `energy`

**Purpose**: End-to-end energy and carbon accounting using CodeCarbon. One tracker wraps the entire training duration. Designed to show the overhead cost of CodeCarbon itself when only a single measurement is taken.

**Class**: `_GFlowNetEnergyStats` — `src/trainer/stats/gflownet_stats.py:90`

**How it works**: An `OfflineEmissionsTracker` is created at construction time (`gflownet_stats.py:100-109`) and started/stopped around the full training run:
- `start_train()` (`gflownet_stats.py:111`): calls `self._tracker.start()`
- `stop_train()` (`gflownet_stats.py:114`): calls `self._tracker.stop()`, which triggers file output

All other hooks are no-ops.

**Tracker configuration** (`gflownet_stats.py:100-109`):

| Parameter | Value | Meaning |
|---|---|---|
| `country_iso_code` | `"CAN"` | Carbon intensity grid lookup |
| `region` | `"quebec"` | Province-level grid intensity |
| `save_to_file` | `False` | Suppresses CodeCarbon's default file; output routed via handler |
| `output_handlers` | `[SimpleFileOutput(...)]` | Custom handler writes a single CSV row on `stop()` |
| `allow_multiple_runs` | `True` | Allows appending across repeated invocations |
| `measure_power_secs` | `1.0` | CodeCarbon's internal polling interval in seconds |

**Output handler**: `SimpleFileOutput` — defined in `src/trainer/stats/codecarbon.py:32`. On `stop()`, CodeCarbon calls `out()` which calls `to_csv()`, writing a full CodeCarbon `EmissionsData` row to the output file.

**Library**: `codecarbon.OfflineEmissionsTracker`. CodeCarbon internally uses:
- **NVML** (via `pynvml`) to read GPU power draw
- **`psutil`** to read CPU utilization (note: in the legacy `CodeCarbonStats` class, `psutil` is intentionally disabled — see Section 6)
- A static lookup table to convert Quebec grid power to CO2e

**Output file**: `run_N_energy_cc.csv`

This is a standard CodeCarbon output row containing fields including `timestamp`, `duration`, `emissions` (kg CO2e), `energy_consumed` (kWh), `cpu_power`, `gpu_power`, `ram_power`, `cpu_energy`, `gpu_energy`, `ram_energy`, among others. The exact schema depends on the installed CodeCarbon version.

---

## 5. Measurement Mode: `finegrained`

**Purpose**: Simultaneous collection of GPU/CPU utilization timelines, per-phase wall-clock timing with CUDA synchronization, NVML energy sampling, and per-step loss/reward logging.

**Class**: `_GFlowNetFineGrainedStats` — `src/trainer/stats/gflownet_stats.py:164`

**Initialization** (`gflownet_stats.py:166-186`):
- `pynvml.nvmlInit()` is called; a device handle is obtained for the target GPU
- A `_MonitorThread` daemon is created but not yet started
- Three `RunningTimer` objects are created, one per phase (forward, backward, optimizer) — `gflownet_stats.py:177-181`
- The `phase` parameter (default `"all"`) controls which hooks are active

The `phase` parameter is critical. When set to `"forward"`, only `start_forward` / `stop_forward` call `torch.cuda.synchronize()` and record times. `start_step` / `stop_step`, `start_backward` / `stop_backward`, and `start_optimizer_step` / `stop_optimizer_step` are all no-ops. This allows phase-isolated timing with minimal additional synchronization overhead.

---

### 5a. GPU / CPU / Memory Timeline

**Purpose**: Continuous time-series of hardware utilization for the full training duration.

**Collected by**: `_MonitorThread` — `src/trainer/stats/gflownet_stats.py:128`

**How it works**: A daemon thread is started at `start_train()` (`gflownet_stats.py:190-192`) and stopped at `stop_train()` (`gflownet_stats.py:194-196`). On each iteration of its loop (`gflownet_stats.py:141-157`) it calls:

| Metric | API call | Library |
|---|---|---|
| GPU utilization (%) | `pynvml.nvmlDeviceGetUtilizationRates(handle).gpu` | `pynvml` |
| GPU memory used (MB) | `pynvml.nvmlDeviceGetMemoryInfo(handle).used / (1024*1024)` | `pynvml` |
| Cumulative GPU energy (mJ) | `pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)` | `pynvml` |
| CPU utilization (%) | `psutil.cpu_percent(interval=None)` | `psutil` |
| Timestamp | `time.perf_counter()` | Python stdlib |

After each sample the thread sleeps for `poll_interval_s` seconds (set to `poll_interval_ms / 1000.0`, default 500 ms) using `threading.Event.wait()` (`gflownet_stats.py:157`). All samples are held in memory in `self.samples` and written to disk only at the end of training.

**NVML resolution notes**:
- `nvmlDeviceGetUtilizationRates`: returns an average over 1/6 to 1 second. A single GFlowNet step (~25–100 ms) may fall entirely within one averaging window, making per-step utilization unresolvable.
- `nvmlDeviceGetTotalEnergyConsumption`: the counter updates every ~100 ms on the Slurm nodes. At 500 ms polling, approximately 5 counter updates occur between samples.
- `nvmlDeviceGetMemoryInfo`: instantaneous value, no averaging.

**Output file**: `run_N_timeline.csv` — written by `_write_timeline()` at `gflownet_stats.py:270`

| Column | Type | Description |
|---|---|---|
| `elapsed_s` | float | Seconds since `start_train()` was called (`ts - self._train_start_ts`) |
| `gpu_util_pct` | float | GPU compute utilization (0–100), or NaN on NVML error |
| `gpu_mem_used_mb` | float | GPU memory used in megabytes, or NaN on NVML error |
| `cpu_util_pct` | float | System-wide CPU utilization (0–100) |
| `energy_mj` | float | GPU energy consumed **since training started**, in millijoules. Computed by subtracting the first sample's raw NVML counter from all subsequent values — so `energy_mj=0` at the first sample and increases monotonically. |

---

### 5b. Phase Timing Bars

**Purpose**: Average and standard deviation of wall-clock time for each training phase (forward, backward, optimizer), measured with GPU synchronization.

**Collected by**: Three `RunningTimer` objects — `gflownet_stats.py:177-181`

**`RunningTimer`** is defined in `src/trainer/stats/utils.py:106`. It wraps `time.perf_counter_ns()` (nanosecond resolution) and accumulates all per-phase durations into a `RunningStat` object (`utils.py:44`) that stores the full history list.

**Synchronization pattern** (example for forward pass, `gflownet_stats.py:212-220`):

```python
def start_forward(self) -> None:
    if self._phase in ("all", "forward"):
        torch.cuda.synchronize(self._device)   # flush GPU queue before timestamp
        self._timers["forward"].start()         # records time.perf_counter_ns()

def stop_forward(self) -> None:
    if self._phase in ("all", "forward"):
        torch.cuda.synchronize(self._device)   # wait for GPU to finish before timestamp
        self._timers["forward"].stop()          # records delta in nanoseconds
```

The identical pattern applies to backward (`gflownet_stats.py:225-240`) and optimizer (`gflownet_stats.py:232-240`). This matches the synchronization pattern specified in the course notes exactly.

**Phase guard logic**: Each hook checks `self._phase in ("all", "<phase_name>")`. Phase-isolated runs activate exactly two `torch.cuda.synchronize()` calls per step (one start, one stop) for the targeted phase. The `finegrained_all` runs (`phase="all"`) activate all 8 synchronize calls per step (2 per phase × 3 phases + 2 for the step boundaries), which is needed for CUDA-accurate step timestamps and canonical combined timelines.

**Output file**: `run_N_phase_timing.csv` — written by `_write_phase_timing()` at `gflownet_stats.py:279`

| Column | Type | Description |
|---|---|---|
| `phase` | str | Phase name: `forward`, `backward`, or `optimizer` |
| `mean_ms` | float | Mean duration in milliseconds across all steps, or NaN if n=0 |
| `std_ms` | float | Sample standard deviation in milliseconds, or NaN if n<2 |
| `n` | int | Number of steps timed |

In a phase-isolated run (e.g., `phase="forward"`), only the `forward` row will have data. The `backward` and `optimizer` rows will show `NaN` with `n=0`. The three per-phase CSVs for a given batch size must be combined in analysis to construct a complete set of bars.

---

### 5c. Per-Step Energy (Inferred)

**Purpose**: Estimate the GPU energy consumed during each individual training step by interpolating the coarse NVML timeline.

**Collected by**: `_write_step_energy()` — `src/trainer/stats/gflownet_stats.py:296`

**How it works**: Step timestamps (start and end `perf_counter()` values) are recorded in `self._step_ts` by `start_step()` and `stop_step()` — these run unconditionally in all finegrained modes. For each step, the method linearly interpolates the `energy_mj` timeline (relative to training start) at the step's start and end timestamps and reports the difference as the step's inferred energy.

**Synchronization note**: In phase-isolated mode (`phase="forward"` etc.), `start_step()` / `stop_step()` do not call `torch.cuda.synchronize()`. Step boundary timestamps therefore include CPU-side DataLoader wait time rather than pure GPU compute boundaries. For energy inference by interpolation this is acceptable — the NVML timeline has 500 ms resolution, far coarser than any step boundary precision difference. In `phase="all"` mode, both `start_step()` and `stop_step()` include a `cuda.synchronize()` call, giving CUDA-accurate step boundaries.

**Output file**: `run_N_step_energy.csv` — produced for all finegrained runs (both phase-isolated and `phase="all"`)

| Column | Type | Description |
|---|---|---|
| `step` | int | Step index (0-based) |
| `start_ts` | float | `perf_counter()` timestamp at step start |
| `end_ts` | float | `perf_counter()` timestamp at step end |
| `duration_s` | float | Step wall-clock duration in seconds |
| `inferred_energy_mj` | float | Energy delta inferred from NVML timeline interpolation |

---

### 5d. Loss Per Step

**Purpose**: Track the Trajectory Balance loss value at each training step.

**Collected by**: `log_loss()` — `gflownet_stats.py:244`. Called from `model.py:254` with `loss.detach()` after each step completes.

**What is logged**: `loss.item()` — the scalar float value of the TB loss tensor, detached from the computation graph.

**Output file**: `run_N_losses.csv` — written by `_write_losses()` at `gflownet_stats.py:329`

| Column | Type | Description |
|---|---|---|
| `step` | int | Step index (0-based) |
| `loss` | float | Trajectory Balance loss value |

---

### 5e. Reward Per Step

**Purpose**: Track the mean molecule reward per step (predicted SEH binding affinity).

**Collected by**: `log_reward()` — `gflownet_stats.py:247`. Called from `model.py:255` with `info.get("reward", 0.0)` after each step.

**Output file**: `run_N_rewards.csv` — written by `_write_rewards()` at `gflownet_stats.py:338`. Only written if `self._rewards` is non-empty.

| Column | Type | Description |
|---|---|---|
| `step` | int | Step index (0-based) |
| `reward` | float | Mean predicted SEH binding affinity for the batch |

---

## 6. Legacy `codecarbon` TrainerStats

A separate, more granular CodeCarbon-based stats class exists at `src/trainer/stats/codecarbon.py:130` (`CodeCarbonStats`). It is registered under `trainer_stats_name = "codecarbon"` and is available via `--trainer_stats codecarbon`. It is **not used** in the GFlowNet experiments described by the experiment script.

It differs from the energy mode in `gflownet_stats.py` in several ways:
- Uses three separate `OfflineEmissionsTracker` instances: one for end-to-end, one in task mode for per-step, one in task mode for per-substep (forward/backward/optimizer)
- Calls `torch.cuda.synchronize()` around every phase boundary
- `measure_power_secs=0.1` (100 ms polling — faster than the 500 ms guideline)
- Intentionally disables `psutil` (`codecarbon.core.cpu.is_psutil_available = lambda: False` at line 20) to force CodeCarbon to use a constant CPU power model rather than a dynamic one

This class is retained in the codebase as a reference implementation and was the basis for the GFlowNet-specific stats.

---

## 7. Experiment Script Configuration

All GFlowNet experiments are driven by `scripts/run_experiments_job.sh`. The relevant settings:

| Parameter | Value | CLI flag |
|---|---|---|
| Batch sizes | 256, 128, 64 | `--model_configs.gflownet.batch_size` |
| Step cap | 10,000 | `--model_configs.gflownet.num_training_steps` |
| Duration cap | 300 s (5 minutes) | `--model_configs.gflownet.max_duration_s` |
| Runs per configuration | 3 | Loop `seq 0 2` |
| Seed | Run index (0, 1, 2) | `--model_configs.gflownet.seed` |
| NVML poll interval | 500 ms | `--trainer_stats_configs.gflownet.poll_interval_ms 500` |

**Experiment matrix**:
- `timing` mode: 3 batch sizes × 3 runs = 9 runs
- `energy` mode: 3 batch sizes × 3 runs = 9 runs
- `finegrained` per-phase: 3 batch sizes × 3 phases × 3 runs = 27 runs
- `finegrained phase=all` (canonical): 3 batch sizes × 3 runs = 9 runs

**Results directory structure**:
```
results/
  bs256/
    run_0_timing.csv, run_1_timing.csv, run_2_timing.csv
    run_0_energy_cc.csv, run_1_energy_cc.csv, run_2_energy_cc.csv
    phase_forward/
      run_0_timeline.csv, run_0_phase_timing.csv, run_0_step_energy.csv, run_0_losses.csv
      run_1_..., run_2_...
    phase_backward/
      ...
    phase_optimizer/
      ...
    finegrained_all/
      run_0_timeline.csv, run_0_phase_timing.csv, run_0_step_energy.csv, run_0_losses.csv
      run_1_..., run_2_...
  bs128/
    ...
  bs64/
    ...
```

---

## 8. Libraries Reference

| Library | Version constraint | Used for |
|---|---|---|
| `time` (stdlib) | — | `perf_counter()` and `perf_counter_ns()` for wall-clock timestamps |
| `threading` (stdlib) | — | `_MonitorThread` daemon thread; `threading.Event` for sleep-and-stop |
| `csv` (stdlib) | — | Writing all output CSV files (no external dependency) |
| `torch` | project requirement | `torch.cuda.synchronize()` for GPU/CPU synchronization; tensor operations for mean/std computation |
| `pynvml` | project requirement | NVML bindings for GPU utilization, memory, and energy counter |
| `psutil` | project requirement | System-wide CPU utilization percentage |
| `codecarbon` | project requirement | High-level energy and carbon tracking (energy mode); NVML + CPU + RAM power aggregation |
| `pandas` | project requirement | Used inside `SimpleFileOutput.to_csv()` and `CodeCarbonStats.log_stats()` |

**NVML API calls and their semantics**:

| Function | Update rate | Returns |
|---|---|---|
| `nvmlDeviceGetUtilizationRates` | 1/6 to 1 second average | Struct with `.gpu` (compute %) and `.memory` (memory controller %) |
| `nvmlDeviceGetMemoryInfo` | Instantaneous | Struct with `.used`, `.free`, `.total` in bytes |
| `nvmlDeviceGetTotalEnergyConsumption` | ~100 ms on Slurm nodes | Monotonically increasing 64-bit counter in millijoules since driver reload |

---

## 9. Requirements Validation

Requirements source: `/Users/danielarturi/Desktop/COMP_597_Analysis/analysis_instructions.txt`

### Terminology

> *"Step defined as a single parameter update of the model, consisting of: Forward pass on one batch, Backward pass (gradient computation), Optimizer update. The bullet points above will be referred to as 'Phases' of the algorithm."*

The codebase uses "step" and "phase" consistently with this definition. Hook names match: `start_step`, `start_forward`, `start_backward`, `start_optimizer_step`.

### Experiment Duration and Repetition

> *"Please run each experiment for a total of 5 minutes... run each 5 minute experiment 3 times."*

**Met**: `MAX_DURATION_S=300` (5 minutes) enforced via a timer thread (`model.py:161-167`). `NUM_RUNS=3` with loop index as seed.

**Gap**: The requirement says "average the metrics across the 3 runs in your timelines." The implementation produces 3 separate raw CSV files per configuration. No averaging logic exists in the measurement code; this must be performed externally in the analysis notebook.

### Batch Sizes

> *"figure out the maximum batch size you could achieve that is a power of 2... run with the max batch size and progressively decreasing batch sizes... for 3 different batch size values."*

**Met**: `BATCH_SIZES=(256 128 64)` — three powers of 2, each half the previous.

### Experiment A: End-to-End Timing

> *"An end-to-end time measurement of your model training WITHOUT any other measurements."*

**Met**: `timing` mode activates only two hooks (`start_train` / `stop_train`) with no per-step or NVML overhead. Output is a single elapsed time value.

### Experiment B: End-to-End Energy

> *"An end-to-end energy measurement to see the overhead of code carbon if only one energy measurement is taken for the entire duration of the experiment."*

**Met**: `energy` mode wraps the entire training run in a single `OfflineEmissionsTracker`. CodeCarbon internally polls every 1 second (`measure_power_secs=1.0`), which is less frequent than the 500 ms guideline maximum and is appropriate for a coarse end-to-end measurement.

### Experiment C: Fine-Grained Timelines

> *"timelines of GPU use, CPU use, and GPU memory for the entire duration of the experiment (one set of timelines per batch size)."*

**Met**: The `_MonitorThread` correctly collects GPU utilization, GPU memory, and CPU utilization at 500 ms intervals across the full training duration. The `finegrained_all` runs (one per batch size per run count) provide canonical combined timelines with all three phases active simultaneously, stored in `results/bs{N}/finegrained_all/`. These are the representative timelines for analysis. Phase-isolated runs also produce timelines, but their primary purpose is accurate per-phase timing bars.

### Experiment C: Phase Timing Bars

> *"bars that show the average time per phase (forward/backward/optimizer)... The time for each phase should be measured separately."*

**Met in principle**: Phase-isolated finegrained runs measure each phase with only that phase's CUDA synchronization active. Mean and standard deviation over all steps are written to `run_N_phase_timing.csv`.

**Gap**: The bars for a given batch size must be assembled by combining three separate CSVs from three different training executions (one per phase). Each execution trains the model independently with a different random trajectory sequence — the forward timing comes from a different run than the backward timing.

### CUDA Synchronization

> *"torch.cuda.synchronize() before first timestamp... torch.cuda.synchronize() before second timestamp."*

**Met exactly**: Every `start_<phase>()` and `stop_<phase>()` calls `torch.cuda.synchronize(self._device)` before the timer call, matching the professor's code example.

### Energy Polling Interval

> *"make sure energy is only measured every 500 msec (to aim for at least 5 energy counter updates). The energy per step can be inferred from the coarser value."*

**Polling interval met**: `poll_interval_ms=500` hardcoded in the experiment script; at ~100 ms NVML counter update rate, each sample spans ~5 updates.

**Inference met**: Per-step energy inference is produced for all finegrained runs. `_write_step_energy()` no longer requires `phase="all"` — it runs whenever step timestamps and monitor samples are available, which is the case in every finegrained run. CUDA-synced step boundaries are available from the `finegrained_all` runs.

### Overhead Check

> *"ensure that when you collect metrics, you do not increase the workload end-to-end time by more than about 5%."*

**Not automated**: The `timing` and `finegrained` modes produce separate CSVs that can be compared manually. No code computes or asserts the overhead ratio. The comparison is also complicated by the fact that the relevant overhead to check (phase-isolated, 2 CUDA syncs/step) differs from the overhead of a potential `phase="all"` run (8 CUDA syncs/step).

---

## 10. Known Gaps and Caveats

### Unaccounted GPU Work Between Phase Hooks

Three GPU operations execute outside all phase timers:

1. **Gradient clipping** (`clip_grad_callback`) — between `stop_backward()` and `start_optimizer_step()` at `model.py:271–273`
2. **EMA update of `sampling_model`** — after `stop_optimizer_step()` at `model.py:286–288`
3. **`self.algo.step()`** (algorithm bookkeeping) — after `stop_optimizer_step()`, before `stop_step()` at `model.py:233`

The reported phase times (forward + backward + optimizer) will sum to less than the step time. The gap size depends on model size and batch size but is structurally present in every run.

### Phase Bars Combine Data From Different Executions

The forward, backward, and optimizer phase times reported for a given batch size come from three independent training runs, not three phases of the same run. RNG non-determinism from CUDA means the workload characteristics may differ between the forward-phase run and the backward-phase run even when the same seed is used. The `finegrained_all` runs provide all three phases from a single execution as a cross-check.

### Averaging Across Runs Not Implemented

Three raw CSVs are produced per configuration. All averaging, alignment, and aggregation must be done externally in the analysis notebook.
