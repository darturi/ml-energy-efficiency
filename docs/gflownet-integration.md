# GFlowNet Codebase Explanation

## Overview

The GFlowNet integration consists of eight files organised into three layers:

- **Config layer** — defines CLI arguments and default values
- **Stats layer** — defines the measurement interface and the three concrete measurement modes
- **Model/Trainer layer** — contains the GFlowNet training loop with measurement hooks injected

The design follows the project's auto-discovery pattern: no existing file is modified to add GFlowNet support. Each file registers itself by placing a known attribute or class in the right location.

---

## File Reference

---

### `src/config/models/gflownet/config.py`

**Purpose:** Declares all CLI flags that control GFlowNet training behaviour. The `ModelConfig` class is discovered automatically by the config system and its fields become `--model_configs.gflownet.<name>` CLI arguments.

**Class:** `ModelConfig(_BaseConfig)`

| Attribute | CLI flag | Default | Description |
|---|---|---|---|
| `_arg_num_training_steps` | `--model_configs.gflownet.num_training_steps` | 5000 | Hard cap on training steps |
| `_arg_lr_decay` | `--model_configs.gflownet.lr_decay` | 20000 | LR decay schedule length |
| `_arg_num_workers` | `--model_configs.gflownet.num_workers` | 0 | DataLoader worker processes for parallel molecule sampling |
| `_arg_batch_size` | `--model_configs.gflownet.batch_size` | 64 | Trajectories sampled per step |
| `_arg_use_replay` | `--model_configs.gflownet.use_replay` | 0 | Experience replay buffer toggle |
| `_arg_checkpoint_every` | `--model_configs.gflownet.checkpoint_every` | 1000 | Checkpoint frequency |
| `_arg_seed` | `--model_configs.gflownet.seed` | 0 | Seed for torch, numpy, random, and gflownet RNG |
| `_arg_max_duration_s` | `--model_configs.gflownet.max_duration_s` | 0.0 | Wall-time cap in seconds (0 = disabled) |

---

### `src/config/trainer_stats/gflownet/config.py`

**Purpose:** Declares CLI flags that control measurement behaviour for the gflownet stats backend. Discovered automatically; fields become `--trainer_stats_configs.gflownet.<name>` arguments.

**Module-level attribute:** `config_name = "gflownet"` — used by the config system to associate this config with the `gflownet` trainer stats.

**Class:** `TrainerStatsConfig(_BaseConfig)`

| Attribute | CLI flag | Default | Description |
|---|---|---|---|
| `_arg_mode` | `--trainer_stats_configs.gflownet.mode` | `"timing"` | Measurement mode: `timing`, `energy`, or `finegrained` |
| `_arg_output_dir` | `--trainer_stats_configs.gflownet.output_dir` | `"./gflownet_stats"` | Directory where CSV files are written |
| `_arg_run_num` | `--trainer_stats_configs.gflownet.run_num` | 0 | Run index used in output filenames |
| `_arg_project_name` | `--trainer_stats_configs.gflownet.project_name` | `"comp597-gflownet"` | CodeCarbon project name (energy mode only) |
| `_arg_poll_interval_ms` | `--trainer_stats_configs.gflownet.poll_interval_ms` | 500.0 | NVML/CPU polling interval in ms (finegrained mode only) |
| `_arg_phase` | `--trainer_stats_configs.gflownet.phase` | `"all"` | Which phase to synchronise: `all`, `forward`, `backward`, or `optimizer` |

---

### `src/trainer/stats/base.py`

**Purpose:** Defines the abstract interface that every stats implementation must satisfy. Any class passed as a `stats` object to a trainer must be a subclass of `TrainerStats`. The flag `_TRAINER_STATS_AUTO_DISCOVERY_IGNORE = True` prevents the auto-discovery system from treating this file as a concrete stats implementation.

**Abstract class:** `TrainerStats(ABC)`

All methods are abstract and must be implemented (as no-ops if not needed):

| Method | Called by trainer | When |
|---|---|---|
| `start_train()` | At the very start of training | Before the first step |
| `stop_train()` | At the very end of training | After the last step |
| `start_step()` | At the start of each training iteration | Before forward |
| `stop_step()` | At the end of each training iteration | After optimizer |
| `start_forward()` | Immediately before the forward pass | Before `compute_batch_losses` |
| `stop_forward()` | Immediately after the forward pass | After `compute_batch_losses` |
| `start_backward()` | Immediately before `loss.backward()` | — |
| `stop_backward()` | Immediately after `loss.backward()` | — |
| `start_optimizer_step()` | Immediately before `opt.step()` | — |
| `stop_optimizer_step()` | Immediately after `opt.step()` | — |
| `start_save_checkpoint()` | Before writing a checkpoint | — |
| `stop_save_checkpoint()` | After writing a checkpoint | — |
| `log_loss(loss)` | After each step | Records the scalar loss |
| `log_reward(reward)` | After each step | Records the mean reward |
| `log_step()` | After `stop_step` | Flush any per-step state |
| `log_stats()` | After `stop_train` | Write all accumulated data to disk |

---

### `src/trainer/stats/utils.py`

**Purpose:** Provides reusable accumulator primitives used by stats implementations. The flag `_TRAINER_STATS_AUTO_DISCOVERY_IGNORE = True` prevents auto-discovery from treating this as a stats backend.

**Classes:**

**`RunningAverage`**
- Maintains an online running mean without storing the full history.
- `update(value)` — incorporates a new value into the running mean.
- `get()` — returns the current mean.

**`RunningStat`**
- Wraps `RunningAverage` and also stores the complete `history` list.
- `update(value)` — appends to history and updates the running average.
- `get_average()` — returns the current mean.
- `get_last()` — returns the most recently recorded value.
- `log_analysis()` — prints mean and quantiles (0.001 through 0.999) to stdout, dividing by 1e6 (nanoseconds → milliseconds convention used internally).

**`RunningTimer`**
- High-resolution wall-clock timer backed by `time.perf_counter_ns()`.
- Stores all measurements in a `RunningStat` (`self.stat`), making the full history available.
- `start()` — records the start timestamp.
- `stop()` — computes the elapsed nanoseconds and feeds it into `self.stat`.
- `get_last()`, `get_average()`, `log_analysis()` — delegate to `self.stat`.

**`RunningEnergy`**
- Per-phase GPU energy counter using NVML (`pynvml.nvmlDeviceGetTotalEnergyConsumption`).
- Stores all delta-energy measurements (in mJ) in a `RunningStat`.
- `start()` — snapshots the GPU's cumulative energy counter.
- `stop()` — computes the delta since `start()` and stores it.
- `get_last()`, `get_average()`, `log_analysis()` — delegate to `self.stat`.

---

### `src/trainer/stats/__init__.py`

**Purpose:** Entry point for the stats subsystem. Runs auto-discovery at import time to find all concrete stats backends, then exposes a factory function used by `gflownet_init` to construct the correct stats object for a given run.

**Auto-discovery:** At import, calls `auto_discovery.register(...)` scanning `src/trainer/stats/` for Python modules that define a `construct_trainer_stats` function. The result is stored in `_TRAINER_STATS_CONSTRUCTORS` — a dict mapping the stats name (e.g. `"gflownet"`) to its constructor function. Modules that set `_TRAINER_STATS_AUTO_DISCOVERY_IGNORE = True` (like `base.py` and `utils.py`) are skipped.

**Functions:**

`init_from_conf(conf, **kwargs) -> TrainerStats`
- Looks up `conf.trainer_stats` in `_TRAINER_STATS_CONSTRUCTORS`.
- Calls the matching constructor, forwarding `conf` and any extra keyword arguments (e.g. `device=device`).
- Raises if the name is not found.

`get_available_trainer_stats() -> List[str]`
- Returns the list of discovered stats backend names.

---

### `src/trainer/stats/gflownet_stats.py`

**Purpose:** Provides the three concrete measurement backends for GFlowNet. Discovered by the auto-discovery system via `trainer_stats_name = "gflownet"` and `construct_trainer_stats`.

**Module-level:**
- `trainer_stats_name = "gflownet"` — registration key used by `__init__.py`.

**`construct_trainer_stats(conf, **kwargs) -> TrainerStats`**
Factory function. Reads `conf.trainer_stats_configs.gflownet.mode` and returns one of the three implementations below. Passes `device` from `kwargs` to `_GFlowNetFineGrainedStats`.

---

**`_BaseGFlowNetStats(TrainerStats)`**
Implements every abstract method as a no-op. Concrete subclasses inherit from this and override only the methods they need.

---

**`_GFlowNetTimingStats(_BaseGFlowNetStats)`** — mode `"timing"`

Measures total training wall time only. No GPU interaction, no per-step overhead.

| Method | Behaviour |
|---|---|
| `start_train()` | Records `time.perf_counter()` into `self._start` |
| `stop_train()` | Records `time.perf_counter()` into `self._end` |
| `log_stats()` | Writes `run_<N>_timing.csv` with a single column `elapsed_s` |

---

**`_GFlowNetEnergyStats(_BaseGFlowNetStats)`** — mode `"energy"`

Wraps the entire training run with a CodeCarbon `OfflineEmissionsTracker`. All energy attribution is done by CodeCarbon internally.

| Method | Behaviour |
|---|---|
| `__init__` | Constructs the `OfflineEmissionsTracker` with a `SimpleFileOutput` handler targeting `run_<N>_energy_cc.csv` |
| `start_train()` | Calls `self._tracker.start()` |
| `stop_train()` | Calls `self._tracker.stop()`, which flushes the CSV |
| `log_stats()` | Logs confirmation message only (CodeCarbon already wrote the file) |

---

**`_GFlowNetFineGrainedStats(TrainerStats)`** — mode `"finegrained"`

The most detailed measurement backend. Combines CUDA-synchronised phase timers with a background NVML/CPU polling thread.

**`__init__(conf, device, phase="all")`**
- Initialises NVML and obtains a device handle.
- Creates a `_MonitorThread` (the background polling thread).
- Creates three `RunningTimer` instances keyed by `"forward"`, `"backward"`, `"optimizer"`.
- `self._phase` controls which phases activate their `cuda.synchronize` calls.

**`_MonitorThread(threading.Thread)`** — inner helper class
- Daemon thread that polls at `poll_interval_s` intervals.
- Each sample records: `(perf_counter timestamp, gpu_util_pct, gpu_mem_used_mb, cpu_util_pct, raw_energy_mj)` where `raw_energy_mj` is the absolute NVML counter (baseline subtraction happens at write time in `_write_timeline()`).
- `run()` — main loop; calls NVML and `psutil.cpu_percent` and appends to `self.samples`.
- `stop()` — sets the stop event and joins.

**Phase hook methods** — each guard on `self._phase`:

| Method | Active when `self._phase` is | Behaviour |
|---|---|---|
| `start_forward()` | `"all"` or `"forward"` | `cuda.synchronize()` then `timer["forward"].start()` |
| `stop_forward()` | `"all"` or `"forward"` | `cuda.synchronize()` then `timer["forward"].stop()` |
| `start_backward()` | `"all"` or `"backward"` | `cuda.synchronize()` then `timer["backward"].start()` |
| `stop_backward()` | `"all"` or `"backward"` | `cuda.synchronize()` then `timer["backward"].stop()` |
| `start_optimizer_step()` | `"all"` or `"optimizer"` | `cuda.synchronize()` then `timer["optimizer"].start()` |
| `stop_optimizer_step()` | `"all"` or `"optimizer"` | `cuda.synchronize()` then `timer["optimizer"].stop()` |
| `start_step()` | always (sync only in `"all"`) | Records step start timestamp; `cuda.synchronize()` only when `phase="all"` |
| `stop_step()` | always (sync only in `"all"`) | Appends `(start, end)` to `self._step_ts`; `cuda.synchronize()` only when `phase="all"` |

**Logging methods:**
- `log_loss(loss)` — appends `loss.item()` to `self._losses`.
- `log_reward(reward)` — appends `float(reward)` to `self._rewards`.

**`log_stats()`** — called once after training ends; writes five CSV files:

| File | Content | Written when |
|---|---|---|
| `run_<N>_timeline.csv` | One row per NVML poll: `elapsed_s, gpu_util_pct, gpu_mem_used_mb, cpu_util_pct, energy_mj` (energy relative to training start) | Always |
| `run_<N>_phase_timing.csv` | One row per phase: `phase, mean_ms, std_ms, n` | Always (nan if no data for a phase) |
| `run_<N>_step_energy.csv` | One row per step: `step, start_ts, end_ts, duration_s, inferred_energy_mj` (energy linearly interpolated from NVML timeline) | Whenever step timestamps and monitor samples are available (all finegrained modes) |
| `run_<N>_losses.csv` | One row per step: `step, loss` | Always |
| `run_<N>_rewards.csv` | One row per step: `step, reward` | Only if rewards were logged |

---

### `src/trainer/base.py`

**Purpose:** Abstract base class for all framework trainers. Defines the training loop structure and the three phases that must be implemented by every concrete trainer. Calls stats hooks at the correct points so implementations do not have to think about measurement.

**Abstract class:** `Trainer(ABC)`

**Constructor:** `__init__(model, loader, device, stats, enable_checkpointing, checkpoint_frequency)`
- Stores all parameters as instance attributes.
- Default `stats` is `NOOPTrainerStats()` (a no-op implementation).

**Abstract methods** — must be implemented by every subclass:

| Method | Contract |
|---|---|
| `forward(i, batch, model_kwargs) -> Tensor` | Run the model's forward pass; return the loss |
| `backward(i, loss)` | Run `loss.backward()` |
| `optimizer_step(i)` | Call `opt.step()` and `opt.zero_grad()` |

**Concrete methods:**

`step(i, batch, model_kwargs) -> (loss, optional_str)`
- Calls `process_batch` to move data to device.
- Calls stats hooks around each phase in order:
  1. `stats.start_forward()` → `forward()` → `stats.stop_forward()`
  2. `stats.start_backward()` → `backward()` → `stats.stop_backward()`
  3. `stats.start_optimizer_step()` → `optimizer_step()` → `stats.stop_optimizer_step()`

`train(model_kwargs)`
- Iterates over `self.loader` with a tqdm progress bar.
- Calls `stats.start_train()` before the loop; `stats.stop_train()` and `stats.log_stats()` after.
- Per iteration: calls `stats.start_step()`, `step()`, `stats.stop_step()`, conditionally `save_checkpoint()`, `stats.log_loss()`, `stats.log_step()`.

`checkpoint_dict(i)`, `save_checkpoint(i)`, `should_save_checkpoint(i)`, `checkpoint_path(i)`
- Support optional model checkpointing during training.

**Note:** `GFlowNetTrainer` inherits from `Trainer` but overrides `train()` entirely. The abstract methods `forward`, `backward`, and `optimizer_step` all raise `NotImplementedError` because GFlowNet's training loop is managed internally by `InstrumentedSEHFragTrainer`.

---

### `src/models/gflownet/model.py`

**Purpose:** Contains all GFlowNet-specific training logic. Provides the `gflownet_init` function (the model auto-discovery entry point), the `GFlowNetTrainer` wrapper class, and the `InstrumentedSEHFragTrainer` subclass that injects stats hooks into GFlowNet's internal loop.

---

**`GFlowNetTrainer(Trainer)`**

Adapts GFlowNet to the framework `Trainer` interface. Its sole purpose is to call `gfn_trainer.run()` inside `train()` with the stats lifecycle wrapped around it.

| Method | Behaviour |
|---|---|
| `__init__(gfn_trainer, model, device, stats, num_steps)` | Passes a dummy `DataLoader` to `Trainer.__init__` (never used); stores `gfn_trainer` |
| `forward`, `backward`, `optimizer_step` | All raise `NotImplementedError` — these phases are handled inside `InstrumentedSEHFragTrainer` |
| `train(model_kwargs)` | Calls `stats.start_train()`, then `gfn_trainer.run()`, then `stats.stop_train()` and `stats.log_stats()` in a `finally` block. Catches `_TimeLimitReached` and `KeyboardInterrupt` cleanly |

---

**`InstrumentedSEHFragTrainer(SEHFragTrainer)`** — defined inside `gflownet_init`

Subclasses GFlowNet's `SEHFragTrainer`. Rather than replacing `run()`, it overrides the two methods that `run()` calls per step, injecting stats hooks at the correct granularity.

| Method | Behaviour |
|---|---|
| `__init__(config, stats, max_duration_s)` | Stores `self._stats` and `self._max_duration_s`; calls `super().__init__` |
| `run()` | Starts an optional `threading.Timer` that sends `SIGINT` after `max_duration_s` seconds, then delegates to `super().run()`. The timer is always cancelled in `finally` |
| `setup_task()` | Overrides to pass `_identity` as `wrap_model` to `SEHTask` instead of the un-picklable `self._wrap_for_mp` bound method |
| `build_training_data_loader()` | Applies `_wrap_for_mp` to the SEH reward model just before building the DataLoader, after `setup()` has finished calling `compute_flat_rewards` directly |
| `_make_data_loader(src)` | Constructs the DataLoader with `multiprocessing_context='fork'` to allow worker processes to inherit DataSource closures that are not picklable under forkserver/spawn |
| `train_batch(batch, epoch_idx, batch_idx, train_it)` | Per-step hook: wraps `compute_batch_losses` (float32) in `start/stop_forward`; calls the overridden `step(loss)` for backward+optimizer; wraps the whole thing in `start/stop_step`; calls `log_loss`, `log_reward`, `log_step` |
| `step(loss)` | Per-step hook: wraps `loss.backward()` in `start/stop_backward`; wraps `opt.step()` + `opt_Z.step()` + scheduler steps in `start/stop_optimizer_step` |

**`gflownet_init(conf, dataset) -> (GFlowNetTrainer, None)`**

The auto-discovery entry point called by `launch.py`. Performs the following in order:

1. Adds `gflownet_lib/src` to `sys.path` so GFlowNet internals are importable.
2. Sets seeds on `random`, `numpy`, `torch`, and CUDA.
3. Builds a `gfn_config` (`gflownet.config.Config`) from `conf.model_configs.gflownet`.
4. Calls `trainer_stats_module.init_from_conf(conf, device=device)` to construct the stats object.
5. Defines `InstrumentedSEHFragTrainer` as a local class (so it can close over the already-imported `SEHFragTrainer`).
6. Instantiates `InstrumentedSEHFragTrainer` with the config, stats object, and time limit.
7. Wraps it in a `GFlowNetTrainer` and returns it.

---

## File Interaction Map

```
launch.py
  │
  ├─ reads CLI args via config system
  │    ├─ src/config/models/gflownet/config.py    (ModelConfig)
  │    └─ src/config/trainer_stats/gflownet/config.py  (TrainerStatsConfig)
  │
  └─ calls gflownet_init(conf, dataset)
       │                                [src/models/gflownet/model.py]
       │
       ├─ trainer_stats_module.init_from_conf(conf, device=device)
       │    │                            [src/trainer/stats/__init__.py]
       │    │
       │    ├─ looks up "gflownet" in _TRAINER_STATS_CONSTRUCTORS
       │    │    (populated at import time by auto_discovery.register)
       │    │
       │    └─ calls construct_trainer_stats(conf, device=device)
       │         │                          [src/trainer/stats/gflownet_stats.py]
       │         │
       │         ├─ reads conf.trainer_stats_configs.gflownet.mode
       │         └─ returns one of:
       │              _GFlowNetTimingStats(conf)
       │              _GFlowNetEnergyStats(conf)
       │              _GFlowNetFineGrainedStats(conf, device, phase)
       │                   └─ uses RunningTimer × 3  [src/trainer/stats/utils.py]
       │                      and _MonitorThread (NVML + psutil)
       │
       ├─ constructs InstrumentedSEHFragTrainer(gfn_config, stats, max_duration_s)
       │    │        [defined inside gflownet_init, subclasses SEHFragTrainer]
       │    │
       │    └─ holds a reference to stats (as self._stats)
       │
       └─ returns GFlowNetTrainer(gfn_trainer, model, device, stats, num_steps)
            │    [src/models/gflownet/model.py, subclasses src/trainer/base.py]
            │
            └─ at training time:
                 GFlowNetTrainer.train()
                   stats.start_train()
                   gfn_trainer.run()           ← SEHFragTrainer's loop
                     └─ per step:
                          train_batch()        ← InstrumentedSEHFragTrainer override
                            stats.start_step()
                            stats.start_forward()
                            algo.compute_batch_losses()   ← GPU forward (float32)
                            stats.stop_forward()
                            self.step(loss)    ← InstrumentedSEHFragTrainer override
                              stats.start_backward()
                              loss.backward()
                              stats.stop_backward()
                              stats.start_optimizer_step()
                              opt.step() / lr_sched.step()
                              stats.stop_optimizer_step()
                            stats.stop_step()
                            stats.log_loss()
                            stats.log_reward()
                            stats.log_step()
                   stats.stop_train()
                   stats.log_stats()           ← writes CSV files to output_dir
```

### Key Interaction Points

| Interaction | Location | What passes between |
|---|---|---|
| Config → gflownet_init | `gflownet_init` line `mc = conf.model_configs.gflownet` | `ModelConfig` instance with all training hyperparameters |
| Config → stats construction | `gflownet_init` → `init_from_conf` | Full `conf` object; stats reads `conf.trainer_stats_configs.gflownet` |
| Auto-discovery → stats factory | `src/trainer/stats/__init__.py` at import time | Scans for `construct_trainer_stats` functions; registers `"gflownet"` → `gflownet_stats.construct_trainer_stats` |
| Stats object → InstrumentedSEHFragTrainer | Passed as `stats` arg to constructor; stored as `self._stats` | The concrete stats instance (`_GFlowNetTimingStats`, `_GFlowNetEnergyStats`, or `_GFlowNetFineGrainedStats`) |
| Stats object → GFlowNetTrainer | Passed as `stats` arg and forwarded to `Trainer.__init__` | Same stats instance; used only for `start_train` / `stop_train` / `log_stats` |
| `RunningTimer` → `_write_phase_timing` | `_GFlowNetFineGrainedStats.log_stats()` reads `timer.stat.history` | List of nanosecond measurements accumulated across all steps |
| `_MonitorThread.samples` → `_write_step_energy` | `_write_step_energy` uses linear interpolation over the NVML timestamp series | List of `(ts, ..., cumulative_energy_mj)` tuples |
| `_TimeLimitReached` / `SIGINT` → training stop | `InstrumentedSEHFragTrainer.run()` sends `SIGINT` via `threading.Timer`; `GFlowNetTrainer.train()` catches it | Clean exit without losing data already accumulated in stats |
