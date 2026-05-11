# Model Explanation: `src/models/gflownet/model.py`

This document explains in depth how `model.py` works: its role within the training framework, how it wraps the `gflownet_lib` library, how stats hooks are integrated, and the series of pickling compromises required to make multiprocessing work.

---

## Table of Contents

1. [High-Level Role](#1-high-level-role)
2. [Inheritance Chains](#2-inheritance-chains)
3. [The `gflownet_init()` Entry Point](#3-the-gflownet_init-entry-point)
4. [GFlowNetTrainer: The Framework Wrapper](#4-gflownettrainer-the-framework-wrapper)
5. [InstrumentedSEHFragTrainer: The Inner Class](#5-instrumentedsehfragtrainer-the-inner-class)
   - [5a. Why It Is Defined Inside a Function](#5a-why-it-is-defined-inside-a-function)
   - [5b. The `run()` Override and Time Limit](#5b-the-run-override-and-time-limit)
   - [5c. The `train_batch()` Override and Stats Hooks](#5c-the-train_batch-override-and-stats-hooks)
   - [5d. The `step()` Override and Stats Hooks](#5d-the-step-override-and-stats-hooks)
6. [The Pickling Problem and Its Three Fixes](#6-the-pickling-problem-and-its-three-fixes)
   - [6a. Root Cause: Locally-Defined Classes and Pickle](#6a-root-cause-locally-defined-classes-and-pickle)
   - [6b. Fix 1: The `_identity` Module-Level Function](#6b-fix-1-the-_identity-module-level-function)
   - [6c. Fix 2: The `setup_task()` Override](#6c-fix-2-the-setup_task-override)
   - [6d. Fix 3: The `build_training_data_loader()` Override](#6d-fix-3-the-build_training_data_loader-override)
   - [6e. Fix 4: The `_make_data_loader()` Override and Fork Context](#6e-fix-4-the-_make_data_loader-override-and-fork-context)
7. [Call Flow: From `launch.py` to a Completed Training Step](#7-call-flow-from-launchpy-to-a-completed-training-step)
8. [Relationship with `gflownet_lib`](#8-relationship-with-gflownet_lib)
   - [8a. The Library's Class Hierarchy](#8a-the-librarys-class-hierarchy)
   - [8b. Methods Inherited Unchanged](#8b-methods-inherited-unchanged)
   - [8c. Methods Overridden in `model.py`](#8c-methods-overridden-in-modelpy)
   - [8d. The DataSource and Sampling Loop](#8d-the-datasource-and-sampling-loop)
9. [Seed and Reproducibility Setup](#9-seed-and-reproducibility-setup)
10. [Mixed Precision](#10-mixed-precision)
11. [The Two Optimizer Setup](#11-the-two-optimizer-setup)
12. [What Is Not Covered by the Stats Hooks](#12-what-is-not-covered-by-the-stats-hooks)

---

## 1. High-Level Role

`model.py` is the **adapter layer** between two entirely separate systems:

- The **training framework** (`src/trainer/base.py`, `src/trainer/stats/`, `src/config/`): a generic trainer/stats abstraction built for energy profiling that knows nothing about GFlowNets.
- The **`gflownet_lib`** library (`src/models/gflownet_lib/src/gflownet/`): a self-contained research library with its own training loop, config system, data pipeline, and model architecture.

The job of `model.py` is to make these two systems cooperate without modifying either one. It does this through three mechanisms:

1. **`GFlowNetTrainer`**: a framework `Trainer` subclass that satisfies the framework interface by delegating everything to the gflownet_lib training loop.
2. **`InstrumentedSEHFragTrainer`**: a gflownet_lib `SEHFragTrainer` subclass that injects framework stats hooks into the gflownet_lib training loop.
3. **`gflownet_init()`**: the glue function that configures both systems, wires them together, and handles all the pickling problems that arise from doing so.

---

## 2. Inheritance Chains

There are two parallel inheritance chains operating simultaneously.

**framework side**:
```
src/trainer/base.py :: Trainer  (abstract)
    └── GFlowNetTrainer         (model.py:44)
```

**gflownet_lib side**:
```
gflownet_lib/.../trainer.py :: GFNTrainer         (abstract base)
    └── online_trainer.py :: StandardOnlineTrainer  (concrete setup + step logic)
        └── tasks/seh_frag.py :: SEHFragTrainer     (SEH task setup)
            └── InstrumentedSEHFragTrainer          (model.py:143, inner class)
```

`GFlowNetTrainer` holds a reference to an `InstrumentedSEHFragTrainer` instance (`self.gfn_trainer`). It does not extend it. The two chains are connected only through this composition.

---

## 3. The `gflownet_init()` Entry Point

**Location**: `model.py:88`

This is the function registered with the framework auto-discovery system. The framework calls it with `(conf, dataset)` and expects a return value of `(Trainer, Optional[Dict])`. It is the top-level orchestrator for the entire GFlowNet setup.

It performs the following steps in order:

### 3.1 Path Setup (`model.py:89–90`)

```python
_ensure_gflownet_path()
```

`gflownet_lib` is not installed as a Python package; its `src/` directory just needs to be on `sys.path`. `_ensure_gflownet_path()` (`model.py:27`) inserts the absolute path of `src/models/gflownet_lib/src/` into `sys.path` if it is not already present.

The imports of `gflownet.*` on lines 92–94 come **after** this call. This is why `InstrumentedSEHFragTrainer` cannot be defined at module level — it inherits from `SEHFragTrainer`, which cannot be imported until the path is configured at runtime.

### 3.2 Seeding (`model.py:99–104`)

```python
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
```

Four separate random number generators are seeded using `mc.seed` (the `--model_configs.gflownet.seed` CLI value, set to the run index by the experiment script). `gfn_config.seed` is also set at line 111, which seeds the library's own internal RNG (initialized as `np.random.default_rng(seed)` inside `GFNTrainer.__init__`). CUDA non-determinism from operations like cuDNN convolution is not suppressed, so results are not fully reproducible across runs even with the same seed.

### 3.3 GFlowNet Internal Config (`model.py:106–134`)

```python
gfn_config = init_empty(Config())
```

This creates a blank GFlowNet `Config` dataclass (the library's own config system, separate from the framework's). All relevant fields are then set explicitly. Key settings:

| Line | Field | Value | Effect |
|---|---|---|---|
| 107 | `print_every` | `1` | Log every step |
| 109 | `device` | `"cuda"` or `"cpu"` | Target device |
| 113–114 | `num_training_steps` | `mc.num_training_steps` | Step cap (overridden by time limit) |
| 115 | `checkpoint_every` | `mc.checkpoint_every` | Checkpoint frequency |
| 116 | `validate_every` | `0` | Disables validation loop |
| 117 | `num_final_gen_steps` | `0` | Disables post-training generation |
| 123 | `replay.use` | `bool(mc.use_replay)` | Experience replay on/off |
| 124 | `num_workers` | `mc.num_workers` | DataLoader worker processes |
| 125 | `pickle_mp_messages` | `(mc.num_workers > 0)` | Enables pickle serialization for IPC |
| 130 | `algo.num_from_policy` | `batch_size` | Trajectories sampled per step |
| 134 | `mp_buffer_size` | `0` | Forces pickle-based IPC (Mode B) |

`mp_buffer_size=0` is important: the library supports two IPC modes for multiprocessing. Mode A uses CUDA-pinned shared memory buffers but requires a `decode()` path that is incompatible with plain `pickle.loads`. Mode B uses pure pickle serialization. Setting `mp_buffer_size=0` forces Mode B.

### 3.4 Stats Object Creation (`model.py:139`)

```python
stats = trainer_stats_module.init_from_conf(conf, device=device)
```

The framework stats factory is called here, before `InstrumentedSEHFragTrainer` is instantiated. The resulting `stats` object is passed directly into `InstrumentedSEHFragTrainer.__init__`, stored as `self._stats`, and called throughout the training loop.

### 3.5 Inner Class Definition and Instantiation (`model.py:143–293`)

`InstrumentedSEHFragTrainer` is defined as a local class inside `gflownet_init()`. Its definition spans most of the function body. It is instantiated at line 293:

```python
gfn_trainer = InstrumentedSEHFragTrainer(gfn_config, stats, mc.max_duration_s, print_config=False)
```

This call triggers the full gflownet_lib setup chain (described in Section 8).

### 3.6 Return Value (`model.py:301–308`)

```python
trainer = GFlowNetTrainer(
    gfn_trainer=gfn_trainer,
    model=gfn_trainer.model,
    device=device,
    stats=stats,
    num_steps=num_steps,
)
return trainer, None
```

`gfn_trainer.model` at this point is the fully constructed `GraphTransformerGFN` neural network (set during `setup_model()` inside the gflownet_lib setup chain). The second return value is `None` because GFlowNet does not use the framework dataset system.

---

## 4. GFlowNetTrainer: The Framework Wrapper

**Location**: `model.py:44`

This class satisfies the framework `Trainer` interface. Its purpose is minimal: it exists so the training framework's entry point (`launch.py`) can call `trainer.train()` without knowing anything about GFlowNet internals.

### Constructor (`model.py:52–59`)

```python
dummy_loader = data.DataLoader(data.TensorDataset(torch.zeros(1)), batch_size=1)
super().__init__(model=model, loader=dummy_loader, device=device, stats=stats)
```

The framework `Trainer` base class requires a `DataLoader` at construction time. GFlowNet generates its own data internally and never uses an external loader. A single-element dummy `DataLoader` is created purely to satisfy this requirement and is never used during training.

### The Three Unimplemented Methods (`model.py:62–69`)

```python
def forward(self, i, batch, model_kwargs):
    raise NotImplementedError("GFlowNet uses its own training loop via gfn_trainer.run()")

def backward(self, i, loss):
    raise NotImplementedError(...)

def optimizer_step(self, i):
    raise NotImplementedError(...)
```

The framework `Trainer` base class defines a generic training loop that calls `forward()`, `backward()`, and `optimizer_step()` in sequence. GFlowNet's training loop in `GFNTrainer.run()` does all of this internally. These three methods are therefore intentionally left unimplemented. If they were ever called, the `NotImplementedError` would surface immediately.

### The `train()` Method (`model.py:71–85`)

```python
def train(self, model_kwargs=None):
    self.stats.start_train()
    try:
        self.gfn_trainer.run()
    except (_TimeLimitReached, KeyboardInterrupt):
        logger.info("Training stopped (time limit or interrupt)")
    except Exception as e:
        logger.error(f"Training error: {e}")
        raise
    finally:
        self.gfn_trainer.terminate()
        self.stats.stop_train()
        self.stats.log_stats()
```

This is the only method that runs. The structure is:

- `stats.start_train()` fires before `run()` begins.
- `gfn_trainer.run()` is the entire gflownet_lib training loop; it blocks until training finishes.
- `_TimeLimitReached` is a sentinel exception (defined at `model.py:19`) but in practice the time limit sends `SIGINT`, which Python raises as `KeyboardInterrupt`. Both are caught here to allow clean shutdown.
- The `finally` block guarantees `terminate()`, `stop_train()`, and `log_stats()` always run, even on error. `terminate()` shuts down the DataLoader worker processes and any multiprocessing proxies.

---

## 5. InstrumentedSEHFragTrainer: The Inner Class

**Location**: `model.py:143` (defined inside `gflownet_init()`)

This class is where the actual measurement instrumentation lives. It overrides five methods from the gflownet_lib hierarchy: `run()`, `setup_task()`, `build_training_data_loader()`, `_make_data_loader()`, and `train_batch()`. It also introduces `step()` (overriding `StandardOnlineTrainer.step()`).

### 5a. Why It Is Defined Inside a Function

Python's `class` statement is an executable statement. When Python imports `model.py`, it executes only module-level code. The import `from gflownet.tasks.seh_frag import SEHFragTrainer` at line 93 cannot be at module level because `gflownet_lib/src/` is not on `sys.path` until `_ensure_gflownet_path()` runs at call time.

Defining `InstrumentedSEHFragTrainer` inside `gflownet_init()` means the class statement executes after `_ensure_gflownet_path()` has run. At that point `SEHFragTrainer` is importable and can be used as a base class.

This design decision has a direct consequence for pickling, which is covered in Section 6.

### 5b. The `run()` Override and Time Limit

**Location**: `model.py:156–172`

```python
def run(self):
    timer = None
    if self._max_duration_s > 0:
        def _send_sigint():
            logger.info("Time limit of %.0fs reached — stopping training", self._max_duration_s)
            os.kill(os.getpid(), signal.SIGINT)
        timer = threading.Timer(self._max_duration_s, _send_sigint)
        timer.daemon = True
        timer.start()
    try:
        super().run()
    finally:
        if timer is not None:
            timer.cancel()
```

The time limit is enforced by a `threading.Timer` that calls `os.kill(os.getpid(), SIGINT)` after `max_duration_s` seconds. This sends a SIGINT to the current process, which Python converts to a `KeyboardInterrupt` exception on the main thread, interrupting the blocking `super().run()` call.

The `KeyboardInterrupt` propagates up to `GFlowNetTrainer.train()` where it is caught. The `finally` block in `run()` cancels the timer if training finishes before the time limit. The timer thread is marked as a daemon so it does not prevent process exit.

### 5c. The `train_batch()` Override and Stats Hooks

**Location**: `model.py:217–258`

This method replaces `GFNTrainer.train_batch()`. It adds stats hooks around the three training phases. The base class version does not have any hooks.

```python
def train_batch(self, batch, epoch_idx, batch_idx, train_it):
    tick = time.time()
    self.model.train()
    self._stats.start_step()
    try:
        self._stats.start_forward()
        try:
            loss, info = self.algo.compute_batch_losses(self.model, batch)
        finally:
            self._stats.stop_forward()

        if not torch.isfinite(loss):
            raise ValueError("loss is not finite")
        step_info = self.step(loss)   # backward + optimizer, hooked inside step()
        self.algo.step()
        ...
    except ValueError as e:
        # saves debug dump, re-raises
        ...
    finally:
        self._stats.stop_step()

    self._stats.log_loss(loss.detach())
    self._stats.log_reward(info.get("reward", 0.0))
    self._stats.log_step()
    return {k: v.item() if hasattr(v, "item") else v for k, v in info.items()}
```

**Hook call sequence per step**:

```
start_step()
  start_forward()
    compute_batch_losses()          ← GPU forward pass (float32)
  stop_forward()
  step(loss) →
    start_backward()
      loss.backward()               ← GPU backward pass
    stop_backward()
    [gradient clipping — UNHOOKED]
    start_optimizer_step()
      opt.step(), opt_Z.step()      ← parameter updates
      lr_sched.step(), lr_sched_Z.step()
    stop_optimizer_step()
    [EMA update of sampling_model — UNHOOKED]
  algo.step()                       ← algorithm bookkeeping — UNHOOKED
stop_step()
log_loss(loss.detach())
log_reward(info.get("reward", 0.0))
log_step()
```

The three items marked **UNHOOKED** fall between or after hook boundaries and are not measured by any phase timer. They are still included in the step timer (between `start_step()` and `stop_step()`).

**Error handling**: if `compute_batch_losses()` raises a `ValueError` (loss is not finite), the model state, batch, loss, and info are saved to `gfn_config.log_dir/dump.pkl` for debugging. `stop_step()` still fires via the outer `finally`.

### 5d. The `step()` Override and Stats Hooks

**Location**: `model.py:260–291`

This method replaces `StandardOnlineTrainer.step()`. The base class version does backward, gradient clipping, and optimizer updates with no hooks.

```python
def step(self, loss):
    self._stats.start_backward()
    try:
        loss.backward()
    finally:
        self._stats.stop_backward()

    with torch.no_grad():
        if self.cfg.report_grad_norm:
            g0 = model_grad_norm(self.model)
        self.clip_grad_callback(self.model.parameters())   # gradient clipping
        if self.cfg.report_grad_norm:
            g1 = model_grad_norm(self.model)

    self._stats.start_optimizer_step()
    try:
        self.opt.step()
        self.opt.zero_grad()
        self.opt_Z.step()
        self.opt_Z.zero_grad()
        self.lr_sched.step()
        self.lr_sched_Z.step()
    finally:
        self._stats.stop_optimizer_step()

    if self.sampling_tau > 0:
        for a, b in zip(self.model.parameters(), self.sampling_model.parameters()):
            b.data.mul_(self.sampling_tau).add_(a.data * (1 - self.sampling_tau))
    ...
```

There are two regions of GPU work outside the phase hooks:

1. **Gradient clipping** (`self.clip_grad_callback`): runs between `stop_backward()` and `start_optimizer_step()`. `clip_grad_callback` is configured in `StandardOnlineTrainer.setup()` as a `torch.nn.utils.clip_grad_norm_` call when `cfg.opt.clip_grad_type == "total_norm"`.

2. **EMA update of `sampling_model`**: runs after `stop_optimizer_step()`. `self.sampling_tau` defaults to `0.9` (set in `gfn_config.algo.sampling_tau = 0.9` at `model.py:119`). Since `sampling_tau > 0`, the EMA update runs every step, touching all model parameters on GPU.

---

## 6. The Pickling Problem and Its Three Fixes

Multiprocessing in PyTorch (when `num_workers > 0`) requires serializing objects across process boundaries using Python's `pickle` module. The gflownet_lib architecture creates several objects that are unpicklable by default. `model.py` introduces four targeted fixes.

### 6a. Root Cause: Locally-Defined Classes and Pickle

Python's `pickle` serializes a class instance by recording the class's module path and name (e.g., `gflownet.tasks.seh_frag.SEHFragTrainer`). When unpickling in a worker process, Python imports that module and looks up the class by name.

A class defined inside a function (like `InstrumentedSEHFragTrainer` inside `gflownet_init()`) has no stable import path. It exists only for the duration of the function call. Its `__qualname__` is `gflownet_init.<locals>.InstrumentedSEHFragTrainer` — which is not importable. If any object that references this class (such as a bound method of an instance) is passed to pickle, it will raise:

```
AttributeError: Can't pickle local object 'gflownet_init.<locals>.InstrumentedSEHFragTrainer'
```

The problem manifests specifically because `SEHFragTrainer.setup_task()` stores `self._wrap_for_mp` (a bound method of the trainer) inside the `SEHTask` object as `task._wrap_model`. That `SEHTask` ends up inside the `DataSource`, which is inside the DataLoader. When PyTorch forks DataLoader workers, it serializes the DataSource via pickle — which serializes the SEHTask — which tries to serialize `_wrap_for_mp` — which is a bound method of `InstrumentedSEHFragTrainer` — which is unpicklable.

### 6b. Fix 1: The `_identity` Module-Level Function

**Location**: `model.py:32–41`

```python
def _identity(x):
    """Module-level identity function used as a picklable wrap_model placeholder."""
    return x
```

This function is defined at module level — it has the import path `src.models.gflownet.model._identity` and is perfectly picklable. It is used as a placeholder for `wrap_model` during the setup phase when the real wrapper is not yet needed (and would not be picklable). Its docstring explains the exact reasoning.

### 6c. Fix 2: The `setup_task()` Override

**Location**: `model.py:174–191`

The base `SEHFragTrainer.setup_task()` calls:

```python
self.task = SEHTask(dataset=..., cfg=..., rng=..., wrap_model=self._wrap_for_mp)
```

This stores the unpicklable bound method inside `SEHTask`. The override replaces it:

```python
def setup_task(self):
    from gflownet.tasks.seh_frag import SEHTask
    self.task = SEHTask(
        dataset=self.training_data,
        cfg=self.cfg,
        rng=self.rng,
        wrap_model=_identity,     # picklable placeholder
    )
```

`_identity` is passed instead. At this stage in the setup sequence, the `SEHTask` stores `_identity` as `task._wrap_model`. Since `_identity` is a module-level function, the SEHTask is now picklable.

The tradeoff: `_identity` does nothing when called. Any code that calls `task._wrap_model(model)` during setup (specifically `compute_flat_rewards()` inside `SEHTask.setup()`) will receive the raw model back unwrapped, which is correct — the MP proxy should not be active during setup.

### 6d. Fix 3: The `build_training_data_loader()` Override

**Location**: `model.py:193–198`

After `setup_task()` has run and `_identity` has been used safely during setup, the real MP wrapper needs to be applied before the DataLoader's worker processes start (because workers call `task._wrap_model` during sampling). The override does this:

```python
def build_training_data_loader(self):
    self.task.models["seh"] = self._wrap_for_mp(self.task.models["seh"])
    return super().build_training_data_loader()
```

`self._wrap_for_mp` is the method inherited from `GFNTrainer` that wraps the model in a multiprocessing proxy (when `num_workers > 0`). It is applied to `task.models["seh"]` (the SEH reward model) directly, replacing the stored model object with its wrapped version. After this line, the SEH reward model is the proxy, not the raw model.

`super().build_training_data_loader()` then proceeds to create the `DataSource` and DataLoader. At this point, `task._wrap_model` is still `_identity` (it never gets replaced with the real wrapper), but the models dict already contains the wrapped proxy. The DataLoader is therefore picklable.

The critical ordering constraint: this wrapping must happen **after** `setup()` has finished calling `training_data.setup()`, which calls `compute_flat_rewards()` on the raw model directly. If the proxy were active during that call, it would deadlock (the main process cannot call the proxy's main-process-side handler recursively). The override ensures the proxy is activated only when the DataLoader is being built.

### 6e. Fix 4: The `_make_data_loader()` Override and Fork Context

**Location**: `model.py:200–215`

```python
def _make_data_loader(self, src):
    return torch.utils.data.DataLoader(
        src,
        batch_size=None,
        num_workers=self.cfg.num_workers,
        persistent_workers=self.cfg.num_workers > 0,
        prefetch_factor=1 if self.cfg.num_workers else None,
        multiprocessing_context='fork' if self.cfg.num_workers > 0 else None,
    )
```

The base `GFNTrainer._make_data_loader()` creates a DataLoader without specifying `multiprocessing_context`. On Python 3.14+ on Linux, the default multiprocessing start method changed from `fork` to `forkserver` (and on macOS it has always been `spawn`).

`DataSource` stores iterators (closures) in `self.iterators`. Closures capture their enclosing scope by reference and are not picklable by `forkserver` or `spawn`, which serialize arguments to the worker process entry point via pickle. Only `fork` works here because it duplicates the entire parent process memory, inheriting closures without pickling them.

The override explicitly passes `multiprocessing_context='fork'` for this specific DataLoader. The docstring at line 203–208 explains this precisely.

---

## 7. Call Flow: From `launch.py` to a Completed Training Step

```
launch.py
  └── trainer.train()                           # GFlowNetTrainer.train(), model.py:71
        stats.start_train()                     # e.g., _MonitorThread.start()
        gfn_trainer.run()                       # InstrumentedSEHFragTrainer.run(), model.py:156
          threading.Timer(_send_sigint).start() # time limit watchdog
          super().run()                         # GFNTrainer.run(), trainer.py:259
            model.to(device)
            train_dl = build_training_data_loader()  # model.py:193
              task.models["seh"] = _wrap_for_mp(...)  # apply MP proxy
              super().build_training_data_loader()     # GFNTrainer, trainer.py:154
                DataSource(cfg, ctx, algo, task)
                _make_data_loader(src)           # model.py:200, fork context
            for it, batch in zip(range(...), cycle(train_dl)):
              train_batch(batch, ...)            # model.py:217
                stats.start_step()
                stats.start_forward()
                  algo.compute_batch_losses(model, batch)   # TB loss, GPU (float32)
                stats.stop_forward()
                step(loss)                       # model.py:260
                  stats.start_backward()
                    loss.backward()              # GPU
                  stats.stop_backward()
                  clip_grad_callback(...)        # gradient clipping, UNHOOKED
                  stats.start_optimizer_step()
                    opt.step(), opt_Z.step()
                    lr_sched.step(), lr_sched_Z.step()
                  stats.stop_optimizer_step()
                  EMA update of sampling_model   # UNHOOKED
                algo.step()                      # UNHOOKED
                stats.stop_step()
                stats.log_loss(loss.detach())
                stats.log_reward(...)
          timer.cancel()
        gfn_trainer.terminate()                 # shut down workers
        stats.stop_train()                      # e.g., _MonitorThread.stop()
        stats.log_stats()                       # write CSVs
```

---

## 8. Relationship with `gflownet_lib`

### 8a. The Library's Class Hierarchy

The full inheritance chain on the gflownet_lib side:

```
GFNTrainer  (gflownet/trainer.py:37)
  └── StandardOnlineTrainer  (gflownet/online_trainer.py:28)
        └── SEHFragTrainer   (gflownet/tasks/seh_frag.py:136)
              └── InstrumentedSEHFragTrainer  (model.py:143)
```

`GFNTrainer` is the abstract base. It defines the setup sequence, the main `run()` loop, all data loader builders, and the `terminate()` and `_save_state()` utilities. It does not define `step()` or `setup_model()`.

`StandardOnlineTrainer` adds the concrete `step()` (backward + optimizer), `setup_model()` (constructs the `GraphTransformerGFN`), `setup_algo()` (instantiates Trajectory Balance), and `setup()` (creates two optimizers, LR schedulers, and the EMA sampling model).

`SEHFragTrainer` adds the SEH-specific `setup_task()`, `setup_data()`, `setup_env_context()`, and `set_default_hps()`.

`InstrumentedSEHFragTrainer` adds stats hooks and pickling fixes on top of the complete library stack.

### 8b. Methods Inherited Unchanged

The following methods from the library run entirely unmodified in the experiments:

| Method | Defined in | What it does |
|---|---|---|
| `setup_data()` | `SEHFragTrainer` | Creates an empty or reference `LittleSEHDataset` |
| `setup_env_context()` | `SEHFragTrainer` | Creates `FragMolBuildingEnvContext` with fragment vocabulary |
| `set_default_hps()` | `SEHFragTrainer` | Sets ~30 default hyperparameters (overridden by `gfn_config` in `gflownet_init`) |
| `setup_model()` | `StandardOnlineTrainer` | Creates `GraphTransformerGFN` with 4 layers, 128 embedding dim |
| `setup_algo()` | `StandardOnlineTrainer` | Creates `TrajectoryBalance` instance |
| `setup()` | `StandardOnlineTrainer` | Creates two optimizers (`opt`, `opt_Z`) and two LR schedulers; EMA sampling model |
| `_wrap_for_mp()` | `GFNTrainer` | Wraps objects in MP proxy when `num_workers > 0` |
| `terminate()` | `GFNTrainer` | Shuts down sampling hooks and MP wrappers |
| `_save_state()` | `GFNTrainer` | Saves model checkpoint to disk |
| `evaluate_batch()` | `GFNTrainer` | Eval-mode loss computation (unused; `validate_every=0`) |

### 8c. Methods Overridden in `model.py`

| Method | Base defined in | Reason for override |
|---|---|---|
| `run()` | `GFNTrainer` | Add time limit via `threading.Timer` |
| `setup_task()` | `SEHFragTrainer` | Pickling fix: pass `_identity` instead of `self._wrap_for_mp` |
| `build_training_data_loader()` | `GFNTrainer` | Pickling fix: apply real MP proxy after setup, before DataLoader creation |
| `_make_data_loader()` | `GFNTrainer` | Pickling fix: force `multiprocessing_context='fork'` |
| `train_batch()` | `GFNTrainer` | Add `start_step`/`stop_step`, `start_forward`/`stop_forward` hooks |
| `step()` | `StandardOnlineTrainer` | Add `start_backward`/`stop_backward`, `start_optimizer_step`/`stop_optimizer_step` hooks |

### 8d. The DataSource and Sampling Loop

The `DataSource` (created in `GFNTrainer.build_training_data_loader()`) is the library's data pipeline abstraction. It chains multiple sampling strategies:

- `do_sample_model()`: at each iteration, the `DataSource` calls the current model (on the GPU or via MP proxy) to sample a batch of molecular trajectories. This is the source of all training data.
- `do_sample_dataset()`: optionally sample from the reference dataset (disabled here; `num_from_dataset=0`).
- `do_sample_replay()`: optionally sample from the experience replay buffer (disabled by default; `use_replay=False`).

Each sampled trajectory is a sequence of graph-building actions (add fragment, set edge attribute, stop). The `FragMolBuildingEnvContext` converts these action sequences into batched graph data (`torch_geometric.data.Batch`) for the `GraphTransformerGFN`.

The reward for each completed trajectory is computed by calling `task.compute_flat_rewards(mols)`, which passes the generated RDKit molecules through the frozen SEH proxy model. This call happens on the CPU and is the primary source of the ~98% CPU wall-time utilization observed in experiments.

---

## 9. Seed and Reproducibility Setup

Seeds are applied at two levels:

1. **Python-level** (`model.py:99–104`): `random`, `numpy`, `torch`, `torch.cuda` are all seeded using `mc.seed`. The experiment script sets `mc.seed = run_index` (0, 1, or 2).

2. **Library-level** (`model.py:111`): `gfn_config.seed = seed` is passed into `GFNTrainer.__init__()`, which uses it to seed `np.random.default_rng(seed)` as `self.rng`. This RNG is used by `SEHTask` for temperature sampling and by the environment context for fragment ordering.

**Limitations**: Full reproducibility is not guaranteed. CUDA operations such as cuDNN convolutions may use non-deterministic algorithms for performance. The EMA sampling model and two separate optimizers introduce state that evolves differently even from identical starting points if any CUDA non-determinism occurs. From experimental results, `bs=256` shows bimodal behavior across seeds (some seeds trigger catastrophically slow exploration with 76ms forward passes vs. the normal ~8ms), which is consistent with CUDA non-determinism compounding through the trajectory sampling process.

---

## 10. Mixed Precision

The forward pass runs in **float32**. `torch.autocast` is not used.

`compute_batch_losses` is called directly without any precision context manager:

```python
loss, info = self.algo.compute_batch_losses(self.model, batch)
```

An earlier version of this code wrapped `compute_batch_losses` in `torch.autocast('cuda', dtype=torch.bfloat16)`. That was removed to ensure timing and energy measurements are comparable to classmates running the default float32 configuration. The bfloat16 forward pass would have used Tensor Cores and reduced memory bandwidth, producing faster forward pass timings that are not representative of the standard workload.

---

## 11. The Two Optimizer Setup

`StandardOnlineTrainer.setup()` creates two separate Adam optimizers:

- **`self.opt`**: optimizes all model parameters except those with `"Z"` in their name. These are the policy parameters of the `GraphTransformerGFN`.
- **`self.opt_Z`**: optimizes only the `log_Z` parameter — the learned partition function scalar that is central to Trajectory Balance.

This separation exists because `log_Z` typically benefits from a different learning rate and decay schedule. Specifically:
- `self.opt` has its LR decayed by `gfn_config.opt.lr_decay` steps (set to `mc.lr_decay = 20000`).
- `self.opt_Z` has its own LR and decay (defaults set by `set_default_hps()`).

Both optimizers are stepped inside `start_optimizer_step()` / `stop_optimizer_step()`, so they are captured together in the optimizer phase timer. Both `zero_grad()` calls also happen inside the hook boundary.

The EMA update (`sampling_model`) is a separate object with no optimizer — it is updated by direct parameter arithmetic after `stop_optimizer_step()`. The `sampling_model` is used to generate trajectories during sampling, while `self.model` is the model being trained. The EMA introduces a lag that stabilizes the sampling distribution.

---

## 12. What Is Not Covered by the Stats Hooks

The following GPU and CPU work happens every training step but is not captured by any phase timer. It is included in the step timer (between `start_step()` and `stop_step()`) but not attributable to any named phase.

| Operation | Location in `step()` | Type of work |
|---|---|---|
| Gradient norm computation (if enabled) | Between `stop_backward` and `start_optimizer_step`, `model.py:270–273` | GPU: iterate all parameter gradients |
| Gradient clipping (`clip_grad_norm_`) | Between `stop_backward` and `start_optimizer_step`, `model.py:272` | GPU: compute global gradient norm, scale all gradients |
| EMA update of `sampling_model` | After `stop_optimizer_step`, `model.py:286–288` | GPU: elementwise multiply + add across all parameters |

| Operation | Location in `train_batch()` | Type of work |
|---|---|---|
| `self.algo.step()` | After `stop_optimizer_step`, `model.py:233` | CPU/GPU: algorithm bookkeeping (e.g., replay buffer updates) |
| `model.train()` call | Before `start_step`, `model.py:220` | CPU: sets BatchNorm/Dropout to training mode |
| Batch resolution (`_maybe_resolve_shared_buffer`) | Before `start_step` (in base `run()`) | CPU/IPC: resolve MP shared buffer if Mode A |
| Loss finiteness check | Between `stop_forward` and `step()`, `model.py:230` | CPU: `torch.isfinite(loss)` — trivial |

The consequence is that the sum of reported phase times (forward + backward + optimizer) will be structurally less than the reported step time for every step. The gap represents primarily gradient clipping and the EMA update, both of which scale with model size and are non-trivial on a model with 4 transformer layers and 128 embedding dimensions.
