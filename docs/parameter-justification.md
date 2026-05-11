# GFlowNet Parameter Justification

This document explains and justifies every parameter passed to the GFlowNet internal config object in `src/models/gflownet/model.py` lines 106–134.

---

## `gfn_config = init_empty(Config())` (line 106)

`init_empty` creates a blank GFlowNet config dataclass with no defaults applied yet. The library's own `Config` is separate from the framework config system — this line creates the object that the gflownet_lib internals will read throughout training.

---

## `gfn_config.print_every = 1` (line 107)

> **Note: Not from the original paper, and the value is effectively irrelevant.** Inspection of `GFNTrainer.run()` (trainer.py:310) shows that `self.log()` — the TensorBoard write — is called unconditionally every step, with no `print_every` gate. The framework hooks (`log_loss`, `log_reward`) fire inside the overridden `train_batch()` also unconditionally. The only thing `print_every` actually controls is a `logger.info()` formatted text line written to `train.log` (trainer.py:312). Setting it to 1 vs. a larger value therefore has negligible performance impact.
>
> The more significant uncontrolled overhead is on trainer.py:298, which unconditionally executes `torch.cuda.max_memory_reserved()`, a growing `np.mean(times)` computation, and a stdout `print()` before every call to `train_batch()`. This cannot be suppressed without modifying the library.

Controls how often the library writes a formatted summary line to `train.log`. Has no effect on TensorBoard writes (unconditional) or on framework hook invocations (also unconditional). The per-step overhead that cannot be avoided comes from the library's own unconditional print and memory query on trainer.py:297–298.

---

## `gfn_config.log_dir = f"./logs/gflownet_{datetime.datetime.now()...}"` (line 108)

> **Note: Not from the original paper.** The timestamped path is a project-specific convention to avoid collisions across the 45 experiment runs. The paper used a fixed log directory for a single training run.

The library writes TensorBoard logs and YAML configs to this directory. It is timestamped to avoid collisions between runs. Not used for experiment output — the stats system writes to `output_dir` instead. This directory is effectively waste output in the current experimental setup.

---

## `gfn_config.device = "cuda" if torch.cuda.is_available() else "cpu"` (line 109)

Standard fallback. The library uses this string to call `.to(device)` on the model and tensors. The Slurm nodes always have a GPU so this resolves to `"cuda"` in practice.

---

## `gfn_config.overwrite_existing_exp = True` (line 110)

> **Note: Not from the original paper.** This is a framework operational choice to suppress the library's directory-conflict check and avoid unnecessary startup I/O across repeated experiment runs.

Without this, the library raises an error if `log_dir` already exists. Since the log dir is timestamped it will never actually conflict, but the flag also disables the library's startup check entirely, which avoids I/O at startup.

---

## `gfn_config.seed = seed` (line 111)

> **Note: Not from the original paper.** The specific choice to use the run index (0, 1, 2) as the seed is a framework experimental design decision to make runs distinguishable while staying deterministic. The paper used a fixed seed for a single training run, not a swept set of seeds across repeated short experiments.

Seeds the library's internal `np.random.default_rng(seed)`, stored as `self.rng`. This RNG controls temperature sampling in `SEHTask` and any fragment ordering randomness in the environment context. Combined with the four seeds set earlier (lines 100–104), this gives the fullest possible reproducibility short of disabling CUDA non-determinism.

---

## `gfn_config.num_training_steps = num_steps` (line 114)

> **Note: Not from the original paper.** The paper trained for the full convergence duration (tens of thousands of steps). The 10,000 step cap here is a safety ceiling subordinate to the 5-minute wall-clock limit imposed by the course experiment design — neither value reflects the paper's training regime.

Sets the library's own step counter limit. In practice the 5-minute `max_duration_s` timer fires first for any reasonable step count, so this acts as a safety ceiling rather than the active stopping condition. The experiment script sets it to 10,000.

---

## `gfn_config.checkpoint_every = mc.checkpoint_every` (line 115)

> **Note: Not from the original paper.** The default of 1000 steps is a framework implementation convenience. In the context of a 5-minute run that reaches ~100–300 steps, this effectively disables checkpointing entirely. The paper's checkpoint frequency was irrelevant to the measurement goals here and was not replicated.

Pass-through from CLI (`--model_configs.gflownet.checkpoint_every`, default 1000). Checkpointing writes model weights to disk and introduces a pause in training. It is kept as a CLI argument so it can be set high (or to a value exceeding `num_training_steps`) to effectively disable checkpointing during measurement runs where disk I/O is an unwanted confound.

---

## `gfn_config.validate_every = 0` (line 116)

> **Note: Not from the original paper.** The paper ran periodic validation passes to track model quality over training. This is disabled here to eliminate any validation-triggered sampling or I/O that would contaminate timing and energy measurements.

Disables the validation loop entirely. The validation loop would sample from the model in eval mode and compute held-out metrics. There is no separate validation dataset here — GFlowNet generates its own data — so validation would just be redundant sampling with overhead. Setting this to 0 also avoids validation-triggered I/O during timing and energy measurements.

---

## `gfn_config.num_final_gen_steps = 0` (line 117)

> **Note: Not from the original paper.** The paper used post-training generation to evaluate the quality of the learned distribution. This is disabled here because it would inflate end-to-end time and energy measurements with work that is not part of the training loop being characterized.

Disables the post-training generation phase. After the training loop the library optionally runs additional sampling passes to produce final molecule candidates. This is relevant for a research workflow where you want a set of outputs to analyze; it is not relevant for measuring training performance and would inflate end-to-end time.

---

## `gfn_config.opt.lr_decay = mc.lr_decay` (line 118)

The learning rate follows a cosine decay schedule over `lr_decay` steps. The default is 20,000 steps — roughly twice the step cap. This means the LR is always in the first half of its decay curve across any 5-minute run, keeping it relatively high throughout. Choosing a decay window longer than the actual run length is a deliberate decision: it prevents the LR from collapsing to near-zero before training ends, which would effectively freeze learning midway through a short experiment.

---

## `gfn_config.opt.clip_grad_type = "total_norm"` (line 119)

Enables gradient clipping by global norm. Trajectory Balance loss gradients can be large and variable, particularly early in training when the partition function estimate `log_Z` is far from its converged value. Total-norm clipping caps the magnitude of the full gradient vector, preventing parameter explosions without biasing the gradient direction the way per-parameter clipping does. This is the standard choice in GFlowNet training.

---

## `gfn_config.algo.sampling_tau = 0.9` (line 120)

The EMA coefficient for the sampling model. At each step:
```
sampling_model ← 0.9 × sampling_model + 0.1 × model
```
The sampling model (used to generate trajectories in the DataSource) therefore lags behind the training model by roughly 10 steps. This stabilizes the training distribution — if the training model were used directly for sampling, rapid weight changes early in training would cause the data distribution to shift so quickly that gradient estimates become noisy. The value 0.9 is standard in GFlowNet literature.

---

## `gfn_config.cond.temperature.sample_dist = "constant"` and `dist_params = [64.0]` (lines 121–122)

GFlowNet with temperature conditioning samples a temperature value `β` and learns to generate molecules proportional to `R(x)^β` rather than just `R(x)`. Setting `sample_dist = "constant"` means every trajectory uses the same temperature, effectively reducing temperature conditioning to a fixed reward shaping factor. The value 64.0 means each batch computes rewards with `β = 64.0`. Combined with the reward normalisation in `flat_reward_transform` (which divides by 8), the effective reward scaling is `(R/8)^(1/64)` — a very flat function. This encourages broad exploration of molecular space rather than mode-seeking behaviour, which is appropriate for a benchmark that values diversity of high-reward molecules. This value matches the setting used in the original SEH benchmark from Bengio et al. (2021).

---

## `gfn_config.replay.use = bool(mc.use_replay)` (line 123)

Pass-through from CLI (`--model_configs.gflownet.use_replay`, default 0). Experience replay stores high-reward trajectories and replays them in future batches to improve sample efficiency. It is off by default because it adds state (a replay buffer) that complicates reproducibility and energy accounting — energy per molecule comparisons between batch sizes become less clean when replay is active.

---

## `gfn_config.num_workers = mc.num_workers` (line 124)

> **Note: Not from the original paper.** The paper did not characterize its DataLoader worker configuration as a variable of interest. The default of 0 is a conservative baseline choice that ensures the baseline experiments are simple and reproducible, at the cost of leaving the GPU underutilized.

Pass-through from CLI (`--model_configs.gflownet.num_workers`, default 0). Controls the number of DataLoader worker processes for parallel trajectory sampling. The default of 0 means all sampling happens on the main process synchronously with the GPU, which is why GPU utilization is ~2% — the GPU waits for CPU-side RDKit work on the main thread. Setting this to 2–3 allows sampling to be parallelized across CPU cores, overlapping with GPU compute.

---

## `gfn_config.pickle_mp_messages = (mc.num_workers > 0)` (line 125)

> **Note: Not from the original paper.** This flag and the IPC mode distinction are implementation-level details that arose from the pickling constraints of running a locally-defined class with multiprocessing. The paper did not address serialization strategy.

When workers are active, IPC messages between the main process and workers must be serialized. This flag enables pickle-based serialization (Mode B) for those messages. It is automatically derived from `num_workers` — there is no reason to enable it if there are no workers and no reason to disable it if there are. Mode B is required here because Mode A (shared CUDA-pinned buffers) has a `decode()` path incompatible with the current library version.

---

## `gfn_config.model.num_emb = 128` (line 126)

The embedding dimension of the `GraphTransformerGFN`. 128 is the value used in the original GFlowNet SEH paper and represents a mid-sized model. Larger embeddings increase GPU memory use and forward/backward time; smaller embeddings reduce model capacity below what the SEH task needs. This is a hardcoded architectural choice — not a CLI parameter — because changing it would make results incomparable to the original benchmark.

---

## `gfn_config.model.num_layers = 4` (line 127)

Number of transformer message-passing layers in the `GraphTransformerGFN`. Again taken from the original SEH benchmark setup. More layers give more expressive power at the cost of compute and memory; 4 is the established baseline for this task.

---

## `gfn_config.algo.num_from_policy = batch_size` (line 130)

> **Note: Partially from the original paper.** The baseline value of 64 matches the original SEH benchmark. The values 128 and 256 are project-specific experimental choices introduced to study how batch size affects energy efficiency and GPU utilization. They were not used in the original work.

The number of trajectories sampled from the policy per training step. This is the primary batch size parameter — the thing varied across experiments (64, 128, 256). Larger batches give lower-variance gradient estimates for the Trajectory Balance loss, at the cost of more CPU time per step for RDKit molecule construction and reward evaluation. This is why energy per molecule drops with batch size: the fixed GPU compute overhead per step is amortised over more molecules.

---

## `gfn_config.mp_buffer_size = 0` (line 134)

> **Note: Not from the original paper.** This is a compatibility workaround specific to running this version of gflownet_lib with the fork-based multiprocessing context required by the project setup. The paper did not document IPC buffer configuration.

Forces Mode B IPC (pure pickle serialisation) by disabling the shared CUDA-pinned memory buffer. Mode A (buffer size > 0) uses shared memory for transferring tensors between processes, which is faster but requires a `decode()` path in the DataSource that is incompatible with the GFlowNet version in use here. Setting it to 0 is a compatibility requirement, not a performance preference — Mode A would be faster if it worked.
