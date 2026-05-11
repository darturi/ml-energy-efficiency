# Energy Efficiency Analysis of GFlowNet Molecular Generation


---

## Abstract

This report presents a systematic energy efficiency analysis of a GFlowNet model trained on the SEH fragment docking task. Three batch sizes (64, 128, 256) were evaluated across three measurement modes: timing-only, CodeCarbon energy tracking, and fine-grained CUDA-synchronised per-phase profiling. The dominant finding is that approximately 94.4% of each training step is consumed by the CPU-bound molecular sampling phase, leaving mean GPU utilisation below 13% throughout training. A workers optimisation (`num_workers=4`) exploits inter-batch parallelism to reduce sampling time by 57–62%, achieving a ~1.9× speedup and ~47% energy reduction. Total system energy per run decreases with batch size (34.2 → 27.9 Wh), driven by shorter wall time at approximately constant system power, with CPU and RAM infrastructure accounting for ~85% of energy consumption.

---

## 1. Workload Description

### 1.1 Model and Task

The workload is a **GFlowNet** [1] trained on the SEH (soluble epoxide hydrolase) fragment docking task. Molecule construction is modelled as traversal of a **directed acyclic graph (DAG)**: nodes are partial molecules, edges are fragment additions (vocabulary item, attachment atom, bond type), and a stop action terminates each trajectory at a sink node. Because the same completed molecule can be reached via multiple construction orderings, GFlowNet assigns probability to terminal objects by summing flow across all DAG paths to each sink, learning a forward policy P_F such that this marginal equals R(x)/Z. Training uses the **Trajectory Balance (TB)** loss; the architecture is **GraphTransformerGFN** (GNN with transformer message passing, 128-dim embeddings, 4 layers, ~600M parameters). The reward R(x) is produced by a pre-trained SEH proxy (a GNN approximating binding affinity); RDKit constructs and validates each trajectory's molecular graph before passing the completed molecule to the proxy for scoring (see Appendix D for details). Because there is no fixed dataset — each training step generates a fresh batch of trajectories online — this RDKit+proxy evaluation on the CPU dominates step time (§3).

### 1.2 Hardware

| Component | Specification |
|-----------|---------------|
| GPU | NVIDIA RTX 5000 Ada Generation |
| CPU | AMD EPYC 9474F (2 sockets × 48 cores × 2 threads/core = **192 logical CPUs**; **4 CPUs allocated per job**) |
| RAM | 16 GB allocated per job |
| Cluster | McGill Slurm, account `energy-efficiency-comp597`, QOS `comp597`, partition `comp597-node` |

### 1.3 Terminology

| Term | Definition |
|------|------------|
| **Step** | One complete forward pass + backward pass + optimizer update on a single batch |
| **Forward phase** | GPU computation of the model's output and loss for the current batch |
| **Backward phase** | GPU backpropagation of gradients through the model |
| **Optimizer phase** | CPU/GPU parameter update (Adam) using the computed gradients |
| **Sampling phase** | The inter-step CPU period during which the next batch is constructed via RDKit molecule generation and SEH proxy scoring; not a GPU phase |
| **Batch size** | Number of molecular trajectories sampled per step (tested: 64, 128, 256) |
| **Epoch** | Not applicable — GFlowNet generates its own training data; training is measured in steps |

---

## 2. Methodology

### 2.1 Experiment Design

Three batch sizes were evaluated: **256** (the practical maximum), **128**, and **64**. Step counts were calibrated from a prior 600-second pilot run to target approximately 5-minute training runs:

| Batch size | Configured steps | Target duration |
|-----------|-----------------|-----------------|
| 256 | 125 | ~305 s |
| 128 | 210 | ~303 s |
| 64 | 350 | ~304 s |

Batch size 512 — the next power of two above 256 — was attempted but excluded from the final experiment matrix. No stable set of three seeds could be identified: some seeds completed training without error while others triggered out-of-memory (OOM) failures on the same hardware. This seed-dependent behaviour arises because GFlowNet generates **variable-length molecular trajectories**: the forward policy P_F samples a "stop" action probabilistically at each fragment addition step, so trajectory lengths — and therefore the total number of graph nodes and edges in a batch — are not fixed. The GraphTransformerGFN's peak GPU memory footprint scales with the total graph size across all trajectories in the batch, not simply with batch size alone. Different random seeds drive the policy to different regions of molecular space with different average trajectory lengths; seeds that produce atypically long trajectories at BS=512 push peak allocation beyond the available GPU memory, while seeds that generate shorter trajectories fit within budget. At BS=256, the smaller total graph load leaves sufficient headroom that all seeds succeed reliably.

Each configuration was repeated **3 times** with fixed seeds {30, 10, 20}, applied to `torch`, `numpy`, `random`, `torch.cuda`, and the gflownet internal RNG. A 600-second safety wall-clock cap prevents runaway seeds from blocking the job. All runs used 4 allocated CPUs on the Slurm node.

A second experimental suite — the **workers variant** — repeated the identical matrix with `num_workers=4`, enabling DataLoader background worker processes to prefetch the next molecular batch while the GPU executes the current training step.

### 2.2 Measurement Modes

**Mode A — Timing only.** Two `time.perf_counter()` calls wrap the full training loop. There is no NVML interaction and no CUDA synchronisation overhead. This mode establishes the minimum achievable elapsed time and serves as the zero-overhead baseline for overhead comparison.

**Mode B — End-to-end energy (CodeCarbon).** A single `OfflineEmissionsTracker` wraps the full run with 1-second internal polling. It measures GPU, CPU, and RAM power draw via NVML and converts total consumption to kWh and kg CO₂e using the Quebec grid carbon intensity. Two implementation quirks required correction: (1) the `gpu_power` column is unreliable, as it captures an instantaneous NVML reading at tracker initialisation rather than a run average; GPU power is therefore derived as `gpu_power_W = gpu_energy_kWh × 3,600,000 / duration_s`. (2) CodeCarbon's `allow_multiple_runs=True` flag causes it to append rows across successive runs into a single CSV; this was resolved by applying a ±15% duration band filter and selecting `iloc[-1]` to extract the correct row for each run.

**Mode C — Fine-grained (CUDA-synchronised).** A background daemon thread polls NVML at **500 ms** intervals, recording GPU utilisation (%), GPU memory (MB), CPU utilisation (%), and cumulative GPU energy (mJ). Phase boundaries are delimited by `torch.cuda.synchronize()` calls immediately before and after each phase. Synchronisation is necessary because CUDA kernels launch asynchronously; without draining the GPU queue, CPU-side timestamps would reflect dispatch time rather than GPU completion time.

To limit synchronisation overhead, phases were measured **in isolation**: separate training runs for forward-only, backward-only, and optimizer-only timing, reducing CUDA sync calls from 8 per step to 2 per step. Per-step GPU energy is inferred by linearly interpolating the cumulative NVML energy curve between CUDA-synchronised step start and end timestamps. Step 0 is excluded from all step-level statistics, as it encompasses JIT compilation and first-allocation overhead not representative of steady-state training.

### 2.3 Energy and Power Derivations

Several distinct energy and power quantities are reported across this study. This section documents exactly how each is computed.

**Total system energy (Wh).** Taken directly from CodeCarbon's `energy_consumed` field, converted from kWh to Wh by multiplying by 1,000. This covers GPU, CPU, and RAM combined, measured over the full training run.

**GPU power draw (W).** CodeCarbon's `gpu_power` column captures a single instantaneous NVML reading at tracker initialisation and is not representative of run-average GPU power. Mean GPU power is instead derived as:

> P_GPU = gpu\_energy\_kWh × 3,600,000 / duration\_s

where `gpu_energy` and `duration` are both taken from the same CodeCarbon CSV row.

**Total system power (W) — normalised.** Dividing total energy by run duration converts Wh to watts, yielding average system power:

> P_total = E\_total\_Wh × 3,600 / duration\_s

Because the cumulative GPU energy curve is linear throughout each run (confirmed by the fine-grained timelines), power draw is approximately constant, making this average a faithful representation of moment-to-moment draw. This normalised quantity allows fair cross-batch-size comparison independent of the differing run durations that arise from step-count calibration against a different seed set.

**Per-step GPU energy (mJ).** Derived from the fine-grained NVML timeline. The NVML cumulative energy counter is read at 500 ms intervals; per-step energy is inferred by linearly interpolating this curve between the CUDA-synchronised timestamps marking step start and step end:

> E\_step = interp(t\_end) − interp(t\_start)

Step 0 is excluded as it includes JIT compilation overhead.

**Per-molecule energy (mJ/mol).** Reported in two forms, measuring different scopes:
- *Total system* (from CodeCarbon): E\_total\_Wh × 3,600,000 / (steps × batch\_size)
- *GPU-only* (from NVML): median(E\_step) / batch\_size

The GPU-only figure isolates compute cost; the total system figure includes the whole-node infrastructure baseline described in §3.2.

---

## 3. Results

Each subsection follows the structure: (1) describe the figure or measurement, (2) interpret the results, (3) compare across configurations or batch sizes.

### 3.1 End-to-End Timing and Throughput

Fig. A1 (Appendix) shows elapsed time, steps per second, and molecules per second across the three batch sizes. All runs completed normally without triggering the 600-second safety cap. Elapsed times were: BS64 = 287.0 ± 1.8 s, BS128 = 263.0 ± 1.2 s, BS256 = 233.9 ± 4.8 s. Steps per second *decreases* with batch size (1.22 → 0.80 → 0.54 steps/s), since each step processes proportionally more graph nodes and edges. However, molecule throughput *increases* with batch size: 78.0, 102.2, and 136.9 mol/s respectively, reflecting the amortisation of fixed per-step sampling overhead across more molecules per batch. The low run-to-run variance across all three seeds confirms that the fixed-seed strategy produces reproducible results.

### 3.2 End-to-End Energy

Fig. 1 shows total energy consumption per run and mean derived GPU power across batch sizes, both sourced from the CodeCarbon measurement mode (§2.2, Mode B). Total energy is taken directly from the `energy_consumed` field reported by the `OfflineEmissionsTracker`, converted from kWh to Wh; it covers GPU, CPU, and RAM draw combined. Mean GPU power is not read from the `gpu_power` column — which captures an unreliable instantaneous NVML reading at tracker initialisation — but is instead derived as `gpu_energy_kWh × 3,600,000 / duration_s`, using the cumulative GPU energy and elapsed time recorded by the same tracker. Total energy decreases with batch size: **34.2, 31.8, and 27.9 Wh** for BS64, BS128, and BS256 respectively. To assess whether this reflects a genuine difference in power draw or merely different run durations, Fig. A2b (Appendix) normalises each run's energy by its duration, yielding average system power in watts. The result is striking: total system power is essentially **constant at 429–435 W** across all three batch sizes (BS64 = 429.2 W, BS128 = 435.0 W, BS256 = 429.0 W), with a run-to-run variation of only ~1.4%. The raw Wh differences are therefore entirely duration-driven — the system draws the same power regardless of batch size, and larger batches simply complete in fewer seconds. GPU power is similarly flat (~60–64 W). The GPU contributes only **14–15% of total energy**; the remaining 85–86% is attributed to CPU and DRAM. Two aspects of CodeCarbon's measurement methodology are critical for interpreting this split. First, CPU power is measured at the socket/package level via RAPL [3], or — if RAPL is inaccessible in the Slurm environment, which is common for non-root jobs on recent Linux distributions — estimated at 50% of the detected CPU's TDP across all sockets. In either case, the reported CPU figure covers both AMD EPYC 9474F sockets in their entirety, not the 4 cores allocated to this job. Second, RAM power is not measured dynamically but estimated at a fixed 5 W per DIMM module based on total system memory capacity [4], independent of the job's 16 GB allocation. The 85–86% CPU+RAM share therefore represents the whole-node baseline infrastructure cost (~365–370 W) rather than the proportional share attributable to this workload's allocation. By contrast, total system energy per molecule (CodeCarbon Wh ÷ total molecules) decreases substantially: 5,500, 4,256, and 3,135 mJ/mol for BS64, BS128, BS256 — a 43% improvement from smallest to largest batch, driven solely by the throughput increase at larger batch sizes.

---

![Figure 1](../analysis/plots/baseline/2_codecarbon_energy.png)

**Figure 1**: End-to-end energy per run (left, Wh) and mean derived GPU power (right, W) for BS64, BS128, BS256. Error bars = standard deviation across 3 seeds. GPU accounts for only 14–15% of total energy consumption; the dominant cost is CPU and RAM infrastructure.

---

### 3.3 Measurement Overhead

The three measurement modes produce nearly identical elapsed times (Fig. A3, Appendix). Fine-grained mode overhead is at most 0.2% relative to timing-only across all batch sizes, and CodeCarbon adds a negligible increment. Both satisfy the <5% overhead constraint, confirming that the measurement infrastructure does not perturb training behaviour. Overhead is consistent across batch sizes, ruling out step-count-dependent accumulation effects.

### 3.4 Hardware Utilisation Timelines

Fig. 2 shows the hardware utilisation timeline for the BS128 baseline (representative run). The dominant visual feature is a periodic pattern of brief GPU utilisation spikes separated by long near-zero idle periods. Each spike corresponds to the GPU phases of one training step (forward + backward + optimizer); the long idle between spikes is the molecular sampling phase, during which the CPU generates the next batch while the GPU sits idle.

---

![Figure 2](../analysis/plots/baseline/4_timeline_bs128.png)

**Figure 2**: Hardware utilisation timeline for BS128, baseline run (num_workers=0). Panels: GPU utilisation %, GPU memory MB, CPU utilisation %, cumulative GPU energy mJ (500 ms NVML polling). The periodic GPU spikes separated by long idle periods reflect the training-step/sampling-phase alternation that defines this workload.

---

Mean GPU utilisation is 13.2%, 12.8%, and 12.5% for BS64, BS128, BS256 — nearly constant and far below 100%, regardless of batch size. GPU memory scales with batch size (16,504 → 16,972 → 20,037 MB) and remains stable throughout training, confirming there are no memory leaks. CPU utilisation averages ~0.5% system-wide across all batch sizes. This reading reflects single-threaded RDKit execution: `psutil` reports load across all 192 logical CPUs on the node, so a single active thread registers as 1/192 ≈ 0.52%. Despite this near-zero reading, this single thread is the throughput bottleneck (quantified in §3.7). The cumulative GPU energy curve is strictly linear throughout each run, confirming a steady power draw of ~64 W with no large transient spikes. Timelines for BS64 and BS256 are shown in Figs. A4a and A4c (Appendix).

### 3.5 GPU Memory Allocation Patterns

The GPU memory panel in Fig. 2 and Fig. A4 (Appendix) reveals a characteristic sawtooth pattern: memory usage ramps gradually upward over successive steps, then drops sharply before resuming its climb. This pattern is not indicative of a memory leak — the mean usage is stable across the run (16,504–20,037 MB depending on batch size, as noted in §3.4) — but rather reflects the behaviour of PyTorch's CUDA caching allocator.

The allocator retains freed GPU memory blocks in an internal cache rather than immediately returning them to the device, so that future allocations of the same size can be satisfied quickly without a costly device-level call. However, GFlowNet generates molecular trajectories of variable length at each step: because the forward policy samples a different number of fragment additions per trajectory depending on the current policy state and random seed, the resulting batch tensors have different shapes from step to step. Cached blocks from one step often cannot be reused for differently-sized requests in the next, causing internal fragmentation that accumulates over time. As fragmented cached memory fills the allocator's pool, the device approaches capacity. At that point the allocator is forced to release its cached blocks back to CUDA to satisfy new allocation requests, producing the sudden drops visible in the pynvml memory timeline.

This cycle — gradual fragmentation accumulation followed by a forced cache flush — repeats throughout training, giving the characteristic sawtooth shape. The pattern is more pronounced at larger batch sizes (where the absolute memory footprint is higher and the allocator operates closer to the device ceiling), but is present at all three batch sizes tested.

### 3.6 Phase Timing

Table 1 summarises per-phase timings from the isolated fine-grained runs. Forward and backward phases scale approximately linearly with batch size: the GraphTransformerGFN processes proportionally more molecular graph nodes and edges per batch, driving linear time growth in both directions. Backward pass time is approximately **1.5×** the forward pass time at all batch sizes, consistent with the higher cost of computing and propagating gradients through a 4-layer GNN relative to the forward pass alone. The optimizer phase (Adam weight updates) is essentially constant at ~2 ms across all batch sizes, as parameter update cost depends on model size, not batch size. Standard deviation is very low at all batch sizes, confirming consistent training dynamics across seeds and ruling out bimodal behaviour. The grouped bar chart across batch sizes is shown in Fig. A5 (Appendix).

**Table 1: Phase timing across batch sizes (median ± std, 3 seeds)**

| Phase | BS64 | BS128 | BS256 |
|-------|------|-------|-------|
| Forward (ms) | 16.65 ± 0.06 | 27.35 ± 0.19 | 39.42 ± 0.35 |
| Backward (ms) | 25.59 ± 0.08 | 39.02 ± 0.15 | 55.87 ± 0.68 |
| Optimizer (ms) | 1.83 ± 0.01 | 2.07 ± 0.01 | 2.33 ± 0.00 |
| **GPU total (ms)** | **44.1** | **68.4** | **98.1** |

### 3.7 CPU Bottleneck: The Sampling Phase

Fig. 3 decomposes each training step into GPU phases and the sampling phase. The sampling phase, representing the wall-clock time between consecutive step starts minus the GPU phase total, encompasses RDKit molecular trajectory generation, fragment vocabulary lookup, and SEH proxy scoring for the next batch.

---

![Figure 3](../analysis/plots/baseline/5d_sampling_phase.png)

**Figure 3**: Step time decomposition across batch sizes. Left: absolute duration (ms) for sampling phase and GPU total (forward + backward + optimizer). Right: 100% fractional breakdown. The sampling phase accounts for ~94.4% of step time at all three batch sizes.

---

The sampling phase dominates completely: **94.3%, 94.2%, and 94.5%** of total step time for BS64, BS128, BS256. This fraction is constant across batch sizes, implying that neither increasing nor decreasing batch size changes the fundamental CPU/GPU time allocation. In absolute terms, sampling grows super-linearly with batch size: 731.5, 1,120.6, and 1,690.8 ms (a 2.31× increase for a 4× batch size increase). This reflects two compounding factors: the GFlowNet forward policy makes proportionally more trajectory decisions per step, and RDKit must construct and evaluate proportionally more molecular graphs.

This finding establishes a hard ceiling on GPU-side optimisations: **a 10× improvement in GPU computation would reduce total step time by only ~5.6%**, since GPU phases account for 44–98 ms of an 776–1,789 ms step. Any substantial training acceleration must target the CPU sampling path.

### 3.8 GPU Utilisation Distribution

Fig. A6 (Appendix) shows the fraction of 500-ms NVML polling windows falling in idle (<5%), low (5–50%), and high (≥50%) GPU utilisation bins. For BS64, 82% of windows are idle; this improves modestly to 72% at BS256, as longer GPU steps (98 ms vs 44 ms) occupy more of each 500 ms polling interval. No batch size achieves sustained high utilisation. This is an architectural constraint of the GFlowNet training loop — the CPU-GPU alternation is structural, not a tuning artefact.

### 3.9 Workers Optimisation

`num_workers=4` enables PyTorch DataLoader background processes to prefetch the next molecular batch while the GPU executes the current training step, partially overlapping CPU and GPU work. Results are summarised in Table 2.

**Table 2: Baseline vs. workers comparison (mean ± std, 3 seeds)**

| Metric | BS64 base | BS64 workers | BS128 base | BS128 workers | BS256 base | BS256 workers |
|--------|-----------|-------------|------------|--------------|------------|--------------|
| Elapsed (s) | 287.0 ± 1.8 | 160.3 ± 5.3 | 263.0 ± 1.2 | 130.4 ± 5.4 | 233.9 ± 4.8 | 124.4 ± 3.4 |
| Speedup | — | **1.79×** | — | **2.02×** | — | **1.88×** |
| Mol/s | 78.0 | 139.9 | 102.2 | 206.4 | 136.9 | 257.5 |
| Sampling (ms) | 731.5 | 312.4 | 1,120.6 | 426.0 | 1,690.8 | 656.2 |
| Sampling Δ | — | −57.3% | — | −62.0% | — | −61.2% |
| Forward (ms) | 16.7 | 30.9 | 27.3 | 43.3 | 39.6 | 54.0 |
| GPU util (%) | 13.2 | 17.8 | 12.8 | 17.5 | 12.5 | 16.1 |
| Energy (Wh) | 34.22 | 19.12 | 31.78 | 16.36 | 27.87 | 14.30 |
| Energy Δ | — | **−44.1%** | — | **−48.5%** | — | **−48.7%** |

Workers reduce sampling time by 57–62%, delivering an approximately 1.9× overall speedup across batch sizes. The overlap is partial rather than complete: some sequential RDKit evaluation on the main thread remains before a prefetched batch can be consumed, limiting the reduction to ~60% rather than full amortisation.

A notable side effect is a **forward pass regression**: under workers, forward time increases from 16.7 to 30.9 ms at BS64 and from 27.3 to 43.3 ms at BS128 (~85% longer). This is caused by background worker processes competing with the GPU process for CPU and memory bus bandwidth. Despite this regression, the net effect is strongly positive because the forward phase represented less than 2.5% of baseline step time. GPU utilisation rises from ~13% to ~17–18%, and energy per run is reduced by **44–49%** across batch sizes, driven purely by shorter wall time at near-constant (or slightly elevated) system power. Detailed comparison figures are in Figs. A7–A11 (Appendix).

---

## 4. Discussion

### 4.1 Where Energy Is Spent and Why

Approximately **85% of total training energy** is consumed by CPU and RAM infrastructure rather than GPU computation (§3.2, Fig. 1) — though this figure reflects whole-node power (both EPYC sockets and all system DRAM measured by CodeCarbon [3, 4]) rather than the job's 4-core allocation. The root cause is structural: GFlowNet's online trajectory generation runs single-threaded on 1 of 192 available logical CPUs, consuming ~94.4% of each step as the sampling phase (§3.7, Fig. 3) while the GPU sits idle. GPU active compute constitutes only ~5.5% of wall time. The `num_workers=4` experiment partially addresses this — overlapping CPU prefetch with GPU execution for a ~1.9× speedup and ~47% energy reduction (§3.9) — but ~40% of the original sampling time remains on the main thread.

### 4.2 Trade-offs

*Batch size vs energy*: Total system power is constant at ~429–435 W across all batch sizes (§3.2, Fig. A2b); the apparent Wh decrease at larger batch sizes reflects differing run durations from step-count calibration, not a genuine power reduction. The per-molecule GPU energy trend (50.2 → 23.7 mJ/mol) is more robust, reflecting real amortisation. Larger batches also converge more slowly with respect to wall time, which could erase any apparent energy advantage in a training-to-convergence scenario.

*Workers vs forward regression*: `num_workers=4` causes an ~85% forward pass regression at BS128 (27.3 → 43.3 ms) due to CPU resource contention. The net effect is strongly positive since forward represents <2.5% of baseline step time, but this regression would become the new bottleneck if the sampling phase is further reduced.

### 4.3 Limitations

NVML 500 ms polling is coarser than individual step duration, so per-step energy estimates carry interpolation error. Phase isolation prevents capturing inter-phase interaction effects. The three seeds were selected for stability: preliminary exploration found other seeds producing runs 4–5× longer, likely from longer trajectory lengths in less-explored molecular space. Reported timings and energy figures may therefore underestimate typical training cost; future experiments should use a wider seed distribution.

### 4.4 Remaining Optimisation Opportunities

Three approaches directly target the CPU bottleneck identified above. (1) **Scaling `num_workers`** beyond 4 reduces the residual sequential sampling, though forward regression worsens with each additional worker. (2) **GPU-accelerated proxy evaluation**: the SEH proxy is a GNN currently run on CPU; dispatching its evaluations to the idle GPU during sampling phases converts ~87% idle GPU time into productive compute. (3) **Reward caching by SMILES**: caching proxy results for repeated molecule proposals eliminates redundant main-thread work that `num_workers` cannot overlap.

---

## References

[1] Bengio, E., Jain, M., Korablyov, M., Precup, D., & Bengio, Y. (2021). Flow Network based Generative Models for Non-Iterative Diverse Candidate Generation. *Advances in Neural Information Processing Systems (NeurIPS)*, 34.

[2] Lottick, K., Susai, S., Friedler, S. A., & Wilson, J. P. (2019). Energy Usage Reports: Environmental awareness as part of algorithmic accountability. *NeurIPS Workshop on Tackling Climate Change with Machine Learning*.

[3] CodeCarbon. (2024). *RAPL Metrics*. CodeCarbon Documentation. https://mlco2.github.io/codecarbon/rapl.html

[4] mlco2/codecarbon. (2024). *Issue #751: Out-of-date RAM power consumption assumption*. GitHub. https://github.com/mlco2/codecarbon/issues/751

---

## Appendix

### A. Supplementary Figures

---

**Fig. A1 — End-to-End Throughput (Baseline)**

![Fig. A1](../analysis/plots/baseline/1_throughput.png)

*Total steps completed, steps per second, molecules per second, and steps achieved vs. target for BS64, BS128, BS256. Error bars = standard deviation across 3 seeds. Steps/s decreases with batch size; mol/s increases due to amortisation of per-step overhead.*

---

**Fig. A2 — End-to-End Energy (Baseline)**
*(Also shown as Fig. 1 in main text.)*

![Fig. A2](../analysis/plots/baseline/2_codecarbon_energy.png)

*Total energy per run (Wh) and mean derived GPU power (W). GPU contributes 14–15% of total energy.*

---

**Fig. A2b — Energy Normalised to Run Duration**

![Fig. A2b](../analysis/plots/baseline/2b_energy_normalised.png)

*Average total system power (left, W = Wh / duration) and mean GPU power (right, W) per batch size. Both are essentially constant across batch sizes (~429–435 W total, ~60–64 W GPU), confirming that the raw Wh differences in Fig. A2 are entirely driven by different run durations rather than any difference in power draw.*

---

**Fig. A3 — Measurement Overhead Comparison**

![Fig. A3](../analysis/plots/baseline/3_overhead_comparison.png)

*Elapsed time by measurement mode (timing-only, CodeCarbon, fine-grained) for all three batch sizes. Individual run dots overlaid. Fine-grained overhead is <0.2% at all batch sizes.*

---

**Fig. A4 — Hardware Utilisation Timelines (All Batch Sizes)**

**BS64:**

![Fig. A4a](../analysis/plots/baseline/4_timeline_bs64.png)

*Hardware utilisation timeline for BS64 (GPU util %, GPU memory MB, CPU util %, cumulative GPU energy mJ).*

**BS128** *(also shown as Fig. 2 in main text)*:

![Fig. A4b](../analysis/plots/baseline/4_timeline_bs128.png)

*Same metrics for BS128. The periodic CPU-GPU alternation pattern is clearly visible.*

**BS256:**

![Fig. A4c](../analysis/plots/baseline/4_timeline_bs256.png)

*Same metrics for BS256. GPU spikes are slightly wider (longer step duration) but idle periods remain dominant.*

---

**Fig. A5 — Phase Timing Across Batch Sizes**

![Fig. A5](../analysis/plots/baseline/5b_phase_timing_all_bs.png)

*Grouped bar chart: forward, backward, and optimizer phase durations for BS64, BS128, BS256. Individual run dots overlaid. Forward and backward scale linearly with batch size; optimizer is flat.*

---

**Fig. A6 — GPU Utilisation Distribution**

![Fig. A6](../analysis/plots/baseline/7_gpu_utilisation.png)

*Fraction of 500-ms NVML windows in idle (<5%), low (5–50%), and high (≥50%) GPU utilisation bins, one bar per batch size. At BS64, 82% of windows are idle; even at BS256, only 6% are in the high-utilisation bin.*

---

**Fig. A7 — Per-Step GPU Energy**

![Fig. A7](../analysis/plots/baseline/6_step_energy.png)

*Median per-step GPU energy (mJ) and GPU energy per molecule (mJ/mol) from NVML step-energy inference. GPU-only per-molecule energy decreases from 50.2 to 23.7 mJ/mol as batch size increases.*

---

**Fig. A8 — Workers: Throughput Comparison**

![Fig. A8](../analysis/plots/comparison/1_throughput_comparison.png)

*Elapsed time and molecules per second: baseline (num_workers=0) vs. workers (num_workers=4), per batch size. Speedups: BS64=1.79×, BS128=2.02×, BS256=1.88×.*

---

**Fig. A9 — Workers: Energy Comparison**

![Fig. A9](../analysis/plots/comparison/2_energy_comparison.png)

*Total energy (Wh) and energy per molecule (mJ/mol): baseline vs. workers. Energy reductions: BS64=44.1%, BS128=48.5%, BS256=48.7%.*

---

**Fig. A10 — Workers: Phase Timing Comparison**

![Fig. A10](../analysis/plots/comparison/3_phase_timing_comparison.png)

*Forward, backward, and optimizer phase times: baseline vs. workers. The forward pass regression under workers (~85% increase at BS128) is clearly visible.*

---

**Fig. A11 — Workers: Sampling Phase Comparison**

![Fig. A11](../analysis/plots/comparison/4_sampling_comparison.png)

*Sampling phase duration (ms): baseline vs. workers. Sampling is reduced by 57–62% across batch sizes, accounting for the majority of the observed speedup.*

---

**Fig. A12 — Workers: GPU Utilisation Comparison**

![Fig. A12](../analysis/plots/comparison/5_gpu_util_comparison.png)

*Mean GPU utilisation %: baseline vs. workers. Workers improve mean utilisation from ~13% to ~17–18% — meaningful but far from saturation.*

---

### B. Summary Data Tables

**Table B1 — Baseline results (summary5.csv)**

| BS | Steps | Elapsed (s) | Energy (Wh) | Fwd (ms) | Bwd (ms) | Opt (ms) | Step E (mJ) | GPU E/mol (mJ) | GPU util (%) | CPU util (%) | GPU mem (MB) |
|----|-------|-------------|-------------|---------|---------|---------|------------|----------------|-------------|-------------|-------------|
| 64 | 350 | 287.0 ± 1.8 | 34.21 | 16.65 ± 0.06 | 25.59 ± 0.08 | 1.83 ± 0.01 | 3212.5 | 50.2 | 13.2 | 0.5 | 16,504 |
| 128 | 210 | 263.0 ± 1.2 | 31.81 | 27.35 ± 0.19 | 39.02 ± 0.15 | 2.07 ± 0.01 | 4519.6 | 35.3 | 12.8 | 0.5 | 16,972 |
| 256 | 125 | 233.9 ± 4.8 | 27.94 | 39.42 ± 0.35 | 55.87 ± 0.68 | 2.33 ± 0.00 | 6063.6 | 23.7 | 12.5 | 0.8 | 20,037 |

*"Step E" = median per-step GPU energy (NVML, finegrained). "GPU E/mol" = GPU-only energy per molecule (Step E ÷ batch size). "Energy" = total system energy from CodeCarbon.*

---

**Table B2 — Baseline vs. workers comparison (comparison5.csv)**

| Config | BS | Elapsed (s) | Mol/s | Energy (Wh) | GPU (W) | Sys E/mol (mJ) | Fwd (ms) | Bwd (ms) | Sampling (ms) | GPU util (%) |
|--------|-----|-------------|-------|-------------|---------|----------------|---------|---------|--------------|-------------|
| Baseline | 64 | 287.0 ± 1.8 | 78.0 | 34.22 | 60.3 | 5,500 | 16.7 | 25.6 | 731.5 | 13.2 |
| Baseline | 128 | 263.0 ± 1.2 | 102.2 | 31.78 | 64.7 | 4,256 | 27.3 | 39.0 | 1,120.6 | 12.8 |
| Baseline | 256 | 233.9 ± 4.8 | 136.9 | 27.87 | 63.9 | 3,135 | 39.6 | 56.2 | 1,690.8 | 12.5 |
| Workers | 64 | 160.3 ± 5.3 | 139.9 | 19.12 | 71.8 | 3,072 | 30.9 | 26.5 | 312.4 | 17.8 |
| Workers | 128 | 130.4 ± 5.4 | 206.4 | 16.36 | 77.6 | 2,191 | 43.3 | 38.6 | 426.0 | 17.5 |
| Workers | 256 | 124.4 ± 3.4 | 257.5 | 14.30 | 76.2 | 1,609 | 54.0 | 55.0 | 656.2 | 16.1 |

*"Sys E/mol" = total system energy per molecule (CodeCarbon Wh × 3,600,000 ÷ total molecules generated).*

---

### C. Key Code Snippets

**C.1 — NVML polling daemon (`src/trainer/stats/gflownet_stats.py`)**

```python
def _poll_loop(self):
    """Background daemon: polls NVML at poll_interval_ms intervals."""
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    while not self._stop_event.is_set():
        ts = time.perf_counter()
        util  = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
        mem   = pynvml.nvmlDeviceGetMemoryInfo(handle).used / 1e6
        cpu   = psutil.cpu_percent(interval=None)
        nrg   = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)  # mJ
        self._records.append((ts, util, mem, cpu, nrg))
        time.sleep(self._interval_s)
```

**C.2 — Per-step energy inference (`src/trainer/stats/gflownet_stats.py`)**

```python
def infer_step_energy(t_start, t_end, nvml_times, nvml_energy_mj):
    """Linear interpolation of cumulative NVML energy between step boundaries."""
    e_start = np.interp(t_start, nvml_times, nvml_energy_mj)
    e_end   = np.interp(t_end,   nvml_times, nvml_energy_mj)
    return e_end - e_start
```

**C.3 — CUDA-synchronised phase timing (`src/trainer/stats/gflownet_stats.py`)**

```python
def on_phase_start(self, phase: str):
    torch.cuda.synchronize()
    self._phase_start[phase] = time.perf_counter()

def on_phase_end(self, phase: str):
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - self._phase_start[phase]) * 1000
    self._phase_records[phase].append(elapsed_ms)
```

**C.4 — Workers configuration (`src/models/gflownet/model.py`)**

```python
gfn_config.num_workers = mc.num_workers
gfn_config.pickle_mp_messages = (mc.num_workers > 0)
```

`pickle_mp_messages=True` is required when `num_workers > 0` to correctly serialise trajectory objects across worker process boundaries.

---

### D. DAG Abstraction and Reward Function

**DAG abstraction.** Molecule construction is formalised as a traversal of a directed acyclic graph (DAG) over partial molecular states. The source node is the empty molecule; each directed edge represents the forward policy selecting a fragment from a fixed vocabulary, an attachment atom on the current partial molecule, and a bond type. The graph is acyclic by construction because fragments are only ever added — no state is ever revisited. A critical property of this representation is that the same terminal molecule can be reached via multiple distinct construction orderings (e.g., attaching fragment A then B yields the same compound as B then A). GFlowNet is specifically designed to handle this many-to-one mapping from trajectories to objects: rather than assigning probability to individual trajectories, it assigns probability to terminal objects by summing flow across all DAG paths leading to each sink node. The Trajectory Balance (TB) loss enforces that this summed flow equals R(x)/Z for every terminal molecule x, where Z is the learned partition function.

**Reward function.** The reward R(x) is derived from a **pre-trained SEH proxy model** — a graph neural network trained to approximate the binding affinity of a completed molecule to soluble epoxide hydrolase (SEH). RDKit serves two distinct roles during trajectory sampling: (1) throughout construction, it manages the partial molecular graph, validates fragment attachment points, enforces valence rules, and joins fragment SMILES strings into a coherent molecular representation; (2) upon trajectory termination, it converts the completed molecule into the graph-structured input required by the proxy. The proxy then returns a continuous binding affinity estimate, which is transformed into R(x). This two-stage evaluation — RDKit graph management followed by proxy inference — is executed on the CPU for every trajectory in every batch, and constitutes the dominant cost of the sampling phase (§3.6).
