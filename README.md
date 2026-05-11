# Profiling and Optimising Energy Efficiency in GFlowNet Molecular Generation

A systematic energy profiling study of GFlowNet training on the SEH (soluble epoxide hydrolase) fragment docking task. The project instruments a ~600M-parameter GraphTransformerGFN model with three measurement modes — timing-only, CodeCarbon end-to-end energy tracking, and fine-grained CUDA-synchronised per-phase profiling — to identify where energy is spent during training and quantify the impact of a concrete optimisation.

## Key Findings

**94.4% of each training step is spent on CPU-bound molecular sampling**, leaving the GPU idle at <13% utilisation. The forward pass, backward pass, and optimizer update together account for only ~5.6% of wall time. This means a hypothetical 10× GPU speedup would reduce total step time by less than 6%.

<p align="center">
  <img src="analysis/plots/baseline/5d_sampling_phase.png" width="700" alt="Step time decomposition showing sampling dominance"/>
</p>

**A `num_workers=4` optimisation reduces energy consumption by ~47%** by overlapping CPU sampling with GPU execution. This delivers a ~1.9× speedup across all batch sizes, cutting total energy from 34.2 → 19.1 Wh (BS64) and 27.9 → 14.3 Wh (BS256).

<p align="center">
  <img src="analysis/plots/comparison/2_energy_comparison.png" width="700" alt="Energy comparison: baseline vs workers"/>
</p>

**Total system power is constant at ~430 W regardless of batch size.** The apparent energy savings at larger batch sizes are entirely duration-driven. GPU contributes only 14–15% of total energy; the remaining ~85% is CPU/RAM infrastructure overhead (measured at the node level by CodeCarbon).

| Config | BS | Elapsed (s) | Energy (Wh) | Mol/s | GPU Util (%) | Sampling (ms) |
|--------|---:|------------:|------------:|------:|-------------:|--------------:|
| Baseline | 64 | 287.0 ± 1.8 | 34.22 | 78.0 | 13.2 | 731.5 |
| Baseline | 128 | 263.0 ± 1.2 | 31.78 | 102.2 | 12.8 | 1,120.6 |
| Baseline | 256 | 233.9 ± 4.8 | 27.87 | 136.9 | 12.5 | 1,690.8 |
| 4 Workers | 64 | 160.3 ± 5.3 | 19.12 | 139.9 | 17.8 | 312.4 |
| 4 Workers | 128 | 130.4 ± 5.4 | 16.36 | 206.4 | 17.5 | 426.0 |
| 4 Workers | 256 | 124.4 ± 3.4 | 14.30 | 257.5 | 16.1 | 656.2 |

## What I Built

This project extends a provided training framework with:

- **GFlowNet model integration** — an adapter layer (`src/models/gflownet/model.py`) that bridges the framework's trainer/stats abstraction with the `gflownet_lib` research library, handling pickling issues for multiprocessing, seed management, and stats hook injection without modifying either codebase.

- **Three-mode measurement system** (`src/trainer/stats/gflownet_stats.py`) — timing-only (zero-overhead baseline), CodeCarbon energy tracking (end-to-end GPU/CPU/RAM), and fine-grained CUDA-synchronised per-phase profiling with background NVML polling at 500ms intervals. All modes satisfy <0.2% overhead relative to uninstrumented training.

- **Experiment orchestration** (`scripts/run_experiments.sh`, `scripts/run_optimised_experiments.sh`) — automated Slurm job scripts that sweep batch sizes {64, 128, 256} × 3 seeds × 3 measurement modes × {baseline, workers}, producing the full experimental matrix.

- **Analysis pipeline** — Jupyter notebooks that process raw CSVs into the figures and tables in the report, including timeline visualisation, phase decomposition, and baseline-vs-workers comparison.

## Repository Structure

```
├── src/                          # Framework source code
│   ├── models/
│   │   ├── gflownet/model.py     # GFlowNet adapter (my contribution)
│   │   └── gpt2/                 # GPT-2 model (starter code)
│   ├── trainer/
│   │   ├── base.py               # Abstract trainer interface
│   │   └── stats/
│   │       ├── gflownet_stats.py # Three-mode measurement system (my contribution)
│   │       └── codecarbon.py     # CodeCarbon wrapper
│   ├── config/                   # Auto-discovery config system
│   ├── data/                     # Dataset loading
│   └── auto_discovery/           # Plugin registration system
├── analysis/                     # Experiment results and analysis
│   ├── notebooks/                # Jupyter analysis notebooks
│   ├── plots/                    # Generated figures (baseline, workers, comparison)
│   └── results/                  # Raw experiment CSVs
├── paper/                        # IEEE-formatted research paper
│   ├── article.tex               # LaTeX source
│   ├── article.pdf               # Compiled paper
│   └── sections/                 # Paper sections
├── docs/                         # Technical documentation
│   ├── report.md                 # Full analysis report (markdown)
│   ├── gflownet-integration.md   # Integration architecture
│   ├── model-architecture.md     # Model adapter design
│   ├── measurement-methodology.md # Measurement system design
│   └── parameter-justification.md # Config parameter rationale
├── config/                       # Slurm and job configuration
├── scripts/                      # Experiment launch scripts
├── launch.py                     # CLI entry point
└── requirements.txt              # Python dependencies
```

## Hardware

Experiments were run on an NVIDIA RTX 5000 Ada Generation GPU with 4 allocated CPUs from an AMD EPYC 9474F (192 logical CPUs total), 16 GB RAM, managed by a Slurm cluster.

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Run a basic training experiment (timing mode)
python launch.py --model gflownet \
    --trainer_stats gflownet \
    --trainer_stats_configs.gflownet.mode timing \
    --model_configs.gflownet.num_training_steps 125 \
    --model_configs.gflownet.batch_size 256

# Run with energy measurement
python launch.py --model gflownet \
    --trainer_stats gflownet \
    --trainer_stats_configs.gflownet.mode energy

# Run with fine-grained CUDA-synchronised profiling
python launch.py --model gflownet \
    --trainer_stats gflownet \
    --trainer_stats_configs.gflownet.mode finegrained \
    --trainer_stats_configs.gflownet.poll_interval_ms 500

# Enable workers optimisation
python launch.py --model gflownet \
    --trainer_stats gflownet \
    --model_configs.gflownet.num_workers 4
```

See `python launch.py --help` for all configuration options, or consult the [documentation](docs/ToC.md).

## Acknowledgements

This project was developed as part of a graduate course on sustainability in systems design. The training framework (config system, auto-discovery, base trainer, GPT-2 example) was provided as starter code; the GFlowNet integration, measurement system, experiment design, and analysis are my own work.
