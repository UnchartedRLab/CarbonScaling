# CarbonScaling

The source code for this paper "[CarbonScaling: Extending Neural Scaling Laws for Carbon Footprint in Large Language Models](https://arxiv.org/abs/2508.06524)". CarbonScaling is a research codebase for estimating the carbon cost of training large language models under different hardware, parallelism strategies, and datacenter assumptions. It combines a Chinchilla-style LLM scaling model with a detailed accelerator cost model and operational/embodied carbon accounting.

The core question: *given a model size, hardware target, and training-time budget, how much cluster capacity is required, what parallelism strategy is optimal, and what carbon footprint does that imply?*

## Project Structure

```
CarbonScaling/
├── scaling/
│   ├── __init__.py      # Package exports (LLM, GPU presets, util symbols)
│   ├── llm.py           # LLM scaling model, loss proxy, memory estimates, 5D parallelism search
│   ├── gpu.py           # GPU compute/memory/communication cost model + carbon accounting
│   ├── gpu_imp.py       # Hardware presets (V100, A100, H100, B100, TPUv4/v5p, projected)
│   └── util.py          # Cached divisor/factorization helpers, shared constants
├── figure/
│   ├── figure1.py       # Motivation: historical GPU-hour comparison
│   ├── figure3a.py      # Calibration of GPU-hour estimates
│   ├── figure3b.py      # Calibration of carbon estimates
│   ├── figure4a.py      # Carbon scaling laws (B100, ideal & no-embodied baselines)
│   ├── figure4b.py      # Carbon scaling laws (multi-hardware comparison)
│   ├── figure5a.py      # Operational vs embodied carbon by accelerator generation
│   ├── figure5b.py      # Per-accelerator carbon breakdown for fixed model
│   ├── figure6a.py      # Projected future hardware trajectories
│   ├── figure6b.py      # Future-improvement comparison curves (B100-style)
│   ├── figure7a.py      # Effect of datacenter carbon intensity on scaling curves
│   └── figure7b.py      # Operational vs embodied across grid-carbon-intensity scenarios
├── main.py              # Exploratory script: sweeps d_model, compares sparse/dense
├── README.md
└── LICENSE
```

## Module Overview

### `scaling/llm.py` — LLM Scaling Model

The `LLM` class derives all architecture parameters from `d_model` (model width):

- `d_ff = 4 × d_model` (standard Transformer FF ratio)
- Number of layers via a fitted heuristic: `0.10056 × (d_model × d_ff)⁰·³⁷⁵¹`
- Sparsity factor for MoE (dense models force `sparsity_factor=1`)
- Parameter count: `2 × d_model × d_ff × num_layers × sparsity_factor`
- Optimal dataset size (Chinchilla rule): `20 tokens × parameters`
- Critical batch size scaled with compute budget
- Loss estimate via a fitted scaling law

**5D Parallelism Search** (`_search_parallelism`): enumerates combinations of:
- Data parallelism (DP)
- Tensor parallelism split into model-TP and FF-TP
- Pipeline parallelism (PP) with optional interleaving and zero-bubble scheduler
- Expert parallelism (EP, for MoE models)

Each candidate is checked against memory capacity, divisibility constraints, and compute/communication time using a hierarchical network topology model.

### `scaling/gpu.py` — Accelerator Model

The `GPU` class models per-accelerator characteristics:
- **Compute**: peak FLOP/s, SM count, clock, register file
- **Memory**: HBM capacity/bandwidth, L2 capacity/bandwidth
- **Communication**: hierarchical network bandwidths and latencies per level
- **Power**: static and dynamic power (watts)
- **Die area and process node** (for embodied carbon)

Key methods:
- `matmul_time_seconds(lhs_dim, rhs_dim, batch, for_weight_grads)` — realistic GEMM timing
- `allreduce_time_sec(ranks, bytes, level, ...)` — hierarchical all-reduce cost
- `p2p_comm_cost(...)` — point-to-point pipeline & expert parallel communication
- `get_operational_carbon(utilization, years)` — electricity-related CO₂
- `get_operational_carbon_CI(utilization, years, CI)` — with custom carbon intensity
- `get_embodied_carbon(years)` — amortized manufacturing & infrastructure CO₂

**Carbon accounting** considers:
- **Operational**: `dynamic_power × utilization + static_power` → energy → CO₂ at grid carbon intensity (default 323.05 gCO₂/kWh)
- **Embodied**: die-area-scaled manufacturing emissions (per process node) + HBM-scaled memory emissions, amortized over a 6-year service life

### `scaling/gpu_imp.py` — Hardware Preset Catalog

Production hardware:

| Preset | Type |
|---|---|
| `V100_SXM2` | NVIDIA Volta |
| `A100` | NVIDIA Ampere |
| `H100_PCIe` | NVIDIA Hopper (PCIe) |
| `H100_SXM5` | NVIDIA Hopper (SXM) |
| `H800_SXM5` | NVIDIA H800 (China variant) |
| `B100_SXM5` | NVIDIA Blackwell |
| `TPUv4` | Google TPU v4 |
| `TPUv5p` | Google TPU v5p |

Projected / hypothetical variants:

| Preset | Notes |
|---|---|
| `B100_SXM5_projected` | Scaled B100 |
| `B100_SXM5_projected2` | More aggressive scaling |
| `B100_SXM5_projected_agg` | Aggressive scaling |
| `B100_SXM5_algorithm` | Algorithmic improvement only |
| `B100_SXM5_mem` | Memory improvement only |
| `B100_SXM5_allone` | Combined improvements |
| `H100_SXM5_Superpod` | Dense H100 superpod topology |
| `H100_SXM5_Low_Latency` | Reduced network latency |
| `H100_SXM5_Global_NVLink` | Full NVLink across all GPUs |
| `B100_SXM5_Global_NVLink` | Same for B100 |
| `H100_SXM5_Infinite_Network_Low_Latency` | Near-ideal network |
| `B100_SXM5_Infinite_Network_Low_Latency` | Same for B100 |

### `scaling/util.py` — Shared Utilities

- `divisors(N)` — cached sympy divisor list
- `factorizations(N, count, div_constraints)` — ordered factorisations with divisibility constraints
- `closest(list, value)` — nearest-neighbor in sorted list
- `ROUNDING_LIST` — precomputed dense grid of usable rounding values
- `SECONDS_IN_YEAR` — 3.154e7 s/yr
- `TENSOR_CORE_CHUNK_SIZE` — 8 elements

## Environment

Requirements (no pinned lockfile yet):
- Python 3.11+
- `numpy`
- `sympy`
- `matplotlib`

## Quick Start

```python
from scaling.llm import LLM
from scaling.gpu_imp import H100_SXM5
from scaling.util import SECONDS_IN_YEAR

llm = LLM(
    d_model=12288,
    overlap_TP=1,
    overlap_PP=1,
    overlap_DP=0,
    seq_len=2048,
    interleaving=True,
    zero_bubble=True,
    recompute_activation=False,
    zero_stage=0,
    dense=False,
)

cluster_size = llm.cluster_size_required(H100_SXM5, years=0.25)
train_years = llm.record.best_time_sec / SECONDS_IN_YEAR
operational = H100_SXM5.get_operational_carbon(llm.record.utilization_opt, train_years)
embodied = H100_SXM5.get_embodied_carbon(train_years)

print("parameters:", llm.N_param)
print("cluster size:", cluster_size)
print("best utilization:", llm.record.utilization_opt)
print("per-device operational carbon:", operational)
print("per-device embodied carbon:", embodied)
```

### Run the exploratory script

```powershell
python main.py
```

`main.py` sweeps `d_model` from 768 to 49152, constructs sparse MoE variants, and prints parameter counts plus cluster-sizing diagnostics for a user-selectable GPU target.

## Package API

```python
from scaling import LLM, SECONDS_IN_YEAR
from scaling.gpu_imp import A100, H100_SXM5, B100_SXM5, TPUv4
```

### `LLM` methods

| Method | Purpose |
|---|---|
| `cluster_size_required(gpu, years)` | Smallest cluster size finishing within time budget |
| `cluster_size_more(gpu, years, alpha)` | Cluster size where a sub-optimal config (within `alpha × best`) meets budget |
| `optimal_parallelism(gpu, N)` | Search fastest parallelism layout for N GPUs |
| `optimal_parallelism_sub(gpu, N, alpha)` | Same, but populates `second_record` with near-optimal candidates |
| `training_results(gpu, ...)` | Returns total time, utilization, and comm breakdown for a concrete partition |
| `training_memory_reqs_bytes(...)` | Memory required for params + optimizer + gradients + activations |

### `GPU` carbon methods

| Method | Purpose |
|---|---|
| `get_operational_carbon(utilization, years)` | kg CO₂ from electricity |
| `get_operational_carbon_CI(utilization, years, CI)` | Same with custom grid carbon intensity |
| `get_embodied_carbon(years)` | kg CO₂ from manufacturing, amortized |

After search, the best config is stored in `llm.record` (a `RECORD` dataclass):

| Field | Meaning |
|---|---|
| `best_time_sec` | Total training wall-clock time |
| `N_DP_opt`, `N_TP_model_opt`, `N_TP_ff_opt`, `N_PP_opt`, `N_EP_opt` | Optimal parallelism degrees |
| `N_DP_tup_opt`, ... | Per-hierarchy-level partition tuples |
| `num_of_microbatches_opt` | Microbatch count |
| `pp_interleaving_factor_opt` | Pipeline interleaving factor |
| `utilization_opt` | Hardware utilization (arithmetic / total time) |
| `recompute_activations_opt` | Whether activation recomputation is used |
| `tp_time_sec_opt`, `dp_time_sec_opt`, `pp_time_sec_opt`, `latency_time_sec_opt` | Timing breakdown |

## Modeling Notes

### Architecture derivation

- `dense=False` (default): MoE-style sparsity factor scales with model width. Each token activates a subset of experts determined by `sparsity_factor`.
- `dense=True`: forces `sparsity_factor=1`, treating the model as a standard dense Transformer.

### Parallelism search

For a total of N GPUs the search:
1. Factors N into `(N_EP, N_TP, N_DP, N_PP)` respecting divisibility constraints
2. Splits `N_TP` into `N_TP_ff × N_TP_model` within plausible bounds
3. For each valid micro-batch count and pipeline interleaving factor:
   - Runs a fast optimistic check using a flat (single-level) network model
   - Enumerates hierarchy-level partitions of each parallelism dimension
   - Computes full timing including real matmul times, all-reduce, p2p, pipeline bubbles, and overlap assumptions

### Carbon model

**Operational carbon** (per device):
```
energy_kWh = (dynamic_power × utilization + static_power) × hours_running / 1000
co2_kg = energy_kWh × grid_carbon_intensity / 1000
```

**Embodied carbon** (per device, amortized):
```
chip_embodied = die_area_mm² × node_factor(process_nm)
hbm_embodied = hbm_gb × node_factor(hbm_gen)
total_embodied = (chip_embodied + hbm_embodied) × years_running / service_life_years
```

Default service life: 6 years. Default grid carbon intensity: 323.05 gCO₂/kWh.

## Figures

Run from the repository root:

```powershell
python figure\figure1.py
```

Or all at once:

```powershell
Get-ChildItem .\figure\*.py | Sort-Object Name | ForEach-Object { python $_.FullName }
```

| Script | Output PDF | Content |
|---|---|---|
| `figure1.py` | `moti_gpu_hours.pdf` | Motivation / historical GPU-hour comparison |
| `figure3a.py` | `calib_gpu_all.pdf` | Calibration of GPU-hour estimates |
| `figure3b.py` | `calib_gpu_carb.pdf` | Calibration of carbon estimates |
| `figure4a.py` | `carbon_scaling_laws.pdf` | Carbon scaling law for B100 |
| `figure4b.py` | `carbon_scaling_laws2.pdf` | Carbon scaling across hardware families |
| `figure5a.py` | `carbon_total_comparison.pdf` | Operational vs embodied by generation |
| `figure5b.py` | `carbon_single_comparison.pdf` | Per-accelerator carbon for fixed model |
| `figure6a.py` | `carbon_hardware_fut.pdf` | Projected future hardware trajectories |
| `figure6b.py` | `carbon_gpu_future.pdf` | Future-improvement curves (B100-style) |
| `figure7a.py` | `carbon_scaling_CI.pdf` | Carbon intensity effect on scaling curves |
| `figure7b.py` | `carbon_CI_comparison.pdf` | Operational vs embodied across CI scenarios |

Most scripts sweep `d_model` over a hand-built grid at a fixed `0.25` year training horizon.

## Caveats

- This is **research code**, not a packaged library or CLI tool.
- Many experiment settings are hard-coded inside figure scripts.
- There is no dependency lockfile, config system, or test suite.
- Figure scripts are reproducibility scripts for specific plots, not a general-purpose benchmark harness.
- The carbon intensity and embodied-carbon parameters are representative estimates; real values vary by region, fab, and time.

## Citation

If you use this code in published work, please cite:
```python
@misc{jiang2025carbonscalingextendingneuralscaling,
      title={CarbonScaling: Extending Neural Scaling Laws for Carbon Footprint in Large Language Models}, 
      author={Lei Jiang and Fan Chen},
      year={2025},
      eprint={2508.06524},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2508.06524}, 
}
```
