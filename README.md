# BEFLearn — One-Shot Nested Pruning for Resource-Constrained Federated Learning

Reference implementation for the MSc thesis *One-Shot Nested Pruning for Resource
Constrained Federated Learning* (Nathnael Dejene Guta, Addis Ababa Science and
Technology University, Department of Electrical and Computer Engineering, 2026).

Standard federated learning asks every client to upload a full copy of the model each
round. Over a 0.1 Mbps uplink a VGG-11-BN upload takes 48.9 minutes, so the most
constrained devices — often the ones holding the most distinctive data — either stall
the round or are dropped from it.

**BEFLearn** gives each client a model sized to its own bandwidth. The network is
pruned **once, on the server, before round 1**, using a filter-level generalisation of
SNIP scored on a small public proxy set. Constrained clients therefore incur no pruning
computation at any point in training. The resulting sub-networks are *dense* rather
than sparse, so reduced size translates directly into reduced communication, and they
are strictly **nested** (Low ⊆ Mid ⊆ High), so the server recombines different-sized
updates by averaging each parameter over the clients that trained it.

## Headline results (CIFAR-10, VGG-11-BN, 10 clients, 20 rounds)

| Condition | Final acc. (%) | Comm. / round | Round-gating upload |
|---|---|---|---|
| FedAvg (unpruned ceiling) | 68.41 ± 0.60 | 367.0 MB | 48.9 min |
| **BEFLearn** | **67.47 ± 0.27** | **112.5 MB** | **3.1 min** |
| Sandwich | 67.69 ± 0.52 | 112.6 MB | 3.1 min |
| BEFLearn-NU | 67.69 ± 0.11 | 112.4 MB | 3.1 min |
| HeteroFL | 66.36 ± 0.80 | 112.5 MB | 3.1 min |
| Random | 67.27 ± 0.55 | 112.5 MB | 3.1 min |

Total communication falls **69.3 %**; the most constrained client's upload falls
**93.7 %** (36.72 MB → 2.31 MB). The accuracy difference from the unpruned ceiling
(−0.93 ± 0.44 pp) is the same size as the measured repeatability floor of the
simulator (≈1.0 pp), so the study does not resolve whether pruning costs accuracy at
all at these budgets.

Three secondary findings:

- Extracted sub-models are weak standalone classifiers under plain extraction, but
  **nested sandwich supervision** during local training raises the two constrained
  tiers from 15 % and 30 % to **61 % and 62 %** at no extra communication cost.
- **Coverage-aware amplification (γ) is harmful.** Plain containment averaging is the
  correct aggregation rule.
- The saliency criterion contributes through the **per-layer budget**, not through
  which filters it selects — SNIP ties its random control at uniform budgets.

## Tier design

| Tier | Width κ | Parameters | Size | Uplink | Upload / round | Clients |
|---|---|---|---|---|---|---|
| Low | 0.25 | 0.60 M | 2.31 MB | 0.1 Mbps | 184.5 s | 0–4 |
| Mid | 0.50 | 2.41 M | 9.19 MB | 2.0 Mbps | 36.8 s | 5–7 |
| High | 1.00 | 9.63 M | 36.72 MB | 10.0 Mbps | 29.4 s | 8–9 |

Sizes include BatchNorm buffers, since those are transmitted every round. The
quadratic scaling is visible directly: the Low tier at κ = 0.25 retains 6.3 % of the
model, not 25 %, because halving a layer's output channels also halves the next
layer's input channels.

## Repository layout

### Core pipeline

| File | Role |
|---|---|
| `heterofl_vgg11bn_kaggle.py` | VGG-11-BN model, Dirichlet partitioning, HeteroFL baseline, prefix-slice extraction and aggregation machinery |
| `structural_beflearn_kaggle.py` | Structural BEFLearn: SNIP saliency as a function-preserving channel permutation, then nested prefix extraction |
| `local_beflearn.py` | Single-GPU study overlay — local CIFAR-10, disjoint pre-partition proxy holdout, BN handling, γ/CAA strategy, the five base conditions |
| `local_fixes.py` | Cumulative-average BN re-estimation, explicit partition seeding, checkpoint saving, full-proxy SNIP; entry point `run_experiment_v2` |

### Method variants

| File | Role |
|---|---|
| `sandwich.py` / `resnet_sandwich.py` | Nested sandwich training with in-place distillation (VGG / ResNet) |
| `nonuniform_budget.py` | Saliency-derived non-uniform per-layer budgets (greedy nested knapsack, quadratic-cost aware) |
| `gamma_controls.py` | Uniform and mean-normalised γ controls that deconfound the coverage-correction result |
| `masked_condition.py` | Gradient masking vs. structural extraction, with matched BN treatment |
| `positive_variants.py` | Skew-tempered aggregation weights |
| `saliency_v2.py` | Alternative filter-level group-reduction criteria |
| `run_random_noCAA.py` | Random ordering, uniform budgets, containment-only aggregation |

### Structure solvers

The tier widths can be *solved* rather than fixed, on the server, from the proxy set.

| File | Role |
|---|---|
| `admm_solver.py` | ADMM split on the nested structure problem |
| `lagrangian_solver.py` | Shadow-price nested allocation with a validity-checked dual bound |
| `shadow_solver.py` | Learned shadow-price allocation |
| `vgg_groups.py` | Dependency-group adapter so the solvers run on VGG-11-BN unchanged |
| `resnet_beflearn.py` | ResNet-18 port (coupled residual-stream groups) |
| `solve_and_run.py`, `solve_and_run_v2.py` | Solve → export structure → run federated, end to end |
| `structure_admm.json`, `structure_admm_vgg.json` | Exported solved width vectors |

### Runners and checks

| File | Role |
|---|---|
| `sanity_local.py` | Pre-study gate: nesting, 2-round liveness, γ activity |
| `resnet_gate.py` | ResNet port gate on the real proxy set |
| `run_local_study.py`, `run_nights.py`, `run_resnet_study.py` | Crash-safe study runners (per-run CSV, auto-skip, auto-merge) |
| `posthoc_tier_eval.py` | Post-hoc recovery on saved checkpoints: BN-recalibration ablation, fine-tuning, distillation |
| `run_*.sh` | The exact command sequences used for each batch of runs |

## Requirements

```
Python 3.10+
torch==2.5.1
flwr[simulation]==1.7.0
numpy, pandas
```

Experiments were run on a single NVIDIA RTX 4070 laptop GPU (8 GB) under WSL2, with
four parallel Ray virtual-client actors at 0.25 GPU each. All runs were executed on
this one machine, so hardware and library effects are constant across conditions.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.5.1 "flwr[simulation]==1.7.0" numpy pandas
```

## Running

```bash
# 1. Gate — nesting, liveness, γ activity (~10 min; downloads CIFAR-10 on first run)
python sanity_local.py

# 2. A single run
python local_fixes.py BEFLearn 42 --rounds 20

# 3. The study — one CSV per run in ./results, completed runs auto-skipped
python run_local_study.py BEFLearn Random HeteroFL
python run_local_study.py FedAvg

# 4. Solved structures (either architecture)
python solve_and_run_v2.py admm 42 --arch vgg
python solve_and_run_v2.py admm 42 --arch resnet --sandwich

# 5. Post-hoc recovery on saved checkpoints
python posthoc_tier_eval.py
```

Each finished run writes `results/run_<condition>_seed<seed>.csv` immediately and
re-merges `results/all_results.csv`; re-running the same command resumes rather than
restarts. Checkpoints land in `results/ckpt/`. Both directories, and the CIFAR-10
download in `data/`, are gitignored.

`ulimit -n 4096` is worth setting — Ray opens many file handles.

## Condition names

The condition names accepted by the runners predate the thesis text and do not match
it. The gamma correction was on by default while it was still the proposed rule, so:

| Name to pass on the command line | Thesis name (Table 4.1) |
|---|---|
| `BEFLearn-noCAA` | **BEFLearn** — containment only, 67.47 ± 0.27 % |
| `BEFLearn` | **BEFLearn + γ** — containment + coverage correction, 62.61 ± 1.36 % |
| `Random-noCAA` | **Random** — containment only |
| `Random` | **Random + γ** |
| `BEFLearn-uniform` / `BEFLearn-relative` | **BEFLearn + γ (uniform)** / **(relative)** |

To reproduce the headline result of the thesis, run `BEFLearn-noCAA`. Since gamma
turned out to be harmful, the condition that keeps it is the ablation, not the method.

Other suffixes: `-r50` (fifty-round horizon), `-part7` / `-part2026` (alternative
Dirichlet draws), `-NU` (saliency-derived non-uniform budgets), `-low0125` (halved Low
budget, κ_L = 0.125), `-temp05` / `-temp00` (skew-tempered weights at q = 0.5, 0),
`-repeat` (the identical-seed pair measuring the repeatability floor), `-admm` (solved
structure), `RN-` and `VG-` for the residual and sequential architectures.

## Training protocol

All ten clients participate in every round. T = 20 rounds, E = 3 local epochs, Adam at
learning rate 1e-3 with optimizer state reinitialised each round, batch size 16,
gradient clipping at global L2 norm 0.5. No augmentation, no LR schedule, no extra
regularisation. Data is partitioned by Dirichlet α = 0.5; the primary realisation is
extreme, with one client holding 64.8 % of the training set. Seeds 42, 123 and 2024,
reported as mean ± standard deviation.

Federated simulation under a parallel actor pool is not bitwise reproducible —
aggregation order is scheduling-dependent and floating-point summation is not
associative. Two identical-seed executions differ by 0.91 pp in final global accuracy.
Differences below roughly one percentage point globally, and three and a half in the
Mid tier, are not resolved by this study.

## Citation

```bibtex
@mastersthesis{guta2026beflearn,
  author  = {Nathnael Dejene Guta},
  title   = {One-Shot Nested Pruning for Resource Constrained Federated Learning},
  school  = {Addis Ababa Science and Technology University},
  address = {Addis Ababa, Ethiopia},
  year    = {2026},
  type    = {{MSc} Thesis}
}
```

## License

MIT — see [LICENSE](LICENSE).
