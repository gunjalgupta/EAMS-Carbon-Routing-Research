# EAMS — Safe and Stable Carbon-Aware Routing for Interactive Microservices

Research implementation for **“Safe and Stable Carbon-Aware Routing for Interactive Microservices: When Does Time Actually Matter?”**

EAMS routes interactive requests among ten modeled cloud regions under conservative latency-eligibility, regional capacity and cost constraints. Its controller combines carbon-intensity estimation, a switching-regularized linear program, event-triggered optimization, hysteresis and feasibility checks. The objective is to quantify the **carbon–routing-stability trade-off**, not to claim production-safe carbon reduction.

> **Research scope:** The main annual experiment combines **real historical hourly grid-intensity data (CarbonCast, 2021)** with a **synthetic three-user-region, three-service workload**, an analytical queueing/latency model and an assumed dynamic power model. Reported kilograms are **modeled operational emissions**, not measured datacenter emissions. The Kubernetes/Istio experiment is a local control-plane proof of concept, not a production-scale carbon measurement.

## Corrected full-year results

**8,760 hourly epochs; 2021; 10 mapped grids; 365 days; rho_max = 0.8.** Both EAMS settings were evaluated without retuning on the annual window. Results are from the locally reported completed runs; see [`results/paper/annual_comparison.csv`](results/paper/annual_comparison.csv). The `EAMS 0.20` row was produced using the alternate configuration; all other rows use the same scenario settings.

| Policy | Modeled CO₂ (kg) | Reduction vs latency-only | Route changes | Cell-level p95 SLO violations |
|---|---:|---:|---:|---:|
| Latency-only | 845.68 | 0.00% | 4 | 0% |
| Carbon-only | 405.91 | 52.00% | 4,766 | 0% |
| Static-best (fixed plan) | 430.56 | 49.09% | 0 | 0% |
| EAMS-greedy | 525.30 | 37.89% | 3,240 | 0% |
| **EAMS, switch penalty 0.50** | **430.03** | **49.15%** | **16** | **0%** |
| **EAMS, switch penalty 0.20** | **412.34** | **51.24%** | **2,038** | **0%** |
| Oracle (true observed evaluation-time intensities) | 402.42 | 52.42% | 4,918 | 0% |

The **Oracle–Static-best difference is 3.33 percentage points** in this scenario. EAMS 0.20 makes 58.6% fewer route changes than Oracle but has 1.18 percentage points lower carbon reduction. All policies satisfy the *modeled cell-level* p95 criterion; individual request SLO exceedances remain nonzero (about 0.77–1.10%). Neither observation is a real-world SLO guarantee.

## Setup

Requires a supported Python 3 environment and Git. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pytest -q
```

The test count depends on the checked-out commit; confirm the final count with the command above. For a smoke test using **synthetic demo carbon** (never cite as experimental evidence):

```bash
PYTHONPATH=. python3 -m eams.cli main --config configs/demo.yaml --days 1
```

## Reproduce the 2021 annual comparison

First prepare the open **CarbonCast** dataset, as documented in [`data/README.md`](data/README.md):

```bash
PYTHONPATH=. python3 scripts/prepare_carboncast.py --config configs/real_carboncast_constrained.yaml
```

Check that `data/processed/carbon_hourly.csv` exists before running. The dataset is **not included in this repository**.

Run the original controller (switch penalty = 0.50):

```bash
PYTHONPATH=. python3 -m eams.cli main --config configs/real_carboncast_constrained.yaml --days 365
```

**Preserve the generated `results/` output locally** before the next command: the two configs share the same scenario name and may overwrite outputs.

Run the alternate controller (switch penalty = 0.20):

```bash
PYTHONPATH=. python3 -m eams.cli main --config configs/real_carboncast_constrained_eta020.yaml --days 365
```

The first config fixes the experimental workload seed, carbon signal, mapping, headroom, cost multiplier, and energy assumptions. The alternate config changes the policy switching penalty. For complete assumptions, inspect both files. The `0.20` configuration was selected using an earlier hold-out experiment; this study is not a claim of global parameter optimality.

## Repository layout

```text
eams/           Simulator, optimization and metrics
configs/        Data/scenario and controller configurations
scripts/        Data preparation and sensitivity experiments
tests/          Regression tests
data/           Download and preprocessing documentation
results/paper/   Curated reported annual metrics (not raw traces)
```

Some historical helper scripts remain at the repository root. They are intentionally retained rather than moved without verifying import and invocation paths. The separate Kubernetes/Istio prototype is **not** included here unless separately added.

## Modeling and validity boundaries

- **Energy:** dynamic busy-core energy per request, set from assumed CPU time and an 8 W-per-busy-core baseline; multiplied by assumed region PUE and location-based average grid intensity. Idle power, embodied emissions, and measured server energy are excluded. Uniform power scaling changes absolute modeled emissions, not necessarily percent savings.
- **Latency:** geographic RTT approximation plus analytical M/M/c waiting and service-time distributions; the p95 of a mixture of routed traffic is evaluated, not the mean of component p95s. No direct production tail-latency validation.
- **Safety:** conservative route-eligibility and capacity checks, with explicit infeasibility rather than treating an infeasible fallback as safe. `slo_viol_cell_pct` and `slo_viol_any_epoch_pct` measure modeled p95 misses; `slo_viol_req_pct` measures model-estimated individual request exceedances.
- **Workload:** synthetic demand (three user areas, three microservices). An independent bursty/geographically-skewed synthetic workload was also tested, but it is not a production trace.
- **Carbon observations:** the online controller uses lagged/estimated observations rather than true evaluation-time intensity. Oracle is a hindsight comparison, not a deployable policy.
- **Stability:** stronger switching penalties can lock the controller into higher-carbon allocations after disruptions; see the accompanying paper for missing-signal and regional-failure analyses.
- **Scope:** fully replicated ingress routing, fixed regional resources, no cross-region service dependency modeling, and historical grid intensities from 2021.

## Metrics

`carbon_kg`, `carbon_reduction_pct`, `p95_mean_ms`, `p95_max_ms`, `slo_viol_cell_pct`, `slo_viol_any_epoch_pct`, `slo_viol_req_pct`, `churn_pct`, `route_changes`, `stability_pct`, `overload_epochs`, `fallbacks`, `lp_runs`, and `solve_ms_mean` are reported by `eams/simulate.py` and the CLI. Route-change counts are thresholded change events; churn measures a different quantity. Infeasible scenarios should not be presented as zero-violation successes.

## Data and citation

The primary evaluation uses the open [CarbonCast project](https://github.com/UMass-LIDS/CarbonCast), not Electricity Maps. Alternative Electricity Maps preparation utilities are provided but were **not used** for the quoted annual comparison. See [data documentation](data/README.md) for dataset origin, coverage and license details. Cite both the software and CarbonCast's original publication.

Authors: **Gunjal Gupta** and **Nikita Goyal**. Code: MIT License (`LICENSE`). This is an identified public repository; do **not** use its URL for a double-anonymous submission unless the venue permits that disclosure.
