# EAMS reproducibility and research artifact

This document accompanies the combined EAMS simulator and local Kubernetes/Istio prototype. All reported carbon and latency results are **simulation/model outputs**, not measured datacenter carbon emissions or production SLOs.

## Reference revisions and data

- Frozen annual simulation commit: `2939f89dec3a0ddab3bb956b442e840029d98454`.
- CarbonCast upstream: `https://github.com/UMass-LIDS/CarbonCast`, source revision `12d6989beb30d2d1a48ea8ef8c0c83745d4dac9d`.
- Simulation configuration: `configs/real_carboncast_constrained.yaml`, plus `configs/real_carboncast_constrained_eta020.yaml` for the alternative switching penalty.
- Simulation: 8,760 hourly epochs in 2021, ten electricity grids, three synthetic user groups, three synthetic services.
- Processed CarbonCast input audited SHA-256: `0a02208a0126ef0b753426e5c843e2093e13028e79b171f3dc661ee6d248d3e1` (a **recorded prior audit result**, not a guarantee a fresh preprocessing pass matches).
- CarbonCast input uses **direct, production-based** historical grid intensity. Processing parses UTC, drops duplicate timestamps, and computes hourly means; the 2021 evaluation window has no missing hourly timestamps or invalid carbon values. Carbon observation is delayed one hour and initial delayed observations are backfilled.

## Environment

From the checkout root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
PYTHONPATH=. python3 -m pytest tests/ -q
python3 --version
python3 -m pip freeze > local_environment_freeze.txt
```

The previous integration test ran **21 passed**. Counts may differ with later commits. Don't commit `.venv` or other local environment contents.

## Prepare inputs

```bash
PYTHONPATH=. python3 scripts/prepare_carboncast.py \
  --config configs/real_carboncast_constrained.yaml
shasum -a 256 data/processed/carbon_hourly.csv
```

Compare the SHA-256 with the audited value above. If it differs, investigate source commit, preprocessing version, missing rows, float serialization, and environment before claiming byte-identical preparation. The repository does not distribute the upstream CarbonCast CSVs; respect upstream licensing.

## Reproduce the annual comparison

Use the frozen revision for the **strict** historical experiment, ideally in a separate Git worktree to preserve the current monorepo checkout:

```bash
git worktree add --detach ../EAMS-frozen-2939f89 2939f89dec3a0ddab3bb956b442e840029d98454
cd ../EAMS-frozen-2939f89
# Install requirements and prepare the dataset as above in this worktree.
PYTHONPATH=. python3 -m eams.cli main \
  --config configs/real_carboncast_constrained.yaml --days 365
# Archive the generated outputs BEFORE running the alternative configuration:
PYTHONPATH=. python3 -m eams.cli main \
  --config configs/real_carboncast_constrained_eta020.yaml --days 365
```

The two configurations may overwrite the same scenario output directory. A **separate verification helper** avoids that by writing distinct annual trace CSVs for each policy; it is included in `scripts/verify_eams_reproducibility.py` when this package has been installed into the combined repository. To invoke it in the frozen worktree without modifying that historical checkout:

```bash
PYTHONPATH=. python3 ../EAMS-Carbon-Routing/scripts/verify_eams_reproducibility.py --annual-only
```

The strict helper refuses to run if the current checkout's Git `HEAD` differs from the frozen commit. It writes `results/repro_verification/annual_comparison_checks.csv`, `annual_manifest.json`, and individual annual traces. It does **not** overwrite the CLI's scenario output directory.

Previously verified complete-year values (kg modeled emissions / percent reduction / route-change epochs): Latency-only `845.6840 / 0 / 4`; Carbon-only `405.9074 / 52.0025 / 4766`; Static-best `430.5580 / 49.0876 / 0`; EAMS-greedy `525.2963 / 37.8850 / 3240`; EAMS 0.50 `430.0322 / 49.1498 / 16`; EAMS 0.20 `412.3448 / 51.2413 / 2038`; Oracle `402.4161 / 52.4153 / 4918`. All seven passed rounding-tolerance checks in the user's completed local annual rerun. Published aggregate results are not substitutes for raw traces.

## Reproduce paired multi-seed results

From the **current integrated repository** with `results/reviewer_multiseed_heldout/all_runs.csv` present:

```bash
PYTHONPATH=. python3 scripts/verify_eams_reproducibility.py --stats-only
```

The verifier uses five independent workload seeds, averaging each seed's two held-out weeks before applying a paired Student-t 95% interval (df = 4); ten seed-week runs are **not ten independent seeds**. The previous independent recalculation agreed with the saved paired CSV to floating-point precision. The carbon-reduction difference EAMS 0.20 minus Simple LP 0.20 was `-0.33602` percentage points, 95% CI `[-0.39038, -0.28167]`; route-change difference `-9.4`, 95% CI `[-12.97720, -5.82280]`. These are within-model comparisons, not cross-workload real-world generalization.

To regenerate the multi-seed data (expensive compared to calculating statistics):

```bash
PYTHONPATH=. python3 scripts/eams_multiseed_heldout.py --help
```

Inspect the script's options before rerunning. Inputs are synthetic, not production demand traces.

## Optimizer scalability

```bash
PYTHONPATH=. python3 scripts/eams_lp_scalability_benchmark.py --repeats 3
```

This writes `results/reviewer_lp_scalability/{summary.csv,raw_runs.csv,manifest.json}` by default. Recorded median optimization times: 90 routes `1.53 ms`, 300 `5.84 ms`, 1,000 `25.00 ms`, 4,000 `445.56 ms`, 5,000 `368.93 ms`, 10,000 `1,981.48 ms`. All six synthetic **fully eligible** cases passed; the benchmark excludes network propagation and production deployment, uses three repetitions, and does not prove any asymptotic complexity guarantee. A result CSV should be accompanied by the raw run CSV and machine/environment metadata from the actual run (strip absolute local paths before publishing).

## Ablation, recovery, safety and local Istio proof of concept

```bash
PYTHONPATH=. python3 scripts/eams_controller_ablation.py --help
PYTHONPATH=. python3 scripts/eams_recovery_trajectories.py --help
PYTHONPATH=. python3 scripts/eams_safety_headroom_audit.py --help
```

Each command documents experiment-specific parameters. Curated outputs, when available, may be checked into `artifacts/research_runs/`. These scripts are not all executed by the annual reproducibility helper. The local Istio proof of concept is documented in [`prototype/istio/README.md`](prototype/istio/README.md); deployment commands alter a live test cluster and should only be run after verifying the Kubernetes context. Istio traffic distribution is not a measured carbon-reduction experiment.

## Artifact file inventory and provenance

`artifacts/research_runs/` is populated **only from real files already on the author's local disk** using the companion artifact-collection script. The collector never invents results. It includes available multi-seed CSVs, scalability CSVs, ablation results, recovery comparisons and verification checks, and a checksummed inventory. Missing local results are reported as missing, not presented as successfully collected. Do not substitute smoke-test CSVs for full experiments.

The report from `scripts/verify_eams_reproducibility.py` may contain local machine paths in its JSON manifests; the collector intentionally publishes selected CSV outputs and a minimal source-file checksum inventory, **not** raw manifests containing personal filesystem paths. If publishing additional manifests, inspect and redact local paths first.

## Research limitations and blind review

The project uses historical carbon observations but synthetic workload demand, assumed CPU energy/PUE and pricing, and modeled geographic RTT plus queueing. It does not validate real datacenter power, inter-region dependency placement, physical failover convergence, or production p95. The Oracle sees evaluation-time carbon and is not deployable. This repository is publicly author-identifiable; do not link it in a double-anonymous submission unless venue policy permits the disclosure. The historical frozen commit and integrated prototype commit identify different software scopes.

## Full-year carbon–demand factorial and Simple LP comparison

From the repository root, install the declared dependencies and prepare the pinned CarbonCast input as described above. The following commands use the original constrained configuration, 365 days from 2021-01-01 UTC, and hourly epochs. Choose fresh output directories; existing `all_runs.csv` files cause the scripts to refuse overwrite.

```bash
PYTHONPATH=. python3 scripts/eams_carbon_demand_factorial.py --output results/reproduce_factorial
PYTHONPATH=. python3 scripts/eams_annual_simple_lp.py --output results/reproduce_simple_lp
```

The first command runs 16 policy/scenario combinations; the second runs 28 and includes the first experiment's policy set. For the seven-policy annual comparison alone, use `--annual-only` with a different fresh output directory. The four cells are A (both fixed), B (varying demand only), C (varying carbon only), and D (both varying). Fixed demand preserves each user–service pair's annual request volume; fixed carbon uses each region's annual mean for both true and observed intensity. Static-best is refitted per cell with hindsight. These are descriptive controlled contrasts for one synthetic workload realization, not universal causal estimates. Oracle is an instantaneous perfect-carbon-information comparator, not an intertemporal optimum.

Published CSVs are in `artifacts/research_runs/carbon_demand_factorial/` and `artifacts/research_runs/annual_simple_lp/`. Each directory includes all_runs, adaptive gaps, factorial contrasts, and hourly traces; the latter also contains annual_comparison.csv. The scripts abort before producing contrasts if any run fails or recorded modeled cell-level SLO violations, overload, budget relaxation, or fallback events are detected. This is internal model consistency, not production safety validation.

Recorded cell D results (kg, reduction %, route-change epochs, LP executions): EAMS 0.20 (412.3448, 51.2413, 2038, 5563); Simple LP 0.20 (409.0114, 51.6354, 2638, 8760); EAMS 0.50 (430.0322, 49.1498, 16, 4848); Simple LP 0.50 (430.4343, 49.1022, 31, 8760). Compare numerical outputs with tolerance, not byte equality across dependency versions.

The older seven-policy historical reproduction and these extended experiments have distinct scopes. The inventory records published CSV hashes, not the Git revision of each execution. Retain the original local run manifests for exact execution provenance; inspect identifying paths and commit identifiers before sharing in blind review.

## Final sensitivity analyses

From the repository root with dependencies and pinned CarbonCast data prepared, use fresh output directories:

```bash
PYTHONPATH=. python3 scripts/eams_capacity_carbon_regimes.py --workers 4 --output results/reproduce_capacity
PYTHONPATH=. python3 scripts/eams_latency_stress.py --out results/reproduce_rtt
python3 scripts/eams_switching_break_even.py --out results/reproduce_switching
python3 scripts/draw_capacity_heatmap.py --input artifacts/research_runs/capacity_carbon_regimes/adaptive_gaps.csv --output results/reproduce_figures/capacity_regimes
python3 scripts/draw_recovery_trajectory.py --output results/reproduce_figures/recovery.pdf
python3 scripts/draw_architecture.py
PYTHONPATH=. python3 scripts/verify_eams_reproducibility.py --stats-only --multiseed artifacts/research_runs/multiseed/all_runs.csv --output results/reproduce_stats
```

Capacity sweep: full 2021, seed 7, variable demand, Oregon and Stockholm cores scaled by 0.5/1/2/4, regional carbon deviations scaled nominally by 0/0.5/1/1.5/2; negative intensities clipped and means renormalized. All 100 hourly policy traces and 20 regional input summaries are retained. Eligibility and hindsight Static-best are recomputed per scenario. Realized variability differs from nominal after clipping. RTT stress evaluates unchanged nominal routing under uniform additive 0/5/10/20 ms RTT errors over January 1–7, 2021; these are analytical latency results. Switching-overhead thresholds use a hypothetical constant emissions charge per epoch with churn exceeding 1%, not measured actuation energy. Full-precision analysis outputs are separate from the manuscript figure made using rounded values. The final_figures directory preserves the manuscript figure files, including the labeled recovery PNG; the recovery script regenerates the underlying plot, not necessarily identical typography. Check numerical values with tolerances across dependency versions. The inventory checks file integrity, not independent execution. For anonymous snapshots without Git history, use the summary/statistics checks above; strict historical replay requires the original revision in a separate checkout.

## Extended routing controls and robustness evaluation

The following additional studies extend the frozen annual
evaluation. Archived outputs are available under
`artifacts/research_runs/`.

| Experiment | Script | Artifact directory |
|---|---|---|
| Demand and carbon controls | `scripts/eams_demand_carbon_controls.py` | `reviewer_demand_carbon_controls/` |
| Multi-seed evaluation | `scripts/eams_r3_multiseed.py` | `reviewer_r3_multiseed/` |
| Recovery and trigger mechanisms | `scripts/eams_r4_r6_mechanisms.py` | `reviewer_r4_r6/` |
| Normalization sensitivity | `scripts/eams_r5_normalization.py` | `reviewer_r5_normalization/` |
| Capacity, bursty demand and equivalence | `scripts/eams_reviewer_r32_r34.py` | `reviewer_r32_r34/` |

Inspect the archived manifests and each script's `--help`
before reproduction. Use the pinned CarbonCast input and
fresh output directories.

The multi-seed evaluation uses seeds 7, 11, 19, 33 and 47.
These seeds vary synthetic demand realizations; they do
not establish generalization across carbon years or
geographic subsets.

The capacity and bursty workload experiments characterize
sensitivity within the evaluated model assumptions.
Oracle-gap capture is scenario-dependent.

File checksums establish artifact integrity, not
independent scientific reproduction. Smoke-test outputs
must not be substituted for publication results.
