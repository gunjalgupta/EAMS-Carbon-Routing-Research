# Demand Following vs. Carbon Following: Characterizing Adaptive Routing in Interactive Microservices

**Research implementation** for *Demand Following vs. Carbon Following: Characterizing Adaptive Routing in Interactive Microservices*

EAMS investigates whether hourly carbon-aware request routing can reduce **modeled operational emissions** while respecting analytical latency and capacity constraints and limiting disruptive routing changes. The repository contains (1) a research simulator and optimization policies and (2) a local Kubernetes/Istio proof of concept that translates computed route fractions into weighted HTTP traffic routing.

> **Evidence boundary.** The annual evaluation uses real historical **grid carbon-intensity traces** (CarbonCast, 2021), but **synthetic** microservice demand, analytically estimated network/queueing latency, and assumed CPU energy/PUE. Reported emissions are **modeled**, not measured datacenter CO₂. The three-backend Istio prototype validates local routing actuation, not ten physical cloud regions, production SLOs, or real-world emissions savings.

## Main results: 2021 annual experiment

**8,760 hourly control epochs · 10 mapped electricity grids · 3 user groups · 3 services · capacity utilization cap 0.8.** An independent local rerun of all seven policies reproduced the reported annual values within rounding tolerance using the frozen research revision `2939f89dec3a0ddab3bb956b442e840029d98454`.

| Policy | Modeled emissions (kg CO₂e) | Reduction vs. latency-only | Route-change epochs | Modeled cell-level p95 SLO violations |
|---|---:|---:|---:|---:|
| Latency-only | 845.68 | 0.00% | 4 | 0% |
| Carbon-only | 405.91 | 52.00% | 4,766 | 0% |
| Static-best (fixed plan) | 430.56 | 49.09% | 0 | 0% |
| EAMS-greedy | 525.30 | 37.89% | 3,240 | 0% |
| EAMS, switching penalty 0.50 | 430.03 | 49.15% | 16 | 0% |
| **EAMS, switching penalty 0.20** | **412.34** | **51.24%** | **2,038** | **0%** |
| Oracle (hindsight intensity) | 402.42 | 52.42% | 4,918 | 0% |

EAMS 0.20 obtains 1.18 percentage points less modeled carbon reduction than Oracle while producing approximately 58.6% fewer route-change epochs. The Oracle–Static-best gap is only 3.33 percentage points in this scenario. All policies pass the **modeled per-cell p95 constraint**; model-estimated individual request-level exceedances are nonzero (about 0.77%–1.10%). No real-world SLO guarantee follows from these results. See [`results/paper/annual_comparison.csv`](results/paper/annual_comparison.csv) for the curated annual comparison.

## Repository map

```text
eams/                  Simulator, policies, mathematical models and metrics
configs/               Scenario and controller configurations
scripts/               CarbonCast preparation and research experiments
tests/                 Simulator regression tests
data/                  Data instructions and local, untracked inputs
results/paper/          Curated paper results (raw experimental traces may be local)
prototype/istio/        Local Kubernetes/Istio integration
  manifests/            Namespace, workloads, DestinationRule, VirtualService
  scripts/              Setup, cleanup, adapter, replay, failover, routing tests
  README.md             Prototype setup and troubleshooting
requirements.txt        Python dependencies
```

Some research experiment scripts may still be untracked locally on the integration branch. A file mentioned below should be used only after it is added to the repository; the historical results table is not a promise that every supplementary experiment script is already tracked.

## Quick start: simulator

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
PYTHONPATH=. python3 -m pytest tests/ -q
```

At the verified integration stage, the simulator's **21 tests passed**. Test counts may change across commits. Run a **synthetic demo only** (not a paper-result reproduction):

```bash
PYTHONPATH=. python3 -m eams.cli main --config configs/demo.yaml --days 1
```

## CarbonCast data and provenance

The annual experiment uses **direct, production-based historical hourly grid carbon intensity** from [UMass-LIDS/CarbonCast](https://github.com/UMass-LIDS/CarbonCast), source revision:

```text
12d6989beb30d2d1a48ea8ef8c0c83745d4dac9d
```

The ten mapped grid zones are **PJM, NYISO, ISNE, BPAT, CISO, DE, SE, NL, PL and ES**. Preparation reads the original `*_direct_emissions.csv` for each selected grid, parses timestamps as UTC, retains the first duplicate timestamp if present, and resamples to hourly means. No general gap-interpolation operation occurs in `scripts/prepare_carboncast.py`; the audited processed input has complete coverage across all ten grids in the 8,760 evaluation hours of 2021. The first shifted observation is backfilled to initialize the one-hour observation lag. The missing *2022-01-01 00:00 UTC* boundary timestamp is outside the evaluation window.

To prepare the data (the original CSVs are **not** stored in the public repository):

```bash
PYTHONPATH=. python3 scripts/prepare_carboncast.py \
  --config configs/real_carboncast_constrained.yaml
```

The preparation script saves `data/processed/carbon_hourly.csv`, a coverage report, and source checksums (`data/raw/CarbonCast/SHA256SUMS.used`). For the previously audited processed file, SHA-256 was:

```text
0a02208a0126ef0b753426e5c843e2093e13028e79b171f3dc661ee6d248d3e1
```

This hash identifies the audited input; a freshly prepared dataset should be compared with it before claiming **byte-for-byte** preprocessing reproduction. Consult [`data/README.md`](data/README.md) for data licensing and alternative data sources. The Electricity Maps preparation path was **not** used for the annual results above.

## Reproduce the annual experiment

The two EAMS variants share a scenario/output naming convention, so **save outputs from each run before starting the next**; the CLI may overwrite existing results. From the repository root, with the processed carbon input in place:

```bash
# Baseline annual experiment, switching penalty 0.50
PYTHONPATH=. python3 -m eams.cli main \
  --config configs/real_carboncast_constrained.yaml --days 365

# First copy the generated output directory to a separate local archive.
# Then run the alternate EAMS switching penalty 0.20:
PYTHONPATH=. python3 -m eams.cli main \
  --config configs/real_carboncast_constrained_eta020.yaml --days 365
```

The alternate configuration changes the switching penalty without retuning the annual experiment. These CLI invocations are separate from the independent annual verification procedure, which reruns and compares all seven policies and preserves the variants independently.

**Reproducibility status:** the annual comparisons for all seven policies were rerun locally and passed within rounding tolerance; five-seed, two-held-out-week paired 95% confidence intervals were independently recomputed, agreeing with the previously saved estimates to numerical precision. The validation commands used `verify_eams_reproducibility.py`; **that helper is not assumed to be included in the checked-in repository**. If a copy is available, use:

```bash
PYTHONPATH=. python3 /path/to/verify_eams_reproducibility.py --stats-only
PYTHONPATH=. python3 /path/to/verify_eams_reproducibility.py --annual-only
```

The resulting local verification reports are under `results/repro_verification/`. Do not claim those local files are published unless they have been explicitly committed or packaged.

## Additional experiments

The accompanying research includes controller ablations, held-out multi-seed comparisons, missing-carbon-signal and region-outage recovery tests, headroom/capacity sensitivity, and alternative synthetic workloads. These are **simulator-based** studies, not production measurements. A simple LP baseline slightly exceeds EAMS 0.20 in average held-out carbon reduction (56.21% versus 55.87%), whereas EAMS 0.20 uses fewer route-change epochs on average (36.2 versus 45.6). Five workload seeds, each evaluated over two fixed weeks, are the independent units for paired intervals; the ten seed-week observations are **not** ten independent seeds.

### LP scalability benchmark

Synthetic, fully eligible optimization instances were timed with three repetitions per configuration on a local Mac. These are computational measurements only; they do not test Kubernetes propagation or real networking.

| Candidate routes | Total LP variables (including switching auxiliaries) | Median solver time | Median end-to-end optimization time |
|---:|---:|---:|---:|
| 90 | 180 | 1.05 ms | 1.53 ms |
| 300 | 600 | 4.47 ms | 5.84 ms |
| 1,000 | 2,000 | 23.02 ms | 25.00 ms |
| 4,000 | 8,000 | 435.83 ms | 445.56 ms |
| 5,000 | 10,000 | 361.32 ms | 368.93 ms |
| 10,000 | 20,000 | 1,966.54 ms | 1,981.48 ms |

All six tested configurations passed feasibility checks. Solve time depends on constraint structure and does not increase strictly monotonically with candidate count. This small three-repeat benchmark does **not** establish asymptotic time complexity or production-scale guarantees. If `scripts/eams_lp_scalability_benchmark.py` is present in your checkout, it can be rerun from the repository root:

```bash
PYTHONPATH=. python3 scripts/eams_lp_scalability_benchmark.py --repeats 3
```

## Kubernetes/Istio prototype

The prototype lives in [`prototype/istio/`](prototype/istio/) and uses the **same `eams` Python package** as the simulator. It aggregates demand-weighted choices across the ten modeled regions into three illustrative Istio subsets (`region-a`, `region-b`, `region-c`). This is **not** a ten-region production deployment; aggregate routing does not preserve every user/service-specific destination fraction.

Requirements include Docker Desktop with a running engine, `kubectl`, Python dependencies, and the local `kind`/Istio setup described in the [prototype README](prototype/istio/README.md). The downloaded Istio distribution under `.tools/` is deliberately not committed.

**Safety:** all live commands below must target the disposable `kind-eams-local` cluster. Verify your Kubernetes context before applying changes.

```bash
cd prototype/istio
bash scripts/setup.sh
kubectl --context kind-eams-local -n eams-demo get pods
kubectl --context kind-eams-local -n eams-demo get virtualservice,destinationrule
bash scripts/test-routing.sh
```

For one optimizer epoch, **dry-run first**, then explicitly apply to the local test cluster:

```bash
cd /path/to/EAMS-Carbon-Routing
PYTHONPATH=. python3 prototype/istio/scripts/eams_to_istio.py \
  --epoch 24 --penalty 0.2

# Live routing change in kind-eams-local only
PYTHONPATH=. python3 prototype/istio/scripts/eams_to_istio.py \
  --epoch 24 --penalty 0.2 --apply
```

For a six-epoch live replay (200 requests per epoch), the script verifies applied weights and writes local request/summary CSVs to `prototype/istio/results/routing_replay/`. It restores the original weights in a `finally` block, but abnormal process termination or cluster failures can still require manual inspection.

```bash
PYTHONPATH=. python3 prototype/istio/scripts/replay_and_measure.py \
  --start 24 --epochs 6 --penalty 0.2 --requests 200

# Run only after confirming the local cluster
PYTHONPATH=. python3 prototype/istio/scripts/replay_and_measure.py \
  --start 24 --epochs 6 --penalty 0.2 --requests 200 --apply
```

The scripts also provide `live_outage_test.py` and `health_aware_controller.py` for **local test-only** outage and readiness-based routing studies; inspect `--help` and the [prototype README](prototype/istio/README.md) before using their `--apply` modes. The health-aware demo observes Kubernetes deployment readiness and masks unavailable groups. The measured patch-plus-verification duration is **not** an end-to-end Envoy convergence or failure-detection measurement.

To delete the dedicated local kind cluster:

```bash
cd prototype/istio
bash scripts/cleanup.sh
```

## Definitions and limitations

- **Demand:** user-region/service request arrival rates (`requests/s`); the annual workload is synthetic, with service demands and regional capacities specified in the configuration.
- **Optimization:** per-epoch fractional request allocation with modeled carbon, cost and capacity constraints, switching regularization, lagged carbon observations, scheduled/event-triggered LP solves, and hysteresis. An LP variable count is **not** itself a solver runtime complexity bound.
- **Latency:** estimated geographic RTT plus analytical M/M/c queueing. The modeled route-mixture tail latency is not a measured production p95.
- **Energy:** assumed dynamic energy, including an 8 W busy-core reference and region PUE; idle/embodied energy and direct server power measurements are not included.
- **Cost:** relative assumed CPU-time pricing; not an actual provider invoice.
- **Oracle:** sees true carbon intensity at the evaluation epoch; not deployable under delayed observations.
- **Routing changes vs churn:** route-change epochs count epochs with material allocation changes; churn measures the proportion of traffic moved between allocations. These are not interchangeable.
- **Availability/failures:** the simulator can constrain region capacity and the Istio demonstration can mask unavailable endpoints; it does not implement production autoscaling, full outage detection/convergence guarantees, cross-service transaction placement or session affinity.
- **Reproducibility:** same-code simulation reruns and paired statistical calculations passed; independent external replication, raw-source byte-level regeneration and real production validation are separate goals.

## Citation, license and anonymous review

Cite this software repository **and** the original [CarbonCast publication](https://github.com/UMass-LIDS/CarbonCast) when using the experiment or dataset. The repository code is MIT-licensed (see [`LICENSE`](LICENSE)); original CarbonCast data are governed by their own license.

**Authors:** Gunjal Gupta and Nikita Goyal. This is an **identified public repository** and should **not** be linked from a double-anonymous conference manuscript unless that venue explicitly permits it. For blind review, create an appropriately anonymized artifact with a separately documented snapshot/commit rather than implying this public URL is anonymous.

## Research artifact completeness

The integrated code includes the core simulator, five supplementary experiment scripts and the `prototype/istio/` proof of concept. The detailed [reproduction guide](REPRODUCIBILITY.md) records the frozen annual commit, CarbonCast source revision, input checksum, seven-policy annual verification, five-seed paired analysis and LP scalability measurements. Supporting **curated run files actually present in this checkout** are inventoried in [`artifacts/research_runs/`](artifacts/research_runs/) after running the artifact collector. Missing data should not be interpreted as published or independently reproduced; Upstream CarbonCast datasets are not redistributed here; selected generated annual traces are included.

## Extended annual evaluation

The full-year carbon–demand controls and Simple LP comparison are documented in [REPRODUCIBILITY.md](REPRODUCIBILITY.md#full-year-carbondemand-factorial-and-simple-lp-comparison). Their hourly traces, summary CSVs and factorial contrasts are included under `artifacts/research_runs/`. In the evaluated scenario, demand-only variation yields a larger adaptive advantage than carbon-only variation. EAMS 0.20 trades 0.394 percentage points of annual modeled carbon reduction for 600 fewer route-change epochs and 3,197 fewer LP executions relative to Simple LP 0.20. These are model-based results, not measured operational energy savings.

## Final sensitivity analyses

See REPRODUCIBILITY.md for the capacity/variability sweep, RTT stress test, switching-overhead analysis and figure generation. Results are modeled, not production measurements.

## Extended demand and carbon routing evaluation

The extended evaluation investigates how much of the
adaptive routing advantage is attributable to demand
variation, historical carbon information and temporally
varying carbon signals.

Additional experiments include:

- Historical-mean and lagged-carbon routing controls.
- Five-seed robustness evaluation.
- Controller recovery and trigger ablations.
- Objective normalization sensitivity.
- Capacity-dependent capture of adaptive routing gains.
- Full-year bursty workload evaluation.
- Routing-allocation equivalence analysis.

The corresponding scripts and experimental outputs are
included in this repository. All 439 inventoried research
files have SHA-256 checksums.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for details.
Results represent modeled emissions and latency, not
measured production energy savings.
