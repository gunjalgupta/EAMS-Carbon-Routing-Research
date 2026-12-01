# EAMS: carbon-aware traffic steering for multi-region microservices

Reproducible simulator and experiments for **EAMS**, a controller that sets
per-service, per-user-region traffic weights across cloud regions every control
epoch. Each epoch it minimises the operational carbon of serving requests,
subject to p95 latency SLOs, regional capacity headroom and a cost budget,
while staying stable under noisy carbon signals (smoothing, a switching cost,
hysteresis, and verification with fallback).

Everything in the paper's evaluation can be regenerated from this repository:
the carbon data is downloaded from Electricity Maps by a documented script,
every metric is defined in code, and every run writes its configuration,
package versions and git commit next to its results.

```
eams/            simulator package
  scenario.py    regions, user regions, services, network, workload, carbon -> arrays
  carbon.py      Electricity Maps loader, smoothing (EMA), DEMO + constructed-trace generators
  workload.py    synthetic diurnal demand, or the Azure Functions trace shape
  latency.py     M/M/c queueing + RTT latency model; exact p95 of traffic mixtures
  policies.py    Latency-only, Carbon-only, EAMS-greedy, EAMS (hybrid LP), Oracle, the LP
  simulate.py    epoch loop + metric definitions
  plots.py       paper figures (PDF + PNG)
  cli.py         experiments: main, ablation, pareto, sensitivity, scalability
configs/
  demo.yaml      runs with no downloads (SYNTHETIC carbon - pipeline check only)
  real_carboncast.yaml  10 grids, real hourly 2021 data (open CarbonCast dataset)
  real.yaml      same idea on Electricity Maps data (academic access)
  three_region_shifted.yaml  small 3-region scenario with constructed traces (sanity check)
scripts/
  prepare_carboncast.py        open CarbonCast data -> data/processed/carbon_hourly.csv
  prepare_electricitymaps.py   Electricity Maps CSVs -> data/processed/carbon_hourly.csv
  fetch_electricitymaps_api.py last-24h live data via the free API (optional)
data/README.md   exactly which files to download and from where
tests/           correctness tests (latency model vs Monte Carlo, LP constraints, ...)
```

## Quick start (5 minutes, no downloads)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                            # 5 tests
python -m eams.cli main --config configs/demo.yaml   # ~1 min, results/demo/
```

The demo uses **synthetic** carbon traces and prints a warning saying so. It
shows that the pipeline works; its numbers must not be reported.

## Reproducing the paper's experiments on real data

1. **Get the carbon data** (see [`data/README.md`](data/README.md)). No account
   needed with the open CarbonCast dataset (10 grids, hourly, 2020-2021):
   ```bash
   python scripts/prepare_carboncast.py --config configs/real_carboncast.yaml
   ```
   With Electricity Maps academic access, use `scripts/prepare_electricitymaps.py`
   and `configs/real.yaml` instead.
2. **(Recommended) Use measured RTTs** in `data/processed/rtt_ms.csv` and set
   `network.model: csv` (see `data/README.md`).
3. **Run everything:**
   ```bash
   make all CONFIG=configs/real_carboncast.yaml   # or: python -m eams.cli all --config configs/real_carboncast.yaml
   ```
   `--days 7` gives a quick run.

Outputs in `results/<scenario>/`:

| Experiment | Command | Output | What it shows |
|---|---|---|---|
| Main comparison | `main` | `table_main.*`, cumulative carbon, latency CDF, p95 per epoch, region-share figures, eligibility table, RTTs used | All policies side by side on every metric |
| Ablation | `ablation` | `table_ablation.*`, `fig_ablation` | Contribution of smoothing, hysteresis, switching cost, cost budget, LP vs greedy |
| Pareto front | `pareto` | `table_pareto.*`, `fig_pareto` | Carbon-latency trade-off instead of hand-picked weights |
| Sensitivity | `sensitivity` | `table_sensitivity.*` | Carbon-signal noise/bias, SLO tightness, load level |
| Scalability | `scalability` | `results/scalability/` | Measured LP solve time vs services and regions |

## Model summary

At each epoch *t* (default 15 min) the controller chooses x[u,s,r], the
fraction of service *s* requests from user region *u* routed to cloud region
*r*. Per-epoch LP:

```
minimise   sum lam[u,s] x[u,s,r] e[s] PUE[r] c_hat[r]  +  eta * sum lam[u,s] |x[u,s,r] - x_prev[u,s,r]|
s.t.       sum_r x[u,s,r] = 1
           x[u,s,r] = 0 unless predicted p95(u,s,r) at rho_max <= SLO[s]      (eligibility sets)
           sum_{u,s} lam[u,s] cpu[s] x[u,s,r] <= rho_max * cores[r] * 1000    (capacity headroom)
           sum lam[u,s] cost[s,r] x[u,s,r] <= B                               (cost budget)
```

* `c_hat` is an exponential moving average of the intensity observed one hour
  earlier, so the controller never sees the epoch's true value. Emissions are
  always charged at the **true** intensity.
* The LP runs every `lp_every` epochs, or earlier if any region's `c_hat` moves by
  more than `lp_trigger_rel`, or if demand makes the current plan infeasible. In
  between, the previous plan is kept.
* **Hysteresis:** a new plan replaces the current one only if its predicted
  saving is at least `hysteresis_rel`.
* **Verification:** every plan is checked. If it fails, the previous plan is kept;
  if that also fails, Latency-only routing is used. Fallbacks are counted.
* **Oracle:** the same LP with the true intensity and no switching cost. It is an
  upper bound under the same constraints.

### Latency model
latency = RTT(u,r) + W_r + E_s, where W_r is the M/M/c waiting time (Erlang C)
of region r and E_s ~ Exp(mean cpu_ms[s]). The tail has a closed form, so p95
and SLO-violation fractions are computed from the distribution. The p95 of a
traffic split is the p95 of the **mixture**, not the weighted average of
per-region p95s. `tests/test_core.py` checks the model against Monte Carlo
simulation (agreement within 1%).

### Metric definitions
Defined in `eams/simulate.py`:

* `carbon_kg`, `g_per_1M_req`: operational dynamic-energy emissions.
* `p95_mean_ms`, `p95_max_ms`: per-epoch p95 of all requests.
* `slo_viol_epoch_pct`: % of (epoch, user region, service) cells whose p95 exceeds the SLO.
* `slo_viol_req_pct`: % of requests above their SLO.
* `cost_rel`: cost relative to Latency-only.
* `churn_pct`: % of traffic re-routed per epoch.
* `route_changes`: epochs in which more than 1% of traffic was re-routed.
* `stability_pct` = 1 − route_changes / epochs.
* `overload_epochs`, `fallbacks`, `lp_runs`, `solve_ms_*`.

### Assumptions and limitations (state these in the paper)
* **Routing only.** Regional capacity is fixed, and no instances are started or
  stopped. Idle and static power are not counted, so the savings are in dynamic
  energy only.
* **Ingress-level routing of a fully replicated stack.** Cross-region calls
  between services are not modelled, and stateful services are out of scope.
* **Average intensity.** Carbon intensity is location-based (average), not
  marginal.
* **Mapping assumptions.** The mapping from cloud region to grid zone, PUE,
  per-core power and prices are configurable assumptions. Replace them with
  cited values.

## Anonymous sharing
If the repository must be shared anonymously, link an anonymised mirror such as
<https://anonymous.4open.science>. Tagged releases can be archived on Zenodo
for a citable DOI.

## Licence
Code: MIT (see `LICENSE`). Carbon data is not redistributed here: CarbonCast
data is Apache-2.0 (fetched by script), Electricity Maps data is ODbL; see
`data/README.md`.
