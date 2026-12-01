from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from eams.scenario import load_scenario
from eams.cli import _eams_kwargs
from eams.policies import (
    PolicyConfig, build_static, InfeasibleRoutingError
)
from eams.simulate import run_policy

CONFIG = "configs/real_carboncast_constrained.yaml"
SEEDS = [11, 22, 33, 44, 55]
PENALTIES = [0.0, 0.2, 0.5]
NOISE = 0.15
EPOCHS_PER_WEEK = 168

OUT = Path("results/multiseed")
OUT.mkdir(parents=True, exist_ok=True)

rows = []
demand_checks = []

def make_week(full, start, end):
    sc = copy(full)
    sc.index = full.index[start:end].copy()
    sc.demand_rps = full.demand_rps[start:end].copy()
    sc.carbon_true = full.carbon_true[start:end].copy()
    sc.carbon_obs = full.carbon_obs[start:end].copy()
    assert sc.T == EPOCHS_PER_WEEK
    return sc

def ci95(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 2:
        return np.nan
    return (
        student_t.ppf(0.975, n - 1)
        * values.std(ddof=1) / np.sqrt(n)
    )

for seed in SEEDS:
    # Keep real CarbonCast carbon intensities fixed.
    # Change synthetic demand and observed-carbon noise.
    full = load_scenario(CONFIG, {
        "days": 14,
        "workload": {"seed": seed},
        "carbon": {
            "seed": seed,
            "observation_noise_rel": NOISE,
            "observation_bias_rel": 0.0,
        },
    })

    demand_checks.append(full.demand_rps.copy())

    for week, start, end in [
        ("tuning", 0, 168),
        ("heldout", 168, 336),
    ]:
        sc = make_week(full, start, end)
        st = build_static(sc)

        baseline_pc = PolicyConfig(
            name="Latency-only",
            kind="latency_only",
        )

        try:
            baseline, _, _ = run_policy(
                baseline_pc, sc, st
            )
            baseline_kg = baseline["carbon_kg"]
        except InfeasibleRoutingError as exc:
            for penalty in PENALTIES:
                rows.append({
                    "seed": seed,
                    "week": week,
                    "penalty": penalty,
                    "status": "infeasible",
                    "reason": str(exc),
                })
            continue

        for penalty in PENALTIES:
            settings = _eams_kwargs(sc)
            settings["switch_penalty"] = penalty

            pc = PolicyConfig(
                name=f"EAMS p={penalty}",
                kind="eams",
                **settings,
            )

            row = {
                "seed": seed,
                "week": week,
                "penalty": penalty,
            }

            try:
                summary, _, _ = run_policy(pc, sc, st)
                row.update({
                    "status": "feasible",
                    "reason": "",
                    "carbon_reduction_pct": (
                        100 * (
                            1 - summary["carbon_kg"]
                            / baseline_kg
                        )
                    ),
                    "p95_mean_ms": summary["p95_mean_ms"],
                    "slo_viol_epoch_pct":
                        summary["slo_viol_epoch_pct"],
                    "route_changes":
                        summary["route_changes"],
                    "churn_pct": summary["churn_pct"],
                    "fallbacks": summary["fallbacks"],
                    "lp_runs": summary["lp_runs"],
                })
            except InfeasibleRoutingError as exc:
                row.update({
                    "status": "infeasible",
                    "reason": str(exc),
                })

            rows.append(row)

        print(f"Completed seed={seed}, week={week}")

raw = pd.DataFrame(rows)
raw.to_csv(OUT / "raw_results.csv", index=False)

# Ensure changing the seed actually changes demand.
demand_changed = any(
    not np.allclose(demand_checks[0], demand)
    for demand in demand_checks[1:]
)
print("\nDemand changes across seeds:", demand_changed)
if not demand_changed:
    print("WARNING: workload seeds did not change demand!")

metrics = [
    "carbon_reduction_pct",
    "route_changes",
    "churn_pct",
    "p95_mean_ms",
    "slo_viol_epoch_pct",
]

records = []
for (week, penalty), group in raw.groupby(
    ["week", "penalty"], sort=True
):
    valid = group[group["status"] == "feasible"]
    record = {
        "week": week,
        "penalty": penalty,
        "feasible_runs": len(valid),
        "total_runs": len(group),
    }
    for metric in metrics:
        values = valid[metric].dropna().to_numpy()
        record[metric + "_mean"] = (
            float(np.mean(values))
            if len(values) else np.nan
        )
        record[metric + "_ci95"] = ci95(values)
    records.append(record)

summary = pd.DataFrame(records)
summary.to_csv(OUT / "summary.csv", index=False)

# Paired comparison: penalty 0.2 vs penalty 0.0,
# using the same workload seed and evaluation week.
paired = raw.pivot_table(
    index=["week", "seed"],
    columns="penalty",
    values=["carbon_reduction_pct", "route_changes"],
    aggfunc="first",
)

comparisons = []
for week in ["tuning", "heldout"]:
    try:
        w = paired.loc[week]
        carbon_diff = (
            w[("carbon_reduction_pct", 0.2)]
            - w[("carbon_reduction_pct", 0.0)]
        ).dropna()
        change_diff = (
            w[("route_changes", 0.2)]
            - w[("route_changes", 0.0)]
        ).dropna()
        comparisons.append({
            "week": week,
            "carbon_pp_02_minus_00": carbon_diff.mean(),
            "carbon_pp_ci95": ci95(carbon_diff),
            "route_changes_02_minus_00": change_diff.mean(),
            "route_changes_ci95": ci95(change_diff),
        })
    except KeyError:
        continue

comparison = pd.DataFrame(comparisons)
comparison.to_csv(
    OUT / "paired_comparison.csv", index=False
)

print("\n== MULTI-SEED SUMMARY ==")
print(summary.round(3).to_string(index=False))

print("\n== PAIRED COMPARISON (0.2 - 0.0) ==")
print(comparison.round(3).to_string(index=False))

print("\nSaved results to:", OUT)
