from copy import copy
from pathlib import Path

import pandas as pd

from eams.scenario import load_scenario
from eams.cli import _eams_kwargs
from eams.policies import (
    PolicyConfig,
    build_static,
    InfeasibleRoutingError,
)
from eams.simulate import run_policy


CONFIG = "configs/real_carboncast_constrained.yaml"
PENALTIES = [0.0, 0.1, 0.2, 0.5]
HOURS_PER_WEEK = 168

# Load both weeks together to preserve original
# demand and lagged carbon-observation sequences.
full = load_scenario(CONFIG, {"days": 14})

assert full.T == 336, f"Expected 336 hours, got {full.T}"

def extract_week(start, end):
    sc = copy(full)
    sc.index = full.index[start:end].copy()
    sc.demand_rps = full.demand_rps[start:end].copy()
    sc.carbon_true = full.carbon_true[start:end].copy()
    sc.carbon_obs = full.carbon_obs[start:end].copy()
    return sc


results = []

for week_name, start, end in [
    ("tuning", 0, 168),
    ("heldout", 168, 336),
]:
    sc = extract_week(start, end)
    st = build_static(sc)

    assert sc.T == HOURS_PER_WEEK

    baseline_pc = PolicyConfig(
        name="Latency-only",
        kind="latency_only",
    )

    baseline, _, _ = run_policy(
        baseline_pc, sc, st
    )
    baseline_kg = baseline["carbon_kg"]

    for penalty in PENALTIES:
        settings = _eams_kwargs(sc)
        settings["switch_penalty"] = penalty

        pc = PolicyConfig(
            name=f"EAMS penalty={penalty}",
            kind="eams",
            **settings,
        )

        row = {
            "week": week_name,
            "start": str(sc.index[0]),
            "end": str(sc.index[-1]),
            "penalty": penalty,
        }

        try:
            summary, _, _ = run_policy(pc, sc, st)

            row.update({
                "status": "feasible",
                "carbon_reduction_pct": round(
                    100 * (
                        1 - summary["carbon_kg"] / baseline_kg
                    ), 3
                ),
                "carbon_kg": summary["carbon_kg"],
                "p95_mean_ms": summary["p95_mean_ms"],
                "slo_viol_epoch_pct":
                    summary["slo_viol_epoch_pct"],
                "route_changes": summary["route_changes"],
                "churn_pct": summary["churn_pct"],
                "lp_runs": summary["lp_runs"],
                "fallbacks": summary["fallbacks"],
                "reason": "",
            })
        except InfeasibleRoutingError as exc:
            row.update({
                "status": "infeasible",
                "reason": str(exc),
            })

        results.append(row)

df = pd.DataFrame(results)

out = Path("results/heldout_switching.csv")
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)

print("\n== Held-out switching evaluation ==")
print(
    df[[
        "week",
        "penalty",
        "status",
        "carbon_reduction_pct",
        "p95_mean_ms",
        "slo_viol_epoch_pct",
        "route_changes",
        "churn_pct",
    ]].round(3).to_string(index=False)
)

print(f"\nSaved: {out}")
