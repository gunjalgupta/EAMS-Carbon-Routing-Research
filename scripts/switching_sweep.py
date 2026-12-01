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
PENALTIES = [0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]

sc = load_scenario(CONFIG, {"days": 7})
st = build_static(sc)

results = []

for penalty in PENALTIES:
    settings = _eams_kwargs(sc)
    settings["switch_penalty"] = penalty

    pc = PolicyConfig(
        name=f"EAMS penalty={penalty}",
        kind="eams",
        **settings,
    )

    try:
        summary, _, _ = run_policy(pc, sc, st)

        results.append({
            "penalty": penalty,
            "status": "feasible",
            "carbon_kg": summary["carbon_kg"],
            "p95_mean_ms": summary["p95_mean_ms"],
            "slo_viol_epoch_pct":
                summary["slo_viol_epoch_pct"],
            "route_changes": summary["route_changes"],
            "churn_pct": summary["churn_pct"],
            "stability_pct": summary["stability_pct"],
            "lp_runs": summary["lp_runs"],
            "fallbacks": summary["fallbacks"],
        })

    except InfeasibleRoutingError as exc:
        results.append({
            "penalty": penalty,
            "status": "infeasible",
            "reason": str(exc),
        })

    print(f"Completed penalty={penalty}")

df = pd.DataFrame(results)

# Normalize every policy against the same latency-only baseline.
baseline_pc = PolicyConfig(
    name="Latency-only",
    kind="latency_only",
)
baseline, _, _ = run_policy(baseline_pc, sc, st)

df["carbon_reduction_pct"] = (
    100 * (1 - df["carbon_kg"] / baseline["carbon_kg"])
)

out = Path("results/switching_sweep.csv")
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)

print("\n== Switching penalty sweep ==")
print(df.round(3).to_string(index=False))
print(f"\nSaved to {out}")
