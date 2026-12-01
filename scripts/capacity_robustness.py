import csv
from pathlib import Path

import numpy as np
import yaml

from eams.scenario import load_scenario
from eams.cli import _eams_kwargs
from eams.policies import (
    build_static,
    default_policies,
    InfeasibleRoutingError,
)
from eams.simulate import run_policy

CONFIG = Path("configs/real_carboncast_constrained.yaml")
DAYS = 7
TARGET = "oregon"

with CONFIG.open() as f:
    base_cfg = yaml.safe_load(f)

results = []

for fraction in (1.0, 0.75, 0.50, 0.0):
    label = f"{int(100 * (1 - fraction))}% reduction"
    regions = [dict(r) for r in base_cfg["regions"]]

    target_idx = next(
        i for i, r in enumerate(regions)
        if r["id"] == TARGET
    )

    original_cores = regions[target_idx]["cores"]

    # Use positive core counts when constructing
    # the queueing/latency model.
    if fraction > 0:
        regions[target_idx]["cores"] = max(
            1, round(original_cores * fraction)
        )

    sc = load_scenario(
        CONFIG,
        overrides={
            "days": DAYS,
            "regions": regions,
        },
    )

    st = build_static(sc)

    if fraction == 0:
        # Full outage: no traffic may route to Oregon.
        st.eligible[:, :, target_idx] = False
        st.cap_work[target_idx] = 0.0
        st.no_eligible[:] = ~st.eligible.any(axis=2)

    policies = [
        p for p in default_policies(_eams_kwargs(sc))
        if p.name in ("Latency-only", "EAMS", "Oracle")
    ]

    scenario_rows = []

    for pc in policies:
        row = {
            "scenario": label,
            "oregon_cores": (
                0 if fraction == 0
                else regions[target_idx]["cores"]
            ),
            "policy": pc.name,
        }

        try:
            summary, _, _ = run_policy(pc, sc, st)
            row.update({
                "status": "feasible",
                "reason": "",
                "carbon_kg": summary["carbon_kg"],
                "p95_mean_ms": summary["p95_mean_ms"],
                "slo_viol_epoch_pct":
                    summary["slo_viol_epoch_pct"],
                "route_changes": summary["route_changes"],
                "fallbacks": summary["fallbacks"],
                "budget_relaxed": summary["budget_relaxed"],
            })
        except InfeasibleRoutingError as exc:
            row.update({
                "status": "infeasible",
                "reason": str(exc),
            })

        scenario_rows.append(row)

    baseline = next(
        (r["carbon_kg"] for r in scenario_rows
         if r["policy"] == "Latency-only"
         and r["status"] == "feasible"),
        None,
    )

    for row in scenario_rows:
        row["carbon_reduction_pct"] = (
            round(100 * (1 - row["carbon_kg"] / baseline), 2)
            if baseline is not None
            and row["status"] == "feasible"
            and baseline > 0
            else None
        )
        results.append(row)

        print(
            f"{row['scenario']:17} "
            f"{row['policy']:13} "
            f"{row['status']:11} "
            f"reduction={row['carbon_reduction_pct']}"
        )

out = Path("results/capacity_robustness.csv")
out.parent.mkdir(parents=True, exist_ok=True)

fields = [
    "scenario", "oregon_cores", "policy", "status",
    "reason", "carbon_kg", "carbon_reduction_pct",
    "p95_mean_ms", "slo_viol_epoch_pct",
    "route_changes", "fallbacks", "budget_relaxed",
]

with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

print(f"\nSaved: {out}")
