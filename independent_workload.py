#!/usr/bin/env python3
"""Paired independent-shape workload experiment for the EAMS simulator.

Does not edit source, config, carbon data, or routing algorithms.
Run from EAMS-Carbon-Routing repo root:
    PYTHONPATH=. python3 independent_workload.py --days 7

The alternate workload is a documented synthetic stress scenario, not an
independent empirical trace. Its total seven-day request volume is matched
to the baseline, while its time/region mix changes.
"""
import argparse
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd

from eams.cli import _eams_kwargs
from eams.policies import InfeasibleRoutingError, PolicyConfig, build_static
from eams.scenario import load_scenario
from eams.simulate import run_policy


def alternate_demand(sc):
    original = sc.demand_rps
    t = np.arange(sc.T)
    hour = sc.index.hour.to_numpy()
    # Different temporal structure: morning and late-afternoon burst pulses
    # with a nonstationary 3-day cycle. Deterministic and reproducible.
    pulse = 1 + 0.22 * np.exp(-0.5 * ((hour - 8) / 1.2) ** 2)
    pulse += 0.28 * np.exp(-0.5 * ((hour - 17) / 1.5) ** 2)
    cycle = 1 + 0.12 * np.sin(2 * np.pi * t / 72)
    # Geographic imbalance, deliberately distinct from baseline.
    skew = np.array([0.90, 1.25, 0.85], dtype=float)
    assert sc.U == 3, "This experiment expects the configured 3 user regions"
    alt = original * pulse[:, None, None] * cycle[:, None, None] * skew[None, :, None]
    # Exactly match total request count for fair carbon comparisons.
    alt *= original.sum() / alt.sum()
    assert np.isfinite(alt).all() and (alt >= 0).all()
    return alt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/real_carboncast_constrained.yaml")
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    if args.days < 1:
        parser.error("--days must be positive")
    sc = load_scenario(args.config, {"days": args.days})
    alt = copy(sc)
    alt.demand_rps = alternate_demand(sc)
    assert np.array_equal(alt.carbon_true, sc.carbon_true)
    assert np.array_equal(alt.carbon_obs, sc.carbon_obs)
    assert np.isclose(alt.demand_rps.sum(), sc.demand_rps.sum(), rtol=1e-12)

    results = []
    for label, scenario in [("original", sc), ("bursty_geoskew", alt)]:
        st = build_static(scenario)
        e = _eams_kwargs(scenario)
        policies = [
            PolicyConfig("Latency-only", "latency_only"),
            PolicyConfig("Static-best", "static_best", cost_budget_mult=e.get("cost_budget_mult", 1.15)),
            PolicyConfig("EAMS 0.50", "eams", **dict(e, switch_penalty=0.50)),
            PolicyConfig("EAMS 0.20", "eams", **dict(e, switch_penalty=0.20)),
            PolicyConfig("Oracle", "oracle", cost_budget_mult=e.get("cost_budget_mult", 1.15)),
        ]
        baseline_kg = None
        for pc in policies:
            row = {"workload": label, "policy": pc.name, "days": args.days,
                   "demand_total_req": scenario.demand_rps.sum() * scenario.epoch_seconds}
            try:
                summary, _, _ = run_policy(pc, scenario, st)
                row.update(summary)
                row["status"] = "feasible"
                if pc.name == "Latency-only":
                    baseline_kg = summary["carbon_kg"]
                row["carbon_reduction_pct"] = (100 * (1 - summary["carbon_kg"] / baseline_kg)
                                               if baseline_kg else np.nan)
            except InfeasibleRoutingError as exc:
                row.update(status="infeasible", reason=str(exc))
            results.append(row)
            print(f"{label:16s} {pc.name:13s}: {row['status']}; "
                  f"saving={row.get('carbon_reduction_pct', float('nan')):.2f}%; "
                  f"changes={row.get('route_changes', 'NA')}; "
                  f"SLO cells={row.get('slo_viol_cell_pct', 'NA')}", flush=True)

    out = Path("results/independent_workload")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out / "comparison.csv", index=False)
    print(f"Saved {out / 'comparison.csv'}")
    print("NOTE: This is a second SYNTHETIC workload shape, not an external workload trace.")


if __name__ == "__main__":
    main()
