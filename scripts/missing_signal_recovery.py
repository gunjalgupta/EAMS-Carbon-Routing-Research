#!/usr/bin/env python3
"""Reproducible EAMS missing-carbon-observation experiment.

Observations disappear for ALL regions over a contiguous 1/3/6-hour window.
Compared strategies:
  last_known: repeat each region's last visible reading during the outage;
              normal EAMS/EMA processing continues on those stale readings.
  latency_fallback: run a verified latency-only routing plan during missing
                    epochs; resume the SAME EAMS controller when data returns.

Actual emissions always use unchanged sc.carbon_true. No oracle observation is
used for recovery. This experiment is not a production failure detector.
"""
import argparse
import json
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd

from eams.cli import _eams_kwargs
from eams.policies import Policy, PolicyConfig, build_static, feasible, latency_plan
from eams.scenario import load_scenario
from eams import simulate


def masked_scenario(source, first, length):
    sc = copy(source)
    sc.carbon_obs = source.carbon_obs.copy()
    end = first + length
    if first <= 0 or end > sc.T:
        raise ValueError("Missing-data window must start after epoch zero and fit the scenario")
    # Simulate a genuine observation outage, then construct a causal last-value
    # imputation: only readings already visible BEFORE the outage can be used.
    sc.carbon_obs[first:end, :] = np.nan
    last = sc.carbon_obs[first - 1].copy()
    assert np.all(np.isfinite(last))
    for t in range(first, end):
        assert np.isnan(sc.carbon_obs[t]).all()
        sc.carbon_obs[t] = last
    return sc


def evaluate(sc, penalty, strategy, first=-1, length=0):
    st = build_static(sc)
    kw = _eams_kwargs(sc)
    kw["switch_penalty"] = penalty
    pc = PolicyConfig(name=f"EAMS-{penalty}", kind="eams", **kw)
    if strategy == "latency_fallback":
        # A temporary subclass lets us reuse EXACTLY the repository's
        # run_policy measurement/latency/carbon logic without modifying EAMS.
        # This script is single-threaded and restores the original class.
        class SignalFallbackPolicy(Policy):
            def decide(self, t, lam, x_prev):
                if first <= t < first + length:
                    candidate = latency_plan(lam, self.sc, self.st)
                    if not feasible(candidate, lam, self.sc, self.st, None):
                        raise RuntimeError(f"Unsafe latency fallback at epoch {t}")
                    return candidate, {
                        "solver": "signal_fallback", "solve_ms": 0.0,
                        "fallback": False, "held": False,
                        "budget_relaxed": False,
                    }
                return super().decide(t, lam, x_prev)

        old_policy = simulate.Policy
        try:
            simulate.Policy = SignalFallbackPolicy
            summary, epochs, _ = simulate.run_policy(pc, sc, st)
        finally:
            simulate.Policy = old_policy
    else:
        summary, epochs, _ = simulate.run_policy(pc, sc, st)

    if strategy == "latency_fallback":
        actual_signal_fallbacks = int((epochs["solver"] == "signal_fallback").sum())
        if actual_signal_fallbacks != length:
            raise AssertionError("Signal fallback count mismatch")
    else:
        actual_signal_fallbacks = 0
    summary["signal_fallback_epochs"] = actual_signal_fallbacks
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/real_carboncast_constrained.yaml")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--penalties", nargs="+", type=float, default=[0.2, 0.5])
    parser.add_argument("--gap-hours", nargs="+", type=int, default=[1, 3, 6])
    parser.add_argument("--start-hours", nargs="+", type=int, default=[24, 72, 120])
    parser.add_argument("--output", default="results/missing_signal_recovery")
    args = parser.parse_args()
    sc = load_scenario(args.config, {"days": args.days})
    steps_hour = 60 / sc.epoch_minutes
    if steps_hour != int(steps_hour):
        parser.error("Experiment requires an epoch size dividing 60 minutes")
    steps_hour = int(steps_hour)
    if any(p < 0 or not np.isfinite(p) for p in args.penalties):
        parser.error("Penalties must be nonnegative and finite")
    if any(x < 1 for x in args.gap_hours) or any(x < 1 for x in args.start_hours):
        parser.error("Gap lengths and starts must be positive")
    for start in args.start_hours:
        for gap in args.gap_hours:
            if (start + gap) * steps_hour > sc.T:
                parser.error(f"Window at hour {start} for {gap} hours exceeds the scenario")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for penalty in args.penalties:
        reference = evaluate(sc, penalty, "baseline")
        rows.append({"penalty": penalty, "start_hour": -1, "gap_hours": 0,
                     "strategy": "no_gap", "status": "feasible", "reason": "", **reference,
                     "delta_carbon_pct": 0.0})
        print(f"penalty={penalty:.2f} no-gap baseline carbon={reference['carbon_kg']:.4f} kg")
        for start_h in args.start_hours:
            for gap_h in args.gap_hours:
                begin, length = start_h * steps_hour, gap_h * steps_hour
                experiment = masked_scenario(sc, begin, length)
                for strategy in ("last_known", "latency_fallback"):
                    entry = {"penalty": penalty, "start_hour": start_h,
                             "gap_hours": gap_h, "strategy": strategy}
                    try:
                        res = evaluate(experiment, penalty, strategy, begin, length)
                        entry.update(status="feasible", reason="", **res)
                        entry["delta_carbon_pct"] = (
                            100 * (res["carbon_kg"] / reference["carbon_kg"] - 1)
                        )
                        print(f"  start={start_h:3}h gap={gap_h}h {strategy:16} "
                              f"delta={entry['delta_carbon_pct']:+7.3f}% "
                              f"cells={res['slo_viol_cell_pct']:.3f}% "
                              f"signal_fallbacks={res['signal_fallback_epochs']}")
                    except Exception as exc:
                        entry.update(status="infeasible_or_error", reason=str(exc))
                        print(f"  FAILED: {entry}")
                    rows.append(entry)

    raw = pd.DataFrame(rows)
    raw.to_csv(out / "raw.csv", index=False)
    metrics = ["delta_carbon_pct", "carbon_kg", "route_changes", "churn_pct",
               "slo_viol_cell_pct", "slo_viol_any_epoch_pct", "slo_viol_req_pct",
               "fallbacks", "signal_fallback_epochs", "budget_relaxed"]
    aggregate = (
        raw[raw.status == "feasible"]
        .groupby(["penalty", "gap_hours", "strategy"], as_index=False)[metrics]
        .agg("mean")
    )
    aggregate.to_csv(out / "summary.csv", index=False)
    (out / "design.json").write_text(json.dumps({
        "config": args.config, "days": args.days, "penalties": args.penalties,
        "gap_hours": args.gap_hours, "start_hours": args.start_hours,
        "epoch_minutes": sc.epoch_minutes, "carbon_source": sc.carbon_source,
        "outage_scope": "all modeled carbon-observation regions",
        "methods": ["last_known", "latency_fallback"],
        "score_carbon_using": "unchanged sc.carbon_true",
        "last_known_semantics": "repeat most recently visible per-region observation; EMA remains active",
        "latency_fallback_semantics": "skip EAMS estimator update while missing; use verified latency_plan; resume EAMS",
        "warning": "Does not implement a production signal detector or admission control",
    }, indent=2))
    print("\n=== Aggregated over outage start times ===")
    print(aggregate[["penalty", "gap_hours", "strategy", "delta_carbon_pct",
                     "route_changes", "slo_viol_cell_pct", "signal_fallback_epochs"]]
          .round(3).to_string(index=False))
    print("\nSaved:", out)


if __name__ == "__main__":
    main()
