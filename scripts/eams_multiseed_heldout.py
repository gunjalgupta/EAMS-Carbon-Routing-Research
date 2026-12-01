#!/usr/bin/env python3
"""CLOSER reviewer Task 5: reproducible held-out, paired multi-seed comparison.

Uses SAME Scenario for each policy within a seed/window, changing ONLY synthetic
workload seed across scenarios. No modifications to the simulator or inputs.
Results are conditional on the modeled workload, latency, and power assumptions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from eams.scenario import load_scenario
from eams.policies import PolicyConfig, InfeasibleRoutingError, build_static
from eams.simulate import run_policy

DEFAULT_SEEDS = "7,11,19,33,47"
DEFAULT_STARTS = "2021-01-15T00:00:00Z,2021-01-22T00:00:00Z"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unavailable"


def paired_stats(df, metric, labels):
    """Per-seed mean across fixed windows, then infer across workload seeds."""
    wide = df.pivot_table(index=["seed", "start"], columns="policy", values=metric)
    available = [x for x in labels if x in wide.columns]
    records = []
    for a, b in [("EAMS 0.20", "Simple LP 0.20"),
                 ("EAMS 0.50", "Simple LP 0.50")]:
        if a not in available or b not in available:
            continue
        paired = wide[[a, b]].dropna()
        if paired.empty:
            continue
        # Count seeds, not seed-window pairs, as independent replicates.
        by_seed = (paired[a] - paired[b]).groupby(level="seed").mean()
        n = len(by_seed)
        sd = float(by_seed.std(ddof=1)) if n > 1 else float("nan")
        se = sd / np.sqrt(n) if n > 1 else float("nan")
        ci = float(stats.t.ppf(0.975, n-1) * se) if n > 1 else float("nan")
        records.append({"metric": metric, "comparison": f"{a} minus {b}",
                        "independent_seeds": n, "paired_seed_window_rows": len(paired),
                        "difference_mean": float(by_seed.mean()),
                        "difference_sd_across_seeds": sd,
                        "ci95_low": float(by_seed.mean())-ci,
                        "ci95_high": float(by_seed.mean())+ci,
                        "seed_values": json.dumps({int(k): round(float(v), 6)
                                                  for k, v in by_seed.items()})})
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/real_carboncast_constrained.yaml")
    ap.add_argument("--starts", default=DEFAULT_STARTS, help="comma separated UTC start dates")
    ap.add_argument("--seeds", default=DEFAULT_SEEDS, help="comma separated independent workload seeds")
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--output", default="results/reviewer_multiseed_heldout")
    ap.add_argument("--allow-demo", action="store_true", help="Only for local smoke tests")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    starts = [s.strip() for s in args.starts.split(",")]
    if not seeds or len(set(seeds)) != len(seeds) or not starts or len(set(starts)) != len(starts):
        ap.error("Provide unique nonempty seeds and start dates")
    if args.days <= 0:
        ap.error("days must be positive")
    if any(not (pd.Timestamp(s).tzinfo is not None) for s in starts):
        ap.error("Start dates must include UTC timezone (Z)")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    scenario_meta = []
    policy_names = ["Latency-only", "EAMS 0.20", "Simple LP 0.20", "EAMS 0.50", "Simple LP 0.50"]
    original_config = Path(args.config)

    for start in starts:
        for seed in seeds:
            print(f"\n=== start={start} days={args.days} workload seed={seed} ===", flush=True)
            overrides = {"start": start, "days": args.days, "workload": {"seed": seed}}
            sc = load_scenario(original_config, overrides)
            if sc.carbon_source == "demo" and not args.allow_demo:
                ap.error("Refusing synthetic demo carbon for publication; use CarbonCast config")
            if sc.meta["cfg"]["workload"].get("source") != "synthetic":
                ap.error("This multi-seed test assumes synthetic seeded workload")
            st = build_static(sc)
            base_settings = dict(sc.meta["cfg"].get("policy", {}))
            if "weights" in base_settings:
                base_settings["weights"] = tuple(base_settings["weights"])
            base = PolicyConfig(name="EAMS", kind="eams", **base_settings)
            cases = [
                PolicyConfig("Latency-only", "latency_only"),
                replace(base, name="EAMS 0.20", kind="eams", switch_penalty=0.20),
                replace(base, name="Simple LP 0.20", kind="eams_lp", estimator="last",
                        hysteresis_rel=0.0, switch_penalty=0.20),
                replace(base, name="EAMS 0.50", kind="eams", switch_penalty=0.50),
                replace(base, name="Simple LP 0.50", kind="eams_lp", estimator="last",
                        hysteresis_rel=0.0, switch_penalty=0.50),
            ]
            metadata = {"seed": seed, "start": str(sc.index[0]), "days": args.days,
                        "epochs": sc.T, "requests_offered": float(sc.demand_rps.sum()*sc.epoch_seconds),
                        "carbon_source": sc.carbon_source,
                        "observation_lag_hours": sc.meta["cfg"]["carbon"].get("observation_lag_hours", 0),
                        "observation_noise_rel": sc.meta["cfg"]["carbon"].get("observation_noise_rel", 0)}
            scenario_meta.append(metadata)
            local_rows = []
            for pc in cases:
                print(" ", pc.name, flush=True)
                row = {"seed": seed, "start": metadata["start"], "days": args.days,
                       "policy": pc.name, "kind": pc.kind, "penalty": pc.switch_penalty,
                       "estimator": pc.estimator, "hysteresis": pc.hysteresis_rel,
                       "lp_every": pc.lp_every}
                try:
                    result, _, _ = run_policy(pc, sc, st)
                    row.update(status="feasible", error="", **result)
                except (InfeasibleRoutingError, RuntimeError) as exc:
                    row.update(status="infeasible", error=str(exc))
                local_rows.append(row)
            baseline = next((r["carbon_kg"] for r in local_rows
                             if r["policy"] == "Latency-only" and r["status"] == "feasible"), None)
            for r in local_rows:
                if baseline is not None and r["status"] == "feasible":
                    r["carbon_reduction_pct"] = 100 * (1-r["carbon_kg"]/baseline)
                rows.append(r)
            # Progressive CSV checkpoint after each seed, so an interruption retains work.
            pd.DataFrame(rows).to_csv(out / "all_runs.csv", index=False)

    raw = pd.DataFrame(rows)
    feasible = raw[raw.status == "feasible"].copy()
    metrics = ["carbon_reduction_pct", "route_changes", "churn_pct", "p95_mean_ms",
               "slo_viol_cell_pct", "slo_viol_req_pct", "fallbacks", "budget_relaxed", "lp_runs"]
    group = feasible.groupby("policy", sort=False)[metrics]
    descriptives = group.agg(["mean", "std", "min", "max"])
    descriptives.columns = ["_".join(c) for c in descriptives.columns]
    descriptives.reset_index().to_csv(out / "policy_summary.csv", index=False)

    paired = pd.DataFrame([record for metric in metrics[:4] for record in
                           paired_stats(feasible, metric, policy_names)])
    paired.to_csv(out / "paired_differences.csv", index=False)
    if len(feasible) != len(raw):
        print("WARNING: some policies infeasible; paired analysis uses available complete pairs.")

    cfg_resolved = original_config.resolve()
    carbon_csv = sc.meta["cfg"].get("carbon", {}).get("csv", "")
    carbon_path = cfg_resolved.parent.parent / carbon_csv if carbon_csv else None
    manifest = {
        "git_commit": git_head(), "config": str(cfg_resolved),
        "config_sha256": digest(cfg_resolved),
        "carbon_csv": str(carbon_path) if carbon_path else None,
        "carbon_csv_sha256": digest(carbon_path) if carbon_path and carbon_path.exists() else None,
        "dates": starts, "days_per_window": args.days, "workload_seeds": seeds,
        "scenarios": scenario_meta, "policy_names": policy_names,
        "scipy_version": __import__("scipy").__version__,
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "independence_note": "Windows are fixed and repeated over each seed; uncertainty uses number of workload seeds, not seed-window rows.",
        "comparison_note": "Paired difference = EAMS minus Simple LP, identical penalty, carbon and synthetic demand within each seed-window.",
        "limitation": "A 95% t interval across 5 synthetic demand seeds is exploratory, not population-generalizable. No measured network or energy.",
        "selection": "Parameters fixed before held-out evaluation; simple 0.2/0.5, EAMS 0.2/0.5. No post-hoc nearest-change tuning.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("\n== SUMMARY (mean over seed-window runs; NOT independent CI) ==")
    main_cols = ["policy", "carbon_reduction_pct_mean", "route_changes_mean", "churn_pct_mean",
                 "p95_mean_ms_mean", "slo_viol_cell_pct_mean", "fallbacks_mean"]
    summary = pd.read_csv(out / "policy_summary.csv")
    print(summary[[c for c in main_cols if c in summary.columns]].round(3).to_string(index=False))
    print("\n== PAIRED EAMS - SIMPLE LP (95% exploratory CI across workload seeds) ==")
    print(paired.drop(columns="seed_values").round(4).to_string(index=False))
    print(f"\nSaved to {out}")

if __name__ == "__main__":
    main()
