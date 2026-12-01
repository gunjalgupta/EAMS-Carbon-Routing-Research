"""Command-line entry point.

    python -m eams.cli main        --config configs/demo.yaml
    python -m eams.cli ablation    --config configs/demo.yaml
    python -m eams.cli pareto      --config configs/demo.yaml
    python -m eams.cli sensitivity --config configs/demo.yaml
    python -m eams.cli scalability
    python -m eams.cli all         --config configs/demo.yaml

Outputs go to results/<scenario name>/ : CSV + Markdown tables, PDF/PNG figures,
and run_info.json (config, git commit, package versions) for provenance.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .policies import PolicyConfig, build_static, default_policies, solve_lp
from .scenario import Region, Scenario, Service, UserRegion, load_scenario
from .simulate import CDF_GRID_MS, run_all, run_policy

from .policies import InfeasibleRoutingError
MAIN_COLS = ["carbon_kg", "g_per_1M_req", "carbon_reduction_pct", "p95_mean_ms", "p95_max_ms",
             "slo_viol_cell_pct", "slo_viol_any_epoch_pct", "slo_viol_req_pct", "cost_rel", "churn_pct", "route_changes",
             "stability_pct", "overload_epochs", "fallbacks", "lp_runs", "solve_ms_mean"]


_OVERRIDES: dict = {}


def _load(config, extra: dict | None = None) -> Scenario:
    ov = dict(_OVERRIDES)
    if extra:
        ov.update(extra)
    return load_scenario(config, ov or None)


def _out(sc: Scenario, root: Path) -> Path:
    p = root / "results" / sc.name
    p.mkdir(parents=True, exist_ok=True)
    return p


def _write(tab: pd.DataFrame, out: Path, stem: str, cols=None):
    t = tab[cols] if cols else tab
    t.to_csv(out / f"{stem}.csv")
    (out / f"{stem}.md").write_text(t.round(3).to_markdown())
    print(f"\n== {stem} ==\n{t.round(2).to_string()}")


def _eams_kwargs(sc: Scenario) -> dict:
    p = dict(sc.meta["cfg"].get("policy", {}))
    if "weights" in p:
        p["weights"] = tuple(p["weights"])
    return p


def _provenance(out: Path, sc: Scenario, cmd: str):
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = ""
    import scipy
    info = {"command": cmd, "scenario": sc.name, "carbon_source": sc.carbon_source, "git_commit": commit,
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "config": sc.meta["cfg"]}
    (out / f"run_info_{cmd}.json").write_text(json.dumps(info, indent=2, default=str))
    if sc.carbon_source == "demo":
        print("\n!! carbon_source = demo: SYNTHETIC carbon data. Do not report these numbers. !!")


# ---------------------------------------------------------------------------
def cmd_main(config, root):
    sc = _load(config)
    st = build_static(sc)
    out = _out(sc, root)
    tab, traces, cdfs = run_all(default_policies(_eams_kwargs(sc)), sc, st)
    _write(tab, out, "table_main", MAIN_COLS)
    for name, df in traces.items():
        df.to_csv(out / f"trace_{name}.csv")
    plots.cumulative_carbon(traces, out)
    plots.latency_cdf(cdfs, CDF_GRID_MS, list(sc.slo_ms), out)
    plots.p95_timeseries(traces, out)
    plots.region_shares(traces["EAMS"], [r.id for r in sc.regions], out, "EAMS")
    plots.region_shares(traces["Latency-only"], [r.id for r in sc.regions], out, "Latency-only")
    elig = pd.DataFrame(
        [{"user": u.id, "service": s.id, **{r.id: f"{st.predicted_p95[i, j, k]:.0f}{'' if st.eligible[i, j, k] else ' x'}"
                                            for k, r in enumerate(sc.regions)}}
         for i, u in enumerate(sc.users) for j, s in enumerate(sc.services)])
    (out / "table_eligibility.md").write_text(
        "Predicted p95 (ms) at rho_max; 'x' = not SLO-eligible\n\n" + elig.to_markdown(index=False))
    pd.DataFrame(sc.rtt_ms, index=[u.id for u in sc.users], columns=[r.id for r in sc.regions]).round(1)\
        .to_csv(out / "rtt_ms_used.csv")
    _provenance(out, sc, "main")
    return tab


def cmd_ablation(config, root):
    sc = _load(config)
    st = build_static(sc)
    out = _out(sc, root)
    e = _eams_kwargs(sc)
    full = PolicyConfig("EAMS (full)", "eams", **e)
    variants = [
        PolicyConfig("Latency-only", "latency_only"),
        full,
        replace(full, name="no smoothing", estimator="last"),
        replace(full, name="no hysteresis", hysteresis_rel=0.0),
        replace(full, name="no switching cost", switch_penalty=0.0),
        replace(full, name="no cost budget", cost_budget_mult=None),
        replace(full, name="LP every epoch", kind="eams_lp"),
        replace(full, name="greedy only", kind="eams_greedy"),
    ]
    tab, _, _ = run_all(variants, sc, st)
    _write(tab, out, "table_ablation", MAIN_COLS)
    plots.ablation(tab.drop(index="Latency-only"), out)
    _provenance(out, sc, "ablation")
    return tab


def cmd_pareto(config, root, weights=(0, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 20)):
    sc = _load(config)
    st = build_static(sc)
    out = _out(sc, root)
    e = _eams_kwargs(sc)
    pols = [PolicyConfig("Latency-only", "latency_only"), PolicyConfig("Carbon-only", "carbon_only", cost_budget_mult=None)]
    pols += [PolicyConfig(f"EAMS lw={w}", "eams", **{**e, "latency_weight": w}) for w in weights]
    tab, _, _ = run_all(pols, sc, st)
    _write(tab, out, "table_pareto", MAIN_COLS)
    plots.pareto(tab[tab.index.str.startswith("EAMS")], tab.loc[["Latency-only", "Carbon-only"]], out)
    _provenance(out, sc, "pareto")
    return tab


def cmd_sensitivity(config, root):
    base = _load(config)
    out = _out(base, root)
    rows = []
    sweeps = {
        "carbon_obs_noise_rel": [("carbon", {"observation_noise_rel": v, "observation_bias_rel": 0.0}) for v in (0, 0.05, 0.15, 0.30)],
        "carbon_obs_bias_rel": [("carbon", {"observation_noise_rel": 0.0, "observation_bias_rel": v}) for v in (-0.15, 0.15)],
        "slo_scale": [("slo", v) for v in (0.7, 0.85, 1.0, 1.25)],
        "load_scale": [("load", v) for v in (0.5, 1.0, 1.5)],
    }
    for sweep, items in sweeps.items():
        for kind, val in items:
            cfg = base.meta["cfg"]
            if kind == "carbon":
                ov = {"carbon": val}
                label = val.get("observation_noise_rel") if sweep.endswith("noise_rel") else val["observation_bias_rel"]
            elif kind == "slo":
                ov = {"services": [{**s, "slo_p95_ms": s["slo_p95_ms"] * val} for s in cfg["services"]]}
                label = val
            else:
                ov = {"users": [{**u, "peak_rps": u["peak_rps"] * val} for u in cfg["users"]]}
                label = val
            sc = _load(config, ov)
            st = build_static(sc)
            pols = [p for p in default_policies(_eams_kwargs(sc)) if p.name in ("Latency-only", "EAMS", "Oracle")]
            
            # Evaluate policies separately: infeasibility of one policy must not
            # be attributed to other policies that remain feasible.
            policy_results = {}
            for pc in pols:
                try:
                    summary, _, _ = run_policy(pc, sc, st)
                    policy_results[pc.name] = (summary, None)
                except (InfeasibleRoutingError, RuntimeError) as exc:
                    # RuntimeError includes a provably infeasible Static-best LP;
                    # do not mask programming bugs in unrelated exception classes.
                    policy_results[pc.name] = (None, str(exc))
                    print(f"INFEASIBLE: {sweep}={label} policy={pc.name} — {exc}")

            baseline, baseline_reason = policy_results["Latency-only"]
            baseline_kg = baseline["carbon_kg"] if baseline is not None else None
            baseline_cost = baseline["cost"] if baseline is not None else None
            for pc in pols:
                summary, reason = policy_results[pc.name]
                if summary is None:
                    data = {col: float("nan") for col in MAIN_COLS}
                    status = "infeasible"
                    note = reason
                else:
                    data = {col: summary.get(col, float("nan")) for col in MAIN_COLS}
                    data["carbon_reduction_pct"] = (
                        100 * (1 - summary["carbon_kg"] / baseline_kg)
                        if baseline_kg is not None and baseline_kg > 0
                        else float("nan")
                    )
                    data["cost_rel"] = (
                        summary["cost"] / baseline_cost
                        if baseline_cost is not None and baseline_cost > 0
                        else float("nan")
                    )
                    status = "feasible"
                    note = ("baseline unavailable: " + baseline_reason
                            if baseline is None else "")
                rows.append({
                    "sweep": sweep, "value": label, "policy": pc.name,
                    "status": status, "reason": note, **data,
                })

    df = pd.DataFrame(rows)
    df.to_csv(out / "table_sensitivity.csv", index=False)
    (out / "table_sensitivity.md").write_text(df.round(3).to_markdown(index=False))
    print(df[["sweep", "value", "policy", "carbon_reduction_pct", "p95_mean_ms", "slo_viol_cell_pct", "churn_pct"]].round(2).to_string())
    _provenance(out, base, "sensitivity")
    return df


def synthetic_scenario(U: int, S: int, R: int, seed: int = 0) -> Scenario:
    rng = np.random.default_rng(seed)
    regions = [Region(f"r{i}", f"r{i}", "-", 0, 0, cores=int(rng.integers(32, 129)), pue=1.15,
                      price=float(rng.uniform(1, 1.2))) for i in range(R)]
    users = [UserRegion(f"u{i}", 0, 0, 0, 1.0) for i in range(U)]
    services = [Service(f"s{i}", cpu_ms=float(rng.uniform(5, 50)), slo_p95_ms=float(rng.uniform(100, 250)),
                        share=1.0) for i in range(S)]
    cap = sum(r.cores for r in regions) * 1000 * 0.5          # load at 50% of total capacity
    cpu = np.array([s.cpu_ms for s in services])
    lam = rng.dirichlet(np.ones(U * S)).reshape(U, S) * cap / cpu[None, :] / 1.0
    lam = lam * cap / (lam * cpu[None, :]).sum()
    idx = pd.date_range("2024-01-01", periods=1, freq="15min", tz="UTC")
    c = rng.uniform(20, 500, R)
    return Scenario("scal", 15, idx, regions, users, services, rtt_ms=rng.uniform(5, 120, (U, R)),
                    demand_rps=lam[None], carbon_true=c[None], carbon_obs=c[None],
                    energy_kwh_per_req=cpu / 1000 * 8 / 3.6e6, rho_max=0.8, carbon_source="synthetic")


def cmd_scalability(root, services=(10, 50, 100, 500, 1000), regions=(5, 10, 20), users=5, reps=3):
    out = root / "results" / "scalability"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for R in regions:
        for S in services:
            sc = synthetic_scenario(users, S, R)
            st = build_static(sc)
            x0, _ = solve_lp(sc.demand_rps[0], sc.carbon_obs[0], None, sc, st, None, 0.0)
            times = []
            for _ in range(reps):
                c = sc.carbon_obs[0] * np.random.default_rng(len(times)).uniform(0.8, 1.2, R)
                _, info = solve_lp(sc.demand_rps[0], c, x0, sc, st, None, 0.5)
                times.append(info["solve_ms"])
            rows.append({"regions": R, "services": S, "users": users, "n_vars": info["n_vars"],
                         "n_cons": info["n_cons"], "solve_ms": float(np.median(times))})
            print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(out / "table_scalability.csv", index=False)
    (out / "table_scalability.md").write_text(df.round(2).to_markdown(index=False))
    plots.scalability(df, out)
    (out / "run_info_scalability.json").write_text(json.dumps(
        {"python": platform.python_version(), "machine": platform.machine(), "processor": platform.processor()}, indent=2))
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["main", "ablation", "pareto", "sensitivity", "scalability", "all"])
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--days", type=float, help="override evaluation length (quick runs)")
    a = ap.parse_args()
    if a.days:
        _OVERRIDES["days"] = a.days
    root = Path(a.config).resolve().parent.parent if a.command != "scalability" else Path.cwd()
    t0 = time.time()
    if a.command in ("main", "all"):
        cmd_main(a.config, root)
    if a.command in ("ablation", "all"):
        cmd_ablation(a.config, root)
    if a.command in ("pareto", "all"):
        cmd_pareto(a.config, root)
    if a.command in ("sensitivity", "all"):
        cmd_sensitivity(a.config, root)
    if a.command in ("scalability", "all"):
        cmd_scalability(root)
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
