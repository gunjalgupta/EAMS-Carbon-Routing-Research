"""Run a policy over a scenario and compute metrics.

Metric definitions (these are the definitions to put in the paper)
------------------------------------------------------------------
carbon_kg          sum over epochs of  lam * x * dt * e_s * PUE_r * c_true(r)  / 1000
                   (operational, dynamic energy only; c_true = intensity in effect,
                   never the controller's estimate)
g_per_1k_req       carbon normalised per 1,000 requests
p95_ms (per epoch) 95th percentile of the request-weighted latency mixture of ALL
                   requests in the epoch, from the analytic distribution
p95_mean_ms        request-weighted mean of the per-epoch p95
p95_max_ms         worst per-epoch p95
slo_viol_req_pct   % of requests whose latency exceeds their service's SLO
slo_viol_cell_pct  % of (epoch, user region, service) cells whose p95 exceeds the SLO
slo_viol_any_epoch_pct % of epochs containing at least one violating (user,service) cell
cost_rel           total cost / Latency-only total cost (filled in by the runner)
churn_pct          mean over epochs of  0.5 * sum |x_t - x_{t-1}|  (request-weighted),
                   i.e. % of traffic re-routed per epoch
route_changes      epochs in which more than 1% of traffic was re-routed
stability_pct      100 * (1 - route_changes / epochs)
overload_epochs    epochs in which any region exceeded 100% CPU
fallbacks, lp_runs, solve_ms_mean / _p99
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .latency import mixture_quantile, region_queue_state, tail_single
from .policies import Policy, PolicyConfig, Static, plan_cost

CDF_GRID_MS = np.linspace(0, 400, 201)


def run_policy(pc: PolicyConfig, sc, st: Static) -> tuple[dict, pd.DataFrame, np.ndarray]:
    pol = Policy(pc, sc, st)
    dt = sc.epoch_seconds
    nu = 1.0 / sc.cpu_ms                                   # per ms
    slo = sc.slo_ms
    x_prev = None
    rows = []
    tail_acc = np.zeros_like(CDF_GRID_MS)
    tot_req = 0.0
    for t in range(sc.T):
        lam = sc.demand_rps[t]
        x, info = pol.decide(t, lam, x_prev)

        rate = np.einsum("usr,us->r", x, lam)
        work = np.einsum("usr,us,s->r", x, lam, sc.cpu_ms)
        C, theta, ov = region_queue_state(work, rate, sc.cores)

        # latency per (u, s)
        R = sc.R
        rtt_b = np.broadcast_to(sc.rtt_ms[:, None, :], x.shape)
        nu_b = np.broadcast_to(nu[None, :, None], x.shape)
        C_b, th_b, ov_b = (np.broadcast_to(v[None, None, :], x.shape) for v in (C, theta, ov))
        p95_us = mixture_quantile(0.95, x, rtt_b, C_b, th_b, nu_b, ov_b)
        viol_us = (x * tail_single(slo[None, :, None], rtt_b, C_b, th_b, nu_b, ov_b)).sum(-1)

        w = lam[..., None] * x                                  # request rate per (u,s,r)
        req = lam.sum() * dt
        flat_w = (w / max(w.sum(), 1e-12)).reshape(1, -1)
        p95_all = float(mixture_quantile(0.95, flat_w, rtt_b.reshape(1, -1), C_b.reshape(1, -1),
                                         th_b.reshape(1, -1), nu_b.reshape(1, -1), ov_b.reshape(1, -1))[0])
        tails = tail_single(CDF_GRID_MS[:, None], rtt_b.reshape(1, -1), C_b.reshape(1, -1),
                            th_b.reshape(1, -1), nu_b.reshape(1, -1), ov_b.reshape(1, -1))
        tail_acc += (tails * w.reshape(1, -1)).sum(-1) * dt
        tot_req += req

        g = float(np.einsum("usr,us,s,r,r->", x, lam, sc.energy_kwh_per_req, sc.pue, sc.carbon_true[t])) * dt
        cost = plan_cost(x, lam, st.cost_req) * dt
        churn = 0.0 if x_prev is None else float(0.5 * (lam[..., None] * np.abs(x - x_prev)).sum() / lam.sum())

        rows.append({
            "time": sc.index[t], "requests": req, "carbon_g": g, "cost": cost,
            "p95_ms": p95_all, "viol_req": float((viol_us * lam).sum() * dt),
            "viol_cells": int((p95_us > slo[None, :] + 1e-6).sum()), "cells": int(p95_us.size),
            "churn": churn, "overload": bool(ov.any()), "util_max": float((work / sc.capacity_cpu_ms_per_s).max()),
            "solver": info["solver"], "solve_ms": info["solve_ms"], "fallback": info["fallback"],
            "held": info["held"], "budget_relaxed": info["budget_relaxed"],
            **{f"share_{r.id}": float(w[..., j].sum() / max(w.sum(), 1e-12)) for j, r in enumerate(sc.regions)},
        })
        x_prev = x

    df = pd.DataFrame(rows).set_index("time")
    cdf = 1 - tail_acc / max(tot_req, 1e-12)
    return summarise(pc.name, df), df, cdf


def summarise(name: str, df: pd.DataFrame) -> dict:
    req = df["requests"].sum()
    changes = int((df["churn"] > 0.01).sum())
    lp = df[df["solver"] == "lp"]
    return {
        "policy": name,
        "carbon_kg": df["carbon_g"].sum() / 1000,
        "g_per_1M_req": df["carbon_g"].sum() / req * 1e6,
        "p95_mean_ms": float(np.average(df["p95_ms"], weights=df["requests"])),
        "p95_max_ms": float(df["p95_ms"].max()),
        "slo_viol_req_pct": 100 * df["viol_req"].sum() / req,
        "slo_viol_cell_pct": 100 * df["viol_cells"].sum() / df["cells"].sum(),
        "slo_viol_any_epoch_pct": 100 * (df["viol_cells"] > 0).mean(),
        # DEPRECATED compatibility alias; it measures cells, NOT epochs.
        # Remove after downstream experiment scripts and old CSV consumers migrate.
        "slo_viol_epoch_pct": 100 * df["viol_cells"].sum() / df["cells"].sum(),
        "cost": df["cost"].sum(),
        "churn_pct": 100 * df["churn"].mean(),
        "route_changes": changes,
        "stability_pct": 100 * (1 - changes / len(df)),
        "overload_epochs": int(df["overload"].sum()),
        "fallbacks": int(df["fallback"].sum()),
        "held_by_hysteresis": int(df["held"].sum()),
        "budget_relaxed": int(df["budget_relaxed"].sum()),
        "lp_runs": int(len(lp)),
        "solve_ms_mean": float(lp["solve_ms"].mean()) if len(lp) else 0.0,
        "solve_ms_p99": float(lp["solve_ms"].quantile(0.99)) if len(lp) else 0.0,
        "epochs": len(df),
        "requests": req,
    }


def run_all(policies, sc, st) -> tuple[pd.DataFrame, dict, dict]:
    summaries, traces, cdfs = [], {}, {}
    for pc in policies:
        s, df, cdf = run_policy(pc, sc, st)
        summaries.append(s)
        traces[pc.name] = df
        cdfs[pc.name] = cdf
    tab = pd.DataFrame(summaries).set_index("policy")
    base = "Latency-only" if "Latency-only" in tab.index else tab.index[0]
    tab["carbon_reduction_pct"] = 100 * (1 - tab["carbon_kg"] / tab.loc[base, "carbon_kg"])
    tab["cost_rel"] = tab["cost"] / tab.loc[base, "cost"]
    return tab, traces, cdfs
