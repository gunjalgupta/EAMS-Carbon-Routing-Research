from pathlib import Path

import numpy as np
import pandas as pd

from eams.scenario import load_scenario
from eams.cli import _eams_kwargs
from eams.policies import (
    Policy, PolicyConfig, build_static,
    feasible, InfeasibleRoutingError,
)
from eams.latency import region_queue_state, mixture_quantile

CONFIG = "configs/real_carboncast_constrained.yaml"
OUT = Path("results/dynamic_outage")
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "oregon"
OUTAGE_START = 48
OUTAGE_END = 72
PENALTIES = [0.2, 0.5]

sc = load_scenario(CONFIG, {"days": 7})
target = next(
    i for i, r in enumerate(sc.regions)
    if r.id == TARGET
)

assert sc.T == 168

def run_experiment(penalty, inject_outage):
    # Separate state for every run.
    st = build_static(sc)
    original_eligible = st.eligible.copy()
    original_capacity = st.cap_work.copy()

    settings = _eams_kwargs(sc)
    settings["switch_penalty"] = penalty

    pc = PolicyConfig(
        name=f"EAMS penalty={penalty}",
        kind="eams",
        **settings,
    )

    controller = Policy(pc, sc, st)

    previous = None
    records = []

    for t in range(sc.T):
        event = "normal"

        if inject_outage and t == OUTAGE_START:
            st.eligible[:, :, target] = False
            st.cap_work[target] = 0.0
            st.no_eligible[:] = ~st.eligible.any(axis=2)
            event = "outage_start"

        if inject_outage and t == OUTAGE_END:
            st.eligible[:] = original_eligible
            st.cap_work[:] = original_capacity
            st.no_eligible[:] = ~st.eligible.any(axis=2)
            event = "restored"

        lam = sc.demand_rps[t]

        try:
            x, info = controller.decide(
                t, lam, previous
            )

            if not feasible(x, lam, sc, st, None):
                raise AssertionError(
                    f"Invalid routing plan at epoch {t}"
                )

        except InfeasibleRoutingError as exc:
            records.append({
                "epoch": t,
                "time": str(sc.index[t]),
                "event": event,
                "status": "infeasible",
                "reason": str(exc),
            })
            print(
                f"INFEASIBLE at epoch {t}: {exc}"
            )
            break

        # Verify that no requests go to a disabled region.
        if inject_outage and OUTAGE_START <= t < OUTAGE_END:
            assert np.allclose(x[:, :, target], 0.0)

        rate = np.einsum("usr,us->r", x, lam)
        work = np.einsum(
            "usr,us,s->r",
            x, lam, sc.cpu_ms
        )

        C, theta, overloaded = region_queue_state(
            work, rate, sc.cores
        )

        shape = x.shape

        p95 = mixture_quantile(
            0.95,
            x,
            np.broadcast_to(
                sc.rtt_ms[:, None, :], shape
            ),
            np.broadcast_to(
                C[None, None, :], shape
            ),
            np.broadcast_to(
                theta[None, None, :], shape
            ),
            np.broadcast_to(
                (1 / sc.cpu_ms)[None, :, None],
                shape,
            ),
            np.broadcast_to(
                overloaded[None, None, :], shape
            ),
        )

        violations = int(
            (p95 > sc.slo_ms[None, :] + 1e-6).sum()
        )

        carbon_g = float(
            np.einsum(
                "usr,us,s,r,r->",
                x, lam,
                sc.energy_kwh_per_req,
                sc.pue,
                sc.carbon_true[t],
            )
            * sc.epoch_seconds
        )

        churn = (
            0.0 if previous is None else
            float(
                0.5 * (
                    lam[..., None]
                    * np.abs(x - previous)
                ).sum()
                / max(lam.sum(), 1e-12)
            )
        )

        oregon_share = float(
            (x[:, :, target] * lam).sum()
            / max(lam.sum(), 1e-12)
        )

        records.append({
            "epoch": t,
            "time": str(sc.index[t]),
            "event": event,
            "status": "feasible",
            "reason": "",
            "oregon_share": oregon_share,
            "carbon_g": carbon_g,
            "churn": churn,
            "route_changed": churn > 0.01,
            "violating_cells": violations,
            "fallback": info["fallback"],
            "budget_relaxed":
                info["budget_relaxed"],
            "solve_ms": info["solve_ms"],
            "solver": info["solver"],
        })

        previous = x.copy()

    return pd.DataFrame(records)


summaries = []

for penalty in PENALTIES:
    for outage in [False, True]:
        label = (
            "dynamic_outage" if outage
            else "no_outage"
        )

        df = run_experiment(penalty, outage)
        df.to_csv(
            OUT / f"penalty_{penalty}_{label}.csv",
            index=False,
        )

        successful = df[df["status"] == "feasible"]

        result = {
            "penalty": penalty,
            "experiment": label,
            "status": (
                "feasible"
                if len(successful) == sc.T
                else "infeasible"
            ),
            "completed_epochs": len(successful),
            "carbon_kg":
                successful["carbon_g"].sum() / 1000,
            "route_changes":
                int(successful["route_changed"].sum()),
            "violating_cells":
                int(successful["violating_cells"].sum()),
            "fallbacks":
                int(successful["fallback"].sum()),
            "budget_relaxations":
                int(successful["budget_relaxed"].sum()),
        }

        if outage and len(successful) == sc.T:
            during = successful[
                (successful["epoch"] >= OUTAGE_START)
                & (successful["epoch"] < OUTAGE_END)
            ]
            after = successful[
                successful["epoch"] >= OUTAGE_END
            ]

            result["max_outage_share"] = (
                during["oregon_share"].max()
            )
            result["share_at_restoration"] = (
                after.iloc[0]["oregon_share"]
            )
            result["ever_reused_after_restore"] = bool(
                (after["oregon_share"] > 1e-6).any()
            )

        summaries.append(result)

        print(
            f"penalty={penalty}, "
            f"experiment={label}, "
            f"status={result['status']}, "
            f"carbon={result['carbon_kg']:.3f} kg, "
            f"changes={result['route_changes']}, "
            f"SLO cells={result['violating_cells']}"
        )

summary = pd.DataFrame(summaries)
summary.to_csv(OUT / "summary.csv", index=False)

print("\n== DYNAMIC OUTAGE SUMMARY ==")
print(summary.to_string(index=False))

print("\nSaved:", OUT)
