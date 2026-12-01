
import numpy as np

from eams.scenario import load_scenario
from eams.cli import _eams_kwargs
from eams.policies import build_static, default_policies, Policy, feasible
from eams.latency import (
    region_queue_state,
    mixture_quantile,
)

sc = load_scenario(
    "configs/real_carboncast_constrained.yaml",
    {"days": 7},
)
st = build_static(sc)

pc = next(
    p for p in default_policies(_eams_kwargs(sc))
    if p.name == "Oracle"
)
policy = Policy(pc, sc, st)

prev = None
violations = 0
examples = []

for t in range(sc.T):
    lam = sc.demand_rps[t]
    x, info = policy.decide(t, lam, prev)

    assert feasible(x, lam, sc, st, None)

    rate = np.einsum("usr,us->r", x, lam)
    work = np.einsum("usr,us,s->r", x, lam, sc.cpu_ms)

    C, theta, overloaded = region_queue_state(
        work, rate, sc.cores
    )

    shape = x.shape

    actual_p95 = mixture_quantile(
        0.95,
        x,
        np.broadcast_to(sc.rtt_ms[:, None, :], shape),
        np.broadcast_to(C[None, None, :], shape),
        np.broadcast_to(theta[None, None, :], shape),
        np.broadcast_to(
            (1.0 / sc.cpu_ms)[None, :, None],
            shape,
        ),
        np.broadcast_to(overloaded[None, None, :], shape),
    )

    bad = actual_p95 > sc.slo_ms[None, :] + 1e-6

    for u, s in np.argwhere(bad):
        violations += 1

        if len(examples) < 10:
            active = np.flatnonzero(x[u, s] > 1e-6)
            examples.append({
                "epoch": t,
                "user": int(u),
                "service": int(s),
                "slo": float(sc.slo_ms[s]),
                "actual_p95": float(actual_p95[u, s]),
                "active_regions": active.tolist(),
                "shares": x[u, s, active].round(3).tolist(),
                "predicted_p95": (
                    st.predicted_p95[u, s, active]
                    .round(2).tolist()
                ),
                "utilization": (
                    work[active]
                    / (sc.cores[active] * 1000)
                ).round(3).tolist(),
                "actual_mean_cpu": (
                    np.divide(
                        work[active],
                        rate[active],
                        out=np.zeros_like(work[active]),
                        where=rate[active] > 0,
                    )
                ).round(2).tolist(),
            })

    prev = x

print("Total violating cells:", violations)
print(
    "Violation percentage:",
    round(100 * violations / (sc.T * sc.U * sc.S), 3),
)

for example in examples:
    print(example)
