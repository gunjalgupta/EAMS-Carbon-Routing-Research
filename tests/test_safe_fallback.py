import numpy as np
from tests.scenario_helpers import feasible_scenario
import pytest

from eams.cli import synthetic_scenario
from eams.policies import (
    build_static,
    latency_plan,
    feasible,
    InfeasibleRoutingError,
)


def test_lp_rescues_greedy_failure():
    """A feasible scenario must not fail due to greedy ordering."""
    sc = feasible_scenario(U=3, S=20, R=6, seed=3)
    st = build_static(sc)
    lam = sc.demand_rps[0]

    plan = latency_plan(lam, sc, st)

    assert plan is not None
    assert feasible(plan, lam, sc, st, None)
    assert np.allclose(plan.sum(axis=2), 1.0)


def test_impossible_capacity_fails_cleanly():
    """A genuinely impossible full-demand plan must not be invented."""
    sc = feasible_scenario(U=3, S=20, R=6, seed=3)
    st = build_static(sc)

    # Excessively increase load beyond regional capacity.
    lam = sc.demand_rps[0] * 1000.0

    with pytest.raises(InfeasibleRoutingError):
        latency_plan(lam, sc, st)


def test_build_static_never_overrides_slo_eligibility():
    """Strict SLOs must not create fake eligible regions."""
    sc = synthetic_scenario(U=3, S=20, R=6, seed=3)

    # Update the actual service SLO definitions.
    for service in sc.services:
        service.slo_p95_ms = 0.01

    st = build_static(sc)

    expected = (
        st.predicted_p95
        <= sc.slo_ms[None, :, None]
    )

    assert np.array_equal(st.eligible, expected)
    assert np.all(st.no_eligible)
    assert not st.eligible.any()

    with pytest.raises(InfeasibleRoutingError):
        latency_plan(sc.demand_rps[0], sc, st)

