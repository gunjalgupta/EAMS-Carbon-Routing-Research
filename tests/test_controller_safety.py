
import numpy as np
import pytest
from tests.scenario_helpers import feasible_scenario
import eams.policies as policies
from eams.cli import synthetic_scenario
from eams.policies import (
    Policy,
    PolicyConfig,
    InfeasibleRoutingError,
    build_static,
    feasible,
    latency_plan,
)


@pytest.fixture
def setup():
    sc = feasible_scenario(U=3, S=20, R=6, seed=3)
    st = build_static(sc)
    lam = sc.demand_rps[0]
    return sc, st, lam


def test_invalid_previous_plan_is_replaced(setup):
    """The controller must not reuse an invalid previous plan."""
    sc, st, lam = setup

    pc = PolicyConfig(
        name="EAMS safety test",
        kind="eams",
        switch_penalty=0.0,
    )
    controller = Policy(pc, sc, st)

    invalid_previous = np.full(
        st.eligible.shape, np.nan
    )

    plan, info = controller.decide(
        0, lam, invalid_previous
    )

    assert np.all(np.isfinite(plan))
    assert feasible(plan, lam, sc, st, None)



def test_cost_budget_relaxation_is_recorded(
    setup, monkeypatch
):
    """Budget relaxation must be explicitly reported."""
    sc, st, lam = setup

    # Create a valid fallback before mocking the LP solver.
    safe_plan = latency_plan(lam, sc, st)

    # Prevent latency_plan from calling the mocked solver.
    monkeypatch.setattr(
        policies,
        "latency_plan",
        lambda *args: safe_plan.copy()
    )

    pc = PolicyConfig(
        name="EAMS budget test",
        kind="eams",
        cost_budget_mult=1.15,
    )
    controller = Policy(pc, sc, st)

    calls = []

    def fake_solve_lp(
        lam, c_hat, x_prev, sc, st,
        budget, switch_penalty,
        latency_weight=0.0
    ):
        calls.append(budget)

        info = {"solve_ms": 0.0, "status": 0}

        if budget is not None:
            return None, info

        return safe_plan.copy(), info

    monkeypatch.setattr(
        policies, "solve_lp", fake_solve_lp
    )

    plan, info = controller.decide(0, lam, None)

    assert len(calls) == 2
    assert calls[0] is not None
    assert calls[1] is None
    assert info["budget_relaxed"] is True
    assert feasible(plan, lam, sc, st, None)


def test_solver_failure_uses_verified_fallback(
    setup, monkeypatch
):
    """If optimization fails, use a verified safe plan."""
    sc, st, lam = setup

    pc = PolicyConfig(
        name="EAMS fallback test",
        kind="eams",
    )
    controller = Policy(pc, sc, st)

    safe_plan = latency_plan(lam, sc, st)

    monkeypatch.setattr(
        policies,
        "latency_plan",
        lambda *args: safe_plan.copy()
    )

    def failing_solver(*args, **kwargs):
        return None, {
            "solve_ms": 0.0,
            "status": 2,
        }

    monkeypatch.setattr(
        policies, "solve_lp", failing_solver
    )

    plan, info = controller.decide(0, lam, None)

    assert info["fallback"] is True
    assert feasible(plan, lam, sc, st, None)


@pytest.mark.parametrize(
    "corruption",
    ["nan", "infinity", "negative", "over_one"]
)
def test_invalid_routing_fractions_rejected(
    setup, corruption
):
    """Numerically invalid plans must never pass verification."""
    sc, st, lam = setup
    plan = latency_plan(lam, sc, st).copy()

    if corruption == "nan":
        plan.flat[0] = np.nan
    elif corruption == "infinity":
        plan.flat[0] = np.inf
    elif corruption == "negative":
        plan.flat[0] = -0.1
    elif corruption == "over_one":
        plan.flat[0] = 1.1

    assert not feasible(plan, lam, sc, st, None)


def test_actual_budget_violation_triggers_relaxation(setup):
    """A genuinely infeasible cost budget is explicitly relaxed."""
    sc, st, lam = setup

    # Zero budget cannot serve positive-cost traffic.
    pc = PolicyConfig(
        name="EAMS real budget relaxation",
        kind="eams",
        cost_budget_mult=0.0,
        switch_penalty=0.0,
    )

    controller = Policy(pc, sc, st)
    plan, info = controller.decide(0, lam, None)

    # The controller must report relaxation.
    assert info["budget_relaxed"] is True

    # The returned plan must meet SLO eligibility
    # and regional capacity constraints.
    assert feasible(plan, lam, sc, st, None)

    # The plan actually exceeds the original zero budget.
    actual_cost = policies.plan_cost(
        plan, lam, st.cost_req
    )
    assert actual_cost > 0.0
    assert not feasible(plan, lam, sc, st, 0.0)


def test_controller_rejects_impossible_demand(setup):
    """Full controller must fail closed on impossible demand."""
    sc, st, lam = setup

    pc = PolicyConfig(
        name="EAMS impossible demand",
        kind="eams",
    )
    controller = Policy(pc, sc, st)

    # Overload well beyond the total available capacity.
    impossible_lam = lam * 1000.0

    assert (
        np.sum(
            impossible_lam
            * sc.cpu_ms[None, :]
        )
        > np.sum(st.cap_work)
    )

    with pytest.raises(InfeasibleRoutingError):
        controller.decide(
            0,
            impossible_lam,
            None,
        )
