"""Correctness checks: run with `pytest -q`."""
from pathlib import Path

from tests.scenario_helpers import feasible_scenario
import numpy as np

from eams.cli import synthetic_scenario
from eams.latency import mixture_quantile, region_queue_state, tail_single
from eams.policies import build_static, feasible, latency_plan, solve_lp
from eams.scenario import load_scenario

ROOT = Path(__file__).resolve().parent.parent


def test_latency_tail_matches_monte_carlo():
    rng = np.random.default_rng(0)
    cores, cpu = 8, 20.0
    lam = 0.75 * cores * 1000 / cpu                          # 75% utilisation
    C, theta, ov = region_queue_state(np.array([lam * cpu]), np.array([lam]), np.array([cores]))
    rtt, n = 30.0, 400_000
    wait = np.where(rng.random(n) < C[0], rng.exponential(1 / theta[0], n), 0.0)
    lat = rtt + wait + rng.exponential(cpu, n)
    q_mc = np.quantile(lat, 0.95)
    q = mixture_quantile(0.95, np.ones((1, 1)), np.full((1, 1), rtt), C[None], theta[None],
                         np.full((1, 1), 1 / cpu), ov[None])[0]
    assert abs(q - q_mc) / q_mc < 0.01
    assert abs(tail_single(np.array(120.0), rtt, C[0], theta[0], 1 / cpu, ov[0]) - (lat > 120).mean()) < 0.003


def test_mixture_quantile_is_not_weighted_average():
    w = np.array([[0.5, 0.5]])
    q = mixture_quantile(0.95, w, np.array([[10.0, 100.0]]), np.zeros((1, 2)), np.ones((1, 2)),
                         np.full((1, 2), 1 / 5.0), np.zeros((1, 2), bool))[0]
    assert q > 100.0          # half the requests pay 100 ms RTT, so p95 sits in the slow component


def test_lp_respects_constraints():
    sc = feasible_scenario(U=3, S=20, R=6, seed=3)
    st = build_static(sc)
    lam = sc.demand_rps[0]
    x, info = solve_lp(lam, sc.carbon_obs[0], None, sc, st, None, 0.0)
    assert info["status"] == 0
    assert feasible(x, lam, sc, st, None)
    base = latency_plan(lam, sc, st)
    g = lambda p: np.einsum("usr,us,s,r,r->", p, lam, sc.energy_kwh_per_req, sc.pue, sc.carbon_obs[0])  # noqa: E731
    assert g(x) <= g(base) + 1e-9



def test_switching_cost_reduces_churn():
    sc = feasible_scenario(U=2, S=10, R=5, seed=4)
    st = build_static(sc)
    lam = sc.demand_rps[0]

    x0, info0 = solve_lp(
        lam, sc.carbon_obs[0], None,
        sc, st, None, 0.0
    )
    assert x0 is not None, info0

    c1 = sc.carbon_obs[0][::-1].copy()

    free, info_free = solve_lp(
        lam, c1, x0, sc, st, None, 0.0
    )
    sticky, info_sticky = solve_lp(
        lam, c1, x0, sc, st, None, 50.0
    )

    assert free is not None, info_free
    assert sticky is not None, info_sticky

    assert feasible(free, lam, sc, st, None)
    assert feasible(sticky, lam, sc, st, None)

    assert (
        np.abs(sticky - x0).sum()
        <= np.abs(free - x0).sum() + 1e-9
    )


def test_demo_scenario_carbon_accounting():
    sc = load_scenario(ROOT / "configs" / "demo.yaml", {"days": 1})
    assert sc.carbon_true.shape == (sc.T, sc.R)
    assert sc.demand_rps.shape == (sc.T, sc.U, sc.S)
    # the controller never sees the current hour's true value (1 h observation lag)
    assert not np.allclose(sc.carbon_obs[8:], sc.carbon_true[8:])
