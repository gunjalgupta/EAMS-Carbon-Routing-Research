"""Regression checks for the 2026-12-01 implementation audit."""
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eams.cli import cmd_sensitivity
from eams.policies import Policy, PolicyConfig, build_static, feasible
from eams.scenario import load_scenario
from eams.simulate import summarise
from tests.scenario_helpers import feasible_scenario


ROOT = Path(__file__).resolve().parents[1]


def test_zero_noise_bias_applies_without_modifying_true_carbon():
    path = ROOT / "configs" / "demo.yaml"
    base = load_scenario(path, {"days": 1, "carbon": {"observation_noise_rel": 0.0, "observation_bias_rel": 0.0}})
    biased = load_scenario(path, {"days": 1, "carbon": {"observation_noise_rel": 0.0, "observation_bias_rel": 0.15}})
    np.testing.assert_allclose(biased.carbon_true, base.carbon_true)
    np.testing.assert_allclose(biased.carbon_obs, base.carbon_obs * 1.15)


def test_slo_cell_and_any_epoch_metrics_not_conflated():
    df = pd.DataFrame({
        "requests": [100., 100.], "carbon_g": [1., 1.], "p95_ms": [20., 20.],
        "viol_req": [1., 0.], "viol_cells": [1, 0], "cells": [10, 10],
        "cost": [2., 2.], "churn": [0., 0.], "overload": [False, False],
        "fallback": [False, False], "held": [False, False],
        "budget_relaxed": [False, False], "solver": ["lp", "keep"],
        "solve_ms": [1., 0.],
    })
    result = summarise("test", df)
    assert result["slo_viol_cell_pct"] == 5.0
    assert result["slo_viol_any_epoch_pct"] == 50.0
    assert result["slo_viol_req_pct"] == 0.5
    assert result["slo_viol_epoch_pct"] == 5.0  # deprecated alias


def test_static_best_fixed_and_feasible_for_multiple_epochs():
    sc = feasible_scenario(U=2, S=3, R=4, seed=9)
    sc.index = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    sc.demand_rps = np.stack([sc.demand_rps[0] * scale for scale in (0.7, 1., 0.8)])
    sc.carbon_true = np.stack([sc.carbon_true[0] * scale for scale in (1., 1.4, 0.8)])
    sc.carbon_obs = sc.carbon_true.copy()
    st = build_static(sc)
    policy = Policy(PolicyConfig("Static-best", "static_best", cost_budget_mult=None), sc, st)
    plans = [policy.decide(t, sc.demand_rps[t], None)[0] for t in range(sc.T)]
    for t, plan in enumerate(plans):
        np.testing.assert_allclose(plan, plans[0])
        assert feasible(plan, sc.demand_rps[t], sc, st, None)


def test_sensitivity_handles_single_policy_failure(monkeypatch, tmp_path):
    import eams.cli as cli

    sc = load_scenario(ROOT / "configs" / "demo.yaml", {"days": 1})
    monkeypatch.setattr(cli, "_load", lambda config, extra=None: sc)
    monkeypatch.setattr(cli, "build_static", lambda _: object())
    monkeypatch.setattr(cli, "_provenance", lambda *args: None)
    policies = [PolicyConfig("Latency-only", "latency_only"),
                PolicyConfig("EAMS", "eams"), PolicyConfig("Oracle", "oracle")]
    monkeypatch.setattr(cli, "default_policies", lambda kwargs: policies)

    def fake_run(pc, scenario, static):
        if pc.name == "EAMS":
            from eams.policies import InfeasibleRoutingError
            raise InfeasibleRoutingError("synthetic failure")
        return {"carbon_kg": 10. if pc.name == "Latency-only" else 5., "cost": 4.}, None, None

    monkeypatch.setattr(cli, "run_policy", fake_run)
    result = cmd_sensitivity(str(ROOT / "configs" / "demo.yaml"), tmp_path)
    trial = result[(result.sweep == "carbon_obs_noise_rel") & (result.value == 0)]
    assert trial.set_index("policy").loc["Latency-only", "status"] == "feasible"
    assert trial.set_index("policy").loc["EAMS", "status"] == "infeasible"
    assert trial.set_index("policy").loc["Oracle", "status"] == "feasible"
    assert trial.set_index("policy").loc["Oracle", "carbon_reduction_pct"] == 50.
