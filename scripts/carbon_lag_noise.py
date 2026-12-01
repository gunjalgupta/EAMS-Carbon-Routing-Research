#!/usr/bin/env python3
"""Controlled EAMS carbon-signal lag x noise study.

Hold TRUE carbon and workload fixed. For t >= warmup, observed(t) =
max(0, true(t-lag) * (1 + GaussianNoise(t-lag, region))).
Same independently generated source-time errors are reused across lag settings
for a given seed (common random numbers). No future-value fill.

The first `warmup` hours are excluded from ALL policies and metrics. A fresh
controller starts at the first scored epoch; this is a bounded-horizon experiment.

This is an analytical simulation, not measured data-center emissions.
"""
from __future__ import annotations

import argparse
from copy import copy
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from eams.scenario import load_scenario
from eams.cli import _eams_kwargs
from eams.policies import PolicyConfig, build_static, InfeasibleRoutingError
from eams.simulate import run_policy

LAGS = (0, 1, 3, 6)
NOISES = (0.0, 0.05, 0.10, 0.20)
SEEDS = (11, 22, 33)
PENALTIES = (0.2, 0.5)


def window(sc, begin):
    new = copy(sc)
    new.index = sc.index[begin:].copy()
    new.demand_rps = sc.demand_rps[begin:].copy()
    new.carbon_true = sc.carbon_true[begin:].copy()
    new.carbon_obs = sc.carbon_obs[begin:].copy()
    return new


def ci_half_width(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return np.nan
    return float(student_t.ppf(0.975, len(a)-1) * a.std(ddof=1) / np.sqrt(len(a)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/real_carboncast_constrained.yaml')
    ap.add_argument('--days', type=int, default=7)
    ap.add_argument('--out', default='results/carbon_lag_noise')
    args = ap.parse_args()
    if args.days < 1:
        ap.error('--days must be >= 1')

    full = load_scenario(args.config, {'days': args.days})
    if full.epoch_minutes != 60:
        raise ValueError('This experiment assumes hourly epochs; no silent lag unit conversion.')
    warmup = max(LAGS)
    if full.T <= warmup:
        raise ValueError('Not enough hourly epochs for the specified warm-up')
    if not np.isfinite(full.carbon_true).all() or np.any(full.carbon_true < 0):
        raise ValueError('Invalid true carbon trace')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = window(full, warmup)
    st = build_static(base)
    results = []

    def collect(label, pc, sc, lag, noise, seed, reference_kg):
        row = dict(policy=label, lag_hours=lag, noise_rel=noise, seed=seed,
                   source=sc.carbon_source, evaluated_epochs=sc.T)
        try:
            summary, _, _ = run_policy(pc, sc, st)
            row.update(summary)
            row['status'] = 'feasible'
            row['reason'] = ''
            row['carbon_reduction_pct'] = 100*(1-summary['carbon_kg']/reference_kg)
        except InfeasibleRoutingError as e:
            row.update(status='infeasible', reason=str(e), carbon_reduction_pct=np.nan)
        return row

    baseline_pc = PolicyConfig(name='Latency-only', kind='latency_only')
    baseline, _, _ = run_policy(baseline_pc, base, st)
    reference_kg = baseline['carbon_kg']
    if reference_kg <= 0:
        raise ValueError('Baseline carbon emissions must be positive')
    rows_for_reference = [collect('Latency-only', baseline_pc, base, -1, -1, -1, reference_kg)]
    oracle_pc = PolicyConfig(name='Oracle', kind='oracle', **_eams_kwargs(base))
    rows_for_reference.append(collect('Oracle', oracle_pc, base, -1, -1, -1, reference_kg))
    results.extend(rows_for_reference)

    # noise is indexed by the time the real carbon value originated, not the
    # time it finally arrives. Each seed reuses the same innovations for every lag.
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        innovations = rng.normal(size=full.carbon_true.shape)
        for lag in LAGS:
            source_times = np.arange(warmup, full.T) - lag
            assert np.all(source_times >= 0), 'Would read an unavailable pre-start observation'
            for noise in NOISES:
                sc = window(full, warmup)
                observations = full.carbon_true[source_times] * (1 + noise * innovations[source_times])
                sc.carbon_obs = np.clip(observations, 0, None)
                assert np.array_equal(sc.carbon_true, base.carbon_true)
                assert np.array_equal(sc.demand_rps, base.demand_rps)
                for penalty in PENALTIES:
                    kw = _eams_kwargs(sc)
                    kw['switch_penalty'] = penalty
                    label = f'EAMS {penalty:.2f}'
                    pc = PolicyConfig(name=label, kind='eams', **kw)
                    row = collect(label, pc, sc, lag, noise, seed, reference_kg)
                    results.append(row)
                print(f'seed={seed:2d} lag={lag}h noise={noise:4.0%} complete', flush=True)

    df = pd.DataFrame(results)
    df.to_csv(out / 'raw.csv', index=False)
    metric_cols = ['carbon_reduction_pct','carbon_kg','route_changes', 'churn_pct',
                   'p95_mean_ms','slo_viol_cell_pct','slo_viol_any_epoch_pct',
                   'slo_viol_req_pct','fallbacks','budget_relaxed']
    valid = df[(df['status']=='feasible') & df['lag_hours'].isin(LAGS)]
    summary = valid.groupby(['policy','lag_hours','noise_rel'], as_index=False).agg(
        runs=('seed', 'count'),
        **{f'{m}_mean': (m, 'mean') for m in metric_cols},
    )
    ci = valid.groupby(['policy','lag_hours','noise_rel'])['carbon_reduction_pct'].apply(ci_half_width).rename('carbon_reduction_ci95_halfwidth').reset_index()
    summary = summary.merge(ci, on=['policy','lag_hours','noise_rel'])
    summary.to_csv(out / 'summary.csv', index=False)
    reference = pd.DataFrame(rows_for_reference)
    reference.to_csv(out / 'reference.csv', index=False)
    (out / 'design.json').write_text(json.dumps(dict(
        config=args.config, days=args.days, warmup_excluded_hours=warmup,
        evaluated_epochs=base.T, lags_hours=LAGS, noise_rel=NOISES,
        random_seeds=SEEDS, penalties=PENALTIES,
        noise_definition='IID Gaussian multiplicative error indexed by source hour; same innovations reused across lag choices',
        observation_definition='carbon_true[t - lag] * (1 + noise * Z[t - lag]) clipped at zero',
        true_carbon_fixed=True, demand_fixed=True, estimator='configured EMA',
        caveat='lag=0 observes current-epoch true signal: idealized instantaneous signal, not a realistic forecast; controller restarts after a 6h unscored warmup',
    ), indent=2))
    print('\n== Carbon lag / noise results (mean over three noise seeds) ==')
    print(summary[['policy','lag_hours','noise_rel','runs','carbon_reduction_pct_mean',
                   'carbon_reduction_ci95_halfwidth','route_changes_mean',
                   'slo_viol_cell_pct_mean','slo_viol_req_pct_mean']].round(3).to_string(index=False))
    print('\nReference (same scored epochs):')
    print(reference[['policy','carbon_kg','carbon_reduction_pct','slo_viol_cell_pct']].round(3).to_string(index=False))
    print('\nSaved:', out)
    if full.carbon_source == 'demo':
        print('WARNING: synthetic demo carbon: use only for smoke tests, not publication')

if __name__ == '__main__':
    main()
