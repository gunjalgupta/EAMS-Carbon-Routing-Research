#!/usr/bin/env python3
"""EAMS utilization-headroom sensitivity: same demand/carbon, variable rho_max.

Run from repository root:
 PYTHONPATH=. python3 scripts/utilization_headroom.py --days 7
No optimizer or config files are modified.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eams.cli import _eams_kwargs
from eams.policies import PolicyConfig, build_static, InfeasibleRoutingError
from eams.scenario import load_scenario
from eams.simulate import run_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/real_carboncast_constrained.yaml')
    parser.add_argument('--days', type=int, default=7)
    parser.add_argument('--rho', type=float, nargs='+', default=[0.6, 0.7, 0.8, 0.9])
    parser.add_argument('--out', default='results/utilization_headroom')
    args = parser.parse_args()
    if args.days < 1 or any(not np.isfinite(v) or not 0 < v < 1 for v in args.rho):
        parser.error('days must be positive, and all rho values must be strictly between 0 and 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    reference = None

    for rho in args.rho:
        sc = load_scenario(args.config, {'days': args.days, 'rho_max': float(rho)})
        # Ensures that only utilization headroom varies; no regenerated demand or carbon data.
        if reference is None:
            reference = (sc.demand_rps.copy(), sc.carbon_true.copy(), sc.carbon_obs.copy())
        elif not all(np.array_equal(a, b) for a, b in zip(reference, (
                sc.demand_rps, sc.carbon_true, sc.carbon_obs))):
            raise RuntimeError('Input demand or carbon changed across rho settings')
        st = build_static(sc)
        no_eligible_pairs = int(st.no_eligible.sum())
        eligible_routes = int(st.eligible.sum())
        settings = _eams_kwargs(sc)
        pcs = [
            PolicyConfig('Latency-only', 'latency_only'),
            PolicyConfig('Static-best', 'static_best', cost_budget_mult=settings.get('cost_budget_mult', 1.15)),
            PolicyConfig('EAMS 0.50', 'eams', **{**settings, 'switch_penalty': 0.50}),
            PolicyConfig('EAMS 0.20', 'eams', **{**settings, 'switch_penalty': 0.20}),
            PolicyConfig('Oracle', 'oracle', cost_budget_mult=settings.get('cost_budget_mult', 1.15)),
        ]
        baseline_kg = np.nan
        for pc in pcs:
            row = {'rho_max': float(rho), 'policy': pc.name,
                   'eligible_routes': eligible_routes, 'no_eligible_pairs': no_eligible_pairs,
                   'status': 'infeasible', 'reason': ''}
            try:
                summary, _, _ = run_policy(pc, sc, st)
                row.update(summary)
                row['status'] = 'feasible'
                if pc.name == 'Latency-only':
                    baseline_kg = float(summary['carbon_kg'])
            except InfeasibleRoutingError as exc:
                row['reason'] = str(exc)
            except (ValueError, RuntimeError) as exc:
                # Some LP implementations raise RuntimeError for infeasible horizon-wide static solutions.
                row['reason'] = f'{type(exc).__name__}: {exc}'
            results.append(row)
            status = row['status']
            print(f'rho={rho:.2f} {pc.name:13} {status:10} '
                  f'carbon_kg={row.get("carbon_kg", float("nan")):.3f} '
                  f'cell_viol={row.get("slo_viol_cell_pct", float("nan")):.3f}%')
        # Compute reduction only within matching rho; a different rho may change the latency baseline.
        for row in results:
            if row['rho_max'] == float(rho) and row['status'] == 'feasible':
                row['carbon_reduction_pct'] = (100 * (1 - row['carbon_kg'] / baseline_kg)
                                                if np.isfinite(baseline_kg) and baseline_kg > 0 else np.nan)

    df = pd.DataFrame(results)
    df.to_csv(out / 'results.csv', index=False)
    (out / 'design.json').write_text(json.dumps({
        'config': args.config, 'days': args.days, 'rho_values': args.rho,
        'controlled_inputs': ['demand_rps', 'carbon_true', 'carbon_obs'],
        'rho_affects': ['capacity headroom', 'conservative SLO eligibility'],
        'baseline': 'Latency-only recomputed independently at each rho',
        'note': 'Model-based constraints, not production latency guarantees'
    }, indent=2))

    cols = ['rho_max', 'policy', 'status', 'eligible_routes', 'no_eligible_pairs',
            'carbon_reduction_pct', 'p95_mean_ms', 'slo_viol_cell_pct',
            'slo_viol_any_epoch_pct', 'slo_viol_req_pct', 'route_changes', 'fallbacks']
    print('\n== UTILIZATION HEADROOM RESULTS ==')
    print(df.reindex(columns=cols).round(3).to_string(index=False))
    print(f'\nSaved: {out / "results.csv"}')


if __name__ == '__main__':
    main()
