#!/usr/bin/env python3
"""Energy-assumption sensitivity for EAMS (no optimizer/source modifications).

Run from EAMS-Carbon-Routing root:
  PYTHONPATH=. python3 scripts/energy_intensity_sensitivity.py --days 7

Change *only* modeled energy per request or region PUE; hold CPU service
requirements, demand, SLOs, prices, network and true/observed carbon fixed.
The region-PUE contrasts are hypothetical, not measurements.
"""
import argparse
import json
from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from eams.cli import _eams_kwargs
from eams.policies import InfeasibleRoutingError, PolicyConfig, build_static
from eams.scenario import load_scenario
from eams.simulate import run_policy


def cases(base):
    """Yield (label, scenario, descriptive assumption) with independent arrays."""
    yield 'baseline_8W', base, '8 W/busy core; baseline PUE=1.15'
    for watts in (4, 16):
        sc = copy(base)
        sc.energy_kwh_per_req = base.energy_kwh_per_req * (watts / 8.0)
        yield f'uniform_{watts}W', sc, f'Uniform {watts} W/busy core, proportional model'

    ids = [s.id for s in base.services]
    for name in ('search', 'checkout'):
        if name not in ids:
            continue
        k = ids.index(name)
        for factor in (0.5, 2.0):
            sc = copy(base)
            sc.energy_kwh_per_req = base.energy_kwh_per_req.copy()
            sc.energy_kwh_per_req[k] *= factor
            yield (f'{name}_energy_{factor:g}x', sc,
                   f'{name} energy per request multiplied by {factor:g}; CPU latency unchanged')

    # Heterogeneous facility overhead: different PUE in two regions.
    # Not region-specific core watts; that is unsupported by current model.
    region_ids = {r.id for r in base.regions}
    if {'oregon', 'stockholm'} <= region_ids:
        for pue in (1.05, 1.35):
            sc = copy(base)
            sc.regions = [replace(r, pue=pue) if r.id in ('oregon', 'stockholm')
                          else replace(r) for r in base.regions]
            yield (f'clean_region_pue_{pue:.2f}', sc,
                   f'Oregon and Stockholm assumed PUE={pue:.2f}; others unchanged')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/real_carboncast_constrained.yaml')
    parser.add_argument('--days', type=int, default=7)
    parser.add_argument('--output', default='results/energy_intensity_sensitivity')
    args = parser.parse_args()
    if args.days < 1:
        parser.error('--days must be >= 1')
    base = load_scenario(args.config, {'days': args.days})
    if base.carbon_source == 'demo':
        raise RuntimeError('Synthetic demo carbon is not suitable for paper results')
    kwargs = _eams_kwargs(base)
    pcs = [
        PolicyConfig('Latency-only', 'latency_only'),
        PolicyConfig('Static-best', 'static_best',
                     cost_budget_mult=kwargs.get('cost_budget_mult', 1.15)),
        PolicyConfig('EAMS 0.50', 'eams', **dict(kwargs, switch_penalty=0.5)),
        PolicyConfig('EAMS 0.20', 'eams', **dict(kwargs, switch_penalty=0.2)),
        PolicyConfig('Oracle', 'oracle',
                     cost_budget_mult=kwargs.get('cost_budget_mult', 1.15)),
    ]
    rows = []
    for label, sc, description in cases(base):
        assert sc.T == base.T
        assert np.array_equal(sc.demand_rps, base.demand_rps)
        assert np.array_equal(sc.carbon_true, base.carbon_true)
        assert np.array_equal(sc.carbon_obs, base.carbon_obs)
        assert np.array_equal(sc.cpu_ms, base.cpu_ms)
        assert np.array_equal(sc.rtt_ms, base.rtt_ms)
        st = build_static(sc)
        baseline = None
        for pc in pcs:
            row = {'scenario': label, 'description': description, 'days': args.days,
                   'policy': pc.name}
            try:
                s, _, _ = run_policy(pc, sc, st)
                row.update(s)
                row['status'] = 'feasible'
                if pc.name == 'Latency-only':
                    baseline = s['carbon_kg']
                row['carbon_reduction_pct'] = (
                    100 * (1 - s['carbon_kg'] / baseline) if baseline and baseline > 0
                    else np.nan)
            except InfeasibleRoutingError as exc:
                row.update(status='infeasible', reason=str(exc), carbon_reduction_pct=np.nan)
            rows.append(row)
            print(f'{label:26s} {pc.name:13s} {row["status"]:10s} '
                  f'saving={row["carbon_reduction_pct"]:.3f}% '
                  f'changes={row.get("route_changes", "NA")}, '
                  f'SLO cells={row.get("slo_viol_cell_pct", "NA")}', flush=True)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'results.csv', index=False)
    fields = ['scenario', 'policy', 'status', 'carbon_kg', 'carbon_reduction_pct',
              'route_changes', 'slo_viol_cell_pct', 'slo_viol_req_pct', 'fallbacks']
    print('\n=== COMPACT RESULTS ===')
    print(df.reindex(columns=fields).round(3).to_string(index=False))
    (out / 'design.json').write_text(json.dumps({
        'config': args.config, 'days': args.days,
        'principle': 'Paired scenarios: same demand, carbon, network, CPU and SLO',
        'baseline_watts_per_busy_core': 8.0,
        'uniform_energy_scaling_note': 'Carbon ratios should be unchanged under uniform scaling; absolute emissions should scale',
        'pue_note': 'PUE contrasts are hypothetical; not measured regional power consumption',
        'switch_penalties': [0.2, 0.5]
    }, indent=2))
    print(f'\nSaved {out / "results.csv"}')


if __name__ == '__main__':
    main()
