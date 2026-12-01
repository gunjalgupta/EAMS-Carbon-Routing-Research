#!/usr/bin/env python3
"""CLOSER reviewer Task 7: SLO headroom and utilization eligibility audit.

This is a read-only experiment driver: it imports the simulator and changes
neither optimizer code nor YAML configuration. Default: same fixed 7-day
CarbonCast/synthetic demand across rho_max=0.6,0.7,0.8,0.9.

WARNING: Reported latency is from the analytical M/M/c+RTT model, not
independent end-to-end service measurements. Eligibility is constructed from
predicted p95 at rho_max, NOT from a deployment measurement.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from eams import simulate
from eams.cli import _eams_kwargs
from eams.latency import region_queue_state, mixture_quantile
from eams.policies import Policy, PolicyConfig, InfeasibleRoutingError, build_static
from eams.scenario import load_scenario


def policies(sc):
    opts = _eams_kwargs(sc)
    return [
        PolicyConfig('Latency-only', 'latency_only'),
        PolicyConfig('Static-best', 'static_best', cost_budget_mult=opts.get('cost_budget_mult', 1.15)),
        PolicyConfig('EAMS 0.50', 'eams', **{**opts, 'switch_penalty': 0.50}),
        PolicyConfig('EAMS 0.20', 'eams', **{**opts, 'switch_penalty': 0.20}),
        PolicyConfig('Oracle', 'oracle', cost_budget_mult=opts.get('cost_budget_mult', 1.15)),
    ]


def measure_policy(pc, sc, st):
    """Use unmodified run_policy for canonical metrics; capture its plans for headroom."""
    records = []
    original = simulate.Policy

    class Instrumented(Policy):
        def decide(self, t, lam, x_prev):
            x, info = super().decide(t, lam, x_prev)
            x = np.asarray(x, dtype=float)
            w = np.einsum('usr,us,s->r', x, lam, sc.cpu_ms)
            rate = np.einsum('usr,us->r', x, lam)
            c, theta, overloaded = region_queue_state(w, rate, sc.cores)
            rtt = np.broadcast_to(sc.rtt_ms[:, None, :], x.shape)
            nu = np.broadcast_to((1 / sc.cpu_ms)[None, :, None], x.shape)
            cb = np.broadcast_to(c[None, None, :], x.shape)
            th = np.broadcast_to(theta[None, None, :], x.shape)
            ov = np.broadcast_to(overloaded[None, None, :], x.shape)
            p95 = mixture_quantile(0.95, x, rtt, cb, th, nu, ov)
            margins = sc.slo_ms[None, :] - p95
            # Every cell is counted unweighted (matches slo_viol_cell_pct).
            # A request-weighted view is reported separately.
            weights = lam * sc.epoch_seconds
            records.append({
                'epoch': int(t),
                'min_headroom_ms': float(margins.min()),
                'median_headroom_ms': float(np.median(margins)),
                'mean_headroom_ms': float(margins.mean()),
                'min_headroom_pct_of_slo': float((100*margins/sc.slo_ms[None, :]).min()),
                'request_weighted_headroom_ms': float((margins*weights).sum()/max(weights.sum(),1e-12)),
                'cells_below_5ms_headroom': int((margins < 5.0).sum()),
                'cells_below_10ms_headroom': int((margins < 10.0).sum()),
                'cells': int(margins.size),
                'requests': float(weights.sum()),
                'max_region_util_pct': float((100*w/sc.capacity_cpu_ms_per_s).max()),
                'max_capacity_fraction': float((w/st.cap_work).max()),
            })
            return x, info

    try:
        simulate.Policy = Instrumented
        summary, trace, _ = simulate.run_policy(pc, sc, st)
    finally:
        simulate.Policy = original
    epoch = pd.DataFrame(records)
    assert len(epoch) == sc.T, 'Incomplete policy instrumentation'
    summary.update({
        'min_headroom_ms': float(epoch.min_headroom_ms.min()),
        'p05_epoch_min_headroom_ms': float(epoch.min_headroom_ms.quantile(0.05)),
        'median_epoch_min_headroom_ms': float(epoch.min_headroom_ms.median()),
        'mean_epoch_min_headroom_ms': float(epoch.min_headroom_ms.mean()),
        'request_weighted_headroom_ms': float(np.average(epoch.request_weighted_headroom_ms, weights=epoch.requests)),
        'pct_cells_with_lt5ms_headroom': float(100*epoch.cells_below_5ms_headroom.sum()/epoch.cells.sum()),
        'pct_cells_with_lt10ms_headroom': float(100*epoch.cells_below_10ms_headroom.sum()/epoch.cells.sum()),
        'max_model_util_pct': float(epoch.max_region_util_pct.max()),
        'max_capacity_fraction': float(epoch.max_capacity_fraction.max()),
    })
    return summary, epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/real_carboncast_constrained.yaml')
    parser.add_argument('--days', type=int, default=7)
    parser.add_argument('--rho', nargs='+', type=float, default=[0.6, 0.7, 0.8, 0.9])
    parser.add_argument('--out', default='results/reviewer_safety_headroom')
    parser.add_argument('--allow-demo', action='store_true', help='Smoke testing only: synthetic demo carbon; not paper evidence')
    args = parser.parse_args()
    if args.days < 1 or len(args.rho) == 0 or any(not (0 < r < 1) for r in args.rho):
        parser.error('Provide positive --days and rho values strictly between 0 and 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries, eligibility, by_cell, epochs = [], [], [], []
    reference = None
    for rho in args.rho:
        sc = load_scenario(args.config, {'days': args.days, 'rho_max': float(rho)})
        if sc.carbon_source == 'demo' and not args.allow_demo:
            parser.error('Demo carbon data are not valid paper evidence (use --allow-demo only for smoke tests)')
        current = (sc.demand_rps, sc.carbon_true, sc.carbon_obs)
        if reference is None:
            reference = tuple(a.copy() for a in current)
        elif not all(np.array_equal(a,b) for a,b in zip(current, reference)):
            raise RuntimeError('Workload/carbon changed when rho changed: cannot make paired comparison')
        st = build_static(sc)
        eligibility.append({
            'rho_max': rho, 'capacity_cpu_ms_s_total': float(st.cap_work.sum()),
            'eligible_routes': int(st.eligible.sum()),
            'total_routes': int(st.eligible.size),
            'eligible_pct': float(100*st.eligible.mean()),
            'user_service_pairs_without_region': int(st.no_eligible.sum()),
            'min_eligible_route_headroom_ms': float((sc.slo_ms[None,:,None]-st.predicted_p95)[st.eligible].min()) if st.eligible.any() else np.nan,
            'max_eligible_route_predicted_p95_ms': float(st.predicted_p95[st.eligible].max()) if st.eligible.any() else np.nan,
        })
        for ui, user in enumerate(sc.users):
            for si, svc in enumerate(sc.services):
                by_cell.append({'rho_max': rho, 'user':user.id,'service':svc.id,
                                'slo_ms':float(sc.slo_ms[si]),
                                'eligible_regions': int(st.eligible[ui,si].sum()),
                                'eligible_ids': ','.join(reg.id for ri,reg in enumerate(sc.regions) if st.eligible[ui,si,ri])})
        print(f'\nrho={rho:.2f}: eligible {int(st.eligible.sum())}/{st.eligible.size}; '
              f'no eligible pair {int(st.no_eligible.sum())}')
        for pc in policies(sc):
            row = {'rho_max':float(rho),'policy':pc.name,'status':'feasible','reason':''}
            try:
                stats, ep = measure_policy(pc, sc, st)
                row.update(stats)
                ep['rho_max'] = float(rho)
                ep['policy'] = pc.name
                epochs.append(ep)
                if stats['slo_viol_cell_pct'] > 0:
                    print('WARNING: model cell SLO violation observed; inspect this row')
            except (InfeasibleRoutingError, ValueError, RuntimeError) as ex:
                row.update(status='infeasible', reason=f'{type(ex).__name__}: {ex}')
            summaries.append(row)
            print(f"  {pc.name:13} {row['status']:10} "
                  f"minimum headroom={row.get('min_headroom_ms',np.nan):.2f}ms "
                  f"near-SLO cells={row.get('pct_cells_with_lt10ms_headroom',np.nan):.2f}%")
    df = pd.DataFrame(summaries)
    for rho in args.rho:
        subset = df.loc[(df.rho_max == rho)&(df.status == 'feasible')]
        ref = subset.loc[subset.policy == 'Latency-only', 'carbon_kg']
        if len(ref):
            df.loc[subset.index, 'carbon_reduction_pct'] = 100*(1-subset.carbon_kg/float(ref.iloc[0]))
    e = pd.DataFrame(eligibility)
    df.to_csv(out/'policy_headroom.csv',index=False)
    e.to_csv(out/'eligibility_by_rho.csv',index=False)
    pd.DataFrame(by_cell).to_csv(out/'eligibility_by_user_service.csv',index=False)
    if epochs:
        pd.concat(epochs, ignore_index=True).to_csv(out/'epoch_headroom.csv',index=False)
    try:
        commit = subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip()
    except Exception:
        commit = ''
    (out/'manifest.json').write_text(json.dumps({
        'config':args.config,'days':args.days,'rho_values':args.rho,
        'git_commit':commit,'source':sc.carbon_source,
        'model':'analytical RTT + M/M/c; no independent latency measurement',
        'input_pairing':'all rho_max settings use identical demand_rps, carbon_true, carbon_obs',
        'interpretation':'A larger rho enlarges the capacity bound but can shrink eligibility as predicted p95 rises at rho',
        'headroom_definition':'service SLO in ms minus modeled p95 for each epoch/user/service',
        'near_slo_definition':'fraction of epoch/user/service cells with less than 5 or 10 ms headroom',
    },indent=2))
    print('\n=== ELIGIBILITY ===')
    print(e.round(3).to_string(index=False))
    print('\n=== MODEL LATENCY HEADROOM ===')
    cols = ['rho_max','policy','status','carbon_reduction_pct','min_headroom_ms',
            'p05_epoch_min_headroom_ms','request_weighted_headroom_ms',
            'pct_cells_with_lt10ms_headroom','max_model_util_pct','slo_viol_cell_pct','slo_viol_req_pct']
    print(df.reindex(columns=cols).round(3).to_string(index=False))
    print('\nSaved under:',out)


if __name__ == '__main__':
    main()
