#!/usr/bin/env python3
"""EAMS CLOSER reviewer Task 4: paired controller ablation and matched-change comparison.

Read-only with respect to simulator source. Runs in an isolated results folder.
Use historical CarbonCast for publication; demo carbon is rejected by default.
"""
from __future__ import annotations
import argparse
import json
import subprocess
from dataclasses import replace
from pathlib import Path
import pandas as pd
from eams.scenario import load_scenario
from eams.policies import PolicyConfig, InfeasibleRoutingError, build_static
from eams.simulate import run_policy

DEFAULT_PENALTIES = '0,0.02,0.05,0.1,0.2,0.35,0.5,0.75,1,1.5,2'

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', default='configs/real_carboncast_constrained.yaml')
    ap.add_argument('--days', type=float, default=7)
    ap.add_argument('--start', help='ISO-8601 evaluation start; must be covered by carbon CSV')
    ap.add_argument('--output', default='results/reviewer_ablation')
    ap.add_argument('--penalties', default=DEFAULT_PENALTIES)
    ap.add_argument('--allow-demo', action='store_true', help='SMOKE TEST ONLY; synthetic carbon cannot support research claims')
    args = ap.parse_args()
    penalties = [float(v) for v in args.penalties.split(',')]
    if any(p < 0 for p in penalties):
        ap.error('penalties must be nonnegative')
    override = {'days': args.days}
    if args.start:
        override['start'] = args.start
    sc = load_scenario(args.config, override)
    if sc.carbon_source == 'demo' and not args.allow_demo:
        ap.error('Synthetic demo carbon is unsuitable for research: specify historical CarbonCast config')
    st = build_static(sc)
    policy_settings = dict(sc.meta['cfg'].get('policy', {}))
    if 'weights' in policy_settings:
        policy_settings['weights'] = tuple(policy_settings['weights'])
    base = PolicyConfig(name='EAMS', kind='eams', **policy_settings)

    cases = [
        ('Latency-only', PolicyConfig('Latency-only', 'latency_only')),
        ('EAMS 0.50', replace(base, name='EAMS 0.50', switch_penalty=0.5)),
        ('EAMS 0.20', replace(base, name='EAMS 0.20', switch_penalty=0.2)),
        ('No EMA (last observed)', replace(base, name='No EMA (last observed)', switch_penalty=0.2, estimator='last')),
        ('No hysteresis', replace(base, name='No hysteresis', switch_penalty=0.2, hysteresis_rel=0.0)),
        ('No switching penalty', replace(base, name='No switching penalty', switch_penalty=0.0)),
        ('LP every epoch', replace(base, name='LP every epoch', switch_penalty=0.2, kind='eams_lp')),
        ('No cost budget', replace(base, name='No cost budget', switch_penalty=0.2, cost_budget_mult=None)),
    ]
    # Matched baseline: one LP each epoch, last available observed carbon, no EMA,
    # no hysteresis, and no trigger logic; same eligible routes/capacity/cost budget.
    # This isolates whether more than a switching penalty is useful.
    for p in penalties:
        cases.append((f'Simple LP penalty={p:g}', replace(base, name=f'Simple LP penalty={p:g}',
                      kind='eams_lp', estimator='last', hysteresis_rel=0.0,
                      switch_penalty=p)))
    # EAMS penalty sweep: needed to assess Pareto dominance / not just cherry pick.
    for p in penalties:
        if p in (0.2, 0.5):
            continue
        cases.append((f'EAMS sweep penalty={p:g}', replace(base,
                      name=f'EAMS sweep penalty={p:g}', switch_penalty=p)))

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (name, pc) in enumerate(cases, 1):
        print(f'[{index}/{len(cases)}] {name}', flush=True)
        try:
            result, _, _ = run_policy(pc, sc, st)
            rows.append({'policy': name, 'status': 'feasible', 'reason': '',
                         'kind': pc.kind, 'penalty': pc.switch_penalty,
                         'estimator': pc.estimator, 'hysteresis': pc.hysteresis_rel,
                         'cost_budget_mult': pc.cost_budget_mult,
                         'lp_every': pc.lp_every,
                         **result})
        except (InfeasibleRoutingError, RuntimeError) as exc:
            rows.append({'policy': name, 'status': 'infeasible', 'reason': str(exc),
                         'kind': pc.kind, 'penalty': pc.switch_penalty,
                         'estimator': pc.estimator, 'hysteresis': pc.hysteresis_rel,
                         'cost_budget_mult': pc.cost_budget_mult,
                         'lp_every': pc.lp_every})
            print(f'  INFEASIBLE: {exc}', flush=True)
    df = pd.DataFrame(rows)
    baseline = df.loc[(df.policy == 'Latency-only') & (df.status == 'feasible')]
    if baseline.empty:
        raise RuntimeError('Latency-only baseline infeasible; cannot normalize carbon savings')
    b_kg = float(baseline.iloc[0]['carbon_kg'])
    df['carbon_reduction_pct'] = 100 * (1 - df['carbon_kg'] / b_kg)
    df.to_csv(out / 'all_results.csv', index=False)

    # Select nearest-switching-budget baseline *after* the sweep (descriptive
    # post-hoc matching, not fair out-of-sample tuning). Also retain the full sweep.
    reference_names = ['EAMS 0.20', 'EAMS 0.50']
    simple = df[(df.policy.str.startswith('Simple LP penalty=')) & (df.status == 'feasible')]
    matches = []
    for ref_name in reference_names:
        ref = df[(df.policy == ref_name) & (df.status == 'feasible')]
        if ref.empty or simple.empty:
            continue
        ref = ref.iloc[0]
        # primary distance = route-change count; secondary distance = churn
        candidates = simple.copy()
        candidates['_change_diff'] = (candidates.route_changes - ref.route_changes).abs()
        candidates['_churn_diff'] = (candidates.churn_pct - ref.churn_pct).abs()
        cand = candidates.sort_values(['_change_diff', '_churn_diff']).iloc[0]
        matches.append({
            'eams': ref_name, 'eams_reduction_pct': float(ref.carbon_reduction_pct),
            'eams_changes': int(ref.route_changes), 'eams_churn_pct': float(ref.churn_pct),
            'matched_simple': cand.policy, 'simple_penalty': float(cand.penalty),
            'simple_reduction_pct': float(cand.carbon_reduction_pct),
            'simple_changes': int(cand.route_changes), 'simple_churn_pct': float(cand.churn_pct),
            'change_gap': abs(int(cand.route_changes) - int(ref.route_changes)),
            'carbon_difference_pp_eams_minus_simple': float(ref.carbon_reduction_pct - cand.carbon_reduction_pct),
        })
    md = pd.DataFrame(matches)
    md.to_csv(out / 'nearest_change_matches.csv', index=False)
    cols = ['policy', 'status', 'carbon_reduction_pct', 'carbon_kg', 'route_changes', 'churn_pct',
            'slo_viol_cell_pct', 'slo_viol_req_pct', 'budget_relaxed', 'fallbacks', 'lp_runs']
    print('\n== ALL RESULTS ==')
    print(df[[x for x in cols if x in df]].round(3).to_string(index=False))
    print('\n== NEAREST ROUTE-CHANGE MATCHES (DESCRIPTIVE, POST-HOC) ==')
    print(md.round(3).to_string(index=False) if not md.empty else 'No feasible matches')
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:
        commit = 'unknown'
    (out / 'run_manifest.json').write_text(json.dumps({
        'config': str(Path(args.config).resolve()), 'start': str(sc.index[0]), 'days': args.days,
        'epochs': sc.T, 'carbon_source': sc.carbon_source, 'git_commit': commit,
        'penalties': penalties, 'notes': [
          'All policies evaluated against same in-memory scenario and model.',
          'Simple LP uses last observed (possibly lagged) carbon, no EMA or hysteresis, LP each epoch.',
          'Simple LP maintains same cost budget policy as EAMS, possibly relaxable under infeasibility.',
          'Nearest switching match is post-hoc and does not impose an exact change budget.',
          '7-day data are diagnostic. Run held-out windows/seeds before publication conclusions.',
        ]}, indent=2))
    print(f'\nSaved {out / "all_results.csv"}, {out / "nearest_change_matches.csv"}, run_manifest.json')

if __name__ == '__main__':
    main()
