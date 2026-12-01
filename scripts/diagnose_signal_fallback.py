#!/usr/bin/env python3
"""Diagnose carbon costs during/after carbon-signal fallback.

Run from repository root:
  PYTHONPATH=. python3 scripts/diagnose_signal_fallback.py

Does not modify optimizer or scenario. A recovery 'reset' is a COUNTERFACTUAL
which removes the previous-route switching cost for one epoch only, not a
recommended production behavior.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from eams.cli import _eams_kwargs
from eams.scenario import load_scenario
from eams.policies import Policy, PolicyConfig, build_static, feasible, latency_plan
from eams import simulate

# Locate existing missing-signal experiment, without requiring it to be a package.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from missing_signal_recovery import masked_scenario


def replay(sc, penalty, begin, length, mode):
    st = build_static(sc)
    kw = _eams_kwargs(sc)
    kw['switch_penalty'] = penalty
    pc = PolicyConfig(name=f'diag-{mode}', kind='eams', **kw)

    class DiagnosticPolicy(Policy):
        def decide(self, t, lam, x_prev):
            if mode != 'baseline' and begin <= t < begin + length:
                candidate = latency_plan(lam, self.sc, self.st)
                if not feasible(candidate, lam, self.sc, self.st, None):
                    raise RuntimeError(f'Infeasible fallback at epoch {t}')
                return candidate, dict(solver='signal_fallback', solve_ms=0.0,
                                       fallback=False, held=False, budget_relaxed=False)
            if mode == 'reset_once' and t == begin + length:
                # Controlled diagnostic: ignore x_prev once, retaining the same
                # CarbonEstimator and LP-trigger history in this controller.
                return super().decide(t, lam, None)
            return super().decide(t, lam, x_prev)

    if mode == 'baseline':
        return simulate.run_policy(pc, sc, st)

    original_class = simulate.Policy
    try:
        simulate.Policy = DiagnosticPolicy
        return simulate.run_policy(pc, sc, st)
    finally:
        simulate.Policy = original_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/real_carboncast_constrained.yaml')
    ap.add_argument('--days', type=int, default=7)
    ap.add_argument('--penalty', type=float, default=0.5)
    ap.add_argument('--start-hours', nargs='+', type=int, default=[24,72,120])
    ap.add_argument('--gap-hours', nargs='+', type=int, default=[1,3,6])
    ap.add_argument('--out', default='results/missing_signal_diagnostic')
    args = ap.parse_args()
    sc = load_scenario(args.config, {'days': args.days})
    per_hour = int(round(60 / sc.epoch_minutes))
    base_summary, base_epochs, _ = replay(sc, args.penalty, -1, 0, 'baseline')
    records = []
    traces = []

    for start_h in args.start_hours:
        for gap_h in args.gap_hours:
            begin, length = start_h*per_hour, gap_h*per_hour
            if begin <= 0 or begin + length >= sc.T:
                raise ValueError(f'Invalid window: {start_h}h + {gap_h}h')
            impaired = masked_scenario(sc, begin, length)
            for mode in ('baseline', 'last_known', 'carry', 'reset_once'):
                # last_known uses EAMS on the imputed observations.
                if mode == 'baseline':
                    df = base_epochs
                elif mode == 'last_known':
                    _, df, _ = replay(impaired, args.penalty, begin, length, 'baseline')
                else:
                    _, df, _ = replay(impaired, args.penalty, begin, length, mode)

                # Use identical time windows and baseline carbon per comparison.
                for segment, ids in (
                    ('pre', slice(0, begin)),
                    ('gap', slice(begin, begin+length)),
                    ('post', slice(begin+length, sc.T)),
                    ('all', slice(0, sc.T)),
                ):
                    actual = float(df.iloc[ids]['carbon_g'].sum())
                    reference = float(base_epochs.iloc[ids]['carbon_g'].sum())
                    records.append({
                        'start_hour': start_h, 'gap_hours': gap_h, 'penalty': args.penalty,
                        'mode': mode, 'segment': segment,
                        'carbon_kg': actual/1000,
                        'extra_carbon_kg': (actual-reference)/1000,
                        'extra_pct_vs_full_week': 100*(actual-reference)/base_epochs['carbon_g'].sum(),
                        'extra_pct_vs_segment': 100*(actual/reference-1) if reference else np.nan,
                    })
                if mode in ('carry', 'reset_once'):
                    # Local trace around restoration; contains regional traffic shares.
                    region_columns = [col for col in df if col.startswith('share_')]
                    for t in range(max(0,begin-1), min(sc.T,begin+length+5)):
                        row = df.iloc[t]
                        traces.append(dict(start_hour=start_h, gap_hours=gap_h,
                                           mode=mode, epoch=t,
                                           phase='gap' if begin<=t<begin+length else ('post' if t>=begin+length else 'pre'),
                                           carbon_g=float(row['carbon_g']),
                                           baseline_carbon_g=float(base_epochs.iloc[t]['carbon_g']),
                                           solver=str(row['solver']), churn=float(row['churn']),
                                           held=bool(row['held']),
                                           **{c:float(row[c]) for c in region_columns}))
            print(f'Finished start={start_h}h gap={gap_h}h', flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_df = pd.DataFrame(records)
    all_df.to_csv(out/'segment_comparison.csv', index=False)
    pd.DataFrame(traces).to_csv(out/'recovery_trace.csv', index=False)
    summary = (all_df[all_df.segment.isin(['gap','post','all'])]
               .pivot_table(index=['start_hour','gap_hours','segment'],
                            columns='mode', values='extra_pct_vs_full_week', aggfunc='first')
               .reset_index())
    print('\nEXTRA EMISSIONS (% of no-gap full-week carbon):')
    print(summary.round(3).to_string(index=False))
    print('\nWritten:', out/'segment_comparison.csv', 'and', out/'recovery_trace.csv')
    print('Interpretation: carry vs reset_once isolates the influence of the prior routing plan at recovery;')
    print('reset_once does NOT model switching-free production operations or a valid controller modification.')


if __name__ == '__main__':
    main()
