#!/usr/bin/env python3
"""CLOSER Task 6: paired disruption/recovery trajectories for EAMS and simple LP.

Replays an unchanged historical-carbon/synthetic-demand scenario for each
policy and compares with the same policy under disruptions. No simulator edits.
The simulator's run_policy supplies the *exact* original carbon and SLO metrics.

Disruptions (each run independently, NOT combined):
  signal_last_known: all region carbon observations held at last pre-gap value
  signal_latency_fallback: verified latency plan during missing observations;
      controller estimator is NOT updated during the gap; x_prev becomes fallback
  region_outage: one region is ineligible with zero optimizer capacity during
      outage, then restored. The underlying regional queue model is unchanged;
      this is a routing-control-plane capacity mask, not a physical deployment.

Recovery is measured against each controller's own uninterrupted plan. A route
is recovered when demand-weighted total variation <= threshold for K consecutive
post-restoration epochs. Never-recovered is right-censored. We report signed
carbon *differences*, NOT inherently positive costs; a disruption may lower
emissions. No hindsight signal is given to the policy.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from copy import copy
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eams import simulate
from eams.policies import Policy, PolicyConfig, build_static, feasible, latency_plan
from eams.scenario import load_scenario


POLICY_SPECS = [
    ('EAMS 0.20', 'eams', 0.20),
    ('Simple LP 0.20', 'eams_lp', 0.20),
    ('EAMS 0.50', 'eams', 0.50),
    ('Simple LP 0.50', 'eams_lp', 0.50),
]


def policy_config(sc, name, kind, penalty):
    kw = dict(sc.meta['cfg'].get('policy', {}))
    if 'weights' in kw:
        kw['weights'] = tuple(kw['weights'])
    kw['switch_penalty'] = penalty
    if kind == 'eams_lp':
        kw['estimator'] = 'last'
        kw['hysteresis_rel'] = 0.0
    return PolicyConfig(name=name, kind=kind, **kw)


def hold_last_observations(sc, begin, end):
    clone = copy(sc)
    clone.carbon_obs = sc.carbon_obs.copy()
    last = clone.carbon_obs[begin - 1].copy()
    if not np.isfinite(last).all():
        raise RuntimeError('Pre-gap carbon observation not finite')
    clone.carbon_obs[begin:end] = last[None, :]
    assert np.array_equal(clone.carbon_true, sc.carbon_true)
    assert np.array_equal(clone.demand_rps, sc.demand_rps)
    return clone


def replay(pc, sc, begin, end, mode, region_idx=None):
    """Return summary, per-epoch original trace, and exact x[t,u,s,r] decisions."""
    st = build_static(sc)
    collected = []

    class Recorder(Policy):
        def __init__(self, policy_cfg, scenario, static):
            super().__init__(policy_cfg, scenario, static)
            self.full_st = static

        def decide(self, t, lam, x_prev):
            if mode == 'region_outage':
                # Apply and restore per-epoch mask before any candidate/fallback
                # is computed, without changing static global scenario data.
                if begin <= t < end:
                    eligibility = self.full_st.eligible.copy()
                    eligibility[:, :, region_idx] = False
                    cap = self.full_st.cap_work.copy()
                    cap[region_idx] = 0.0
                    self.st = replace(self.full_st, eligible=eligibility, cap_work=cap)
                else:
                    self.st = self.full_st
            if mode == 'signal_latency_fallback' and begin <= t < end:
                candidate = latency_plan(lam, self.sc, self.st)
                if not feasible(candidate, lam, self.sc, self.st, None):
                    raise RuntimeError('Invalid latency fallback during signal outage')
                info = {'solver': 'signal_fallback', 'solve_ms': 0.0,
                        'fallback': False, 'held': False, 'budget_relaxed': False}
            else:
                candidate, info = super().decide(t, lam, x_prev)
            if not feasible(candidate, lam, self.sc, self.st, None):
                raise RuntimeError(f'Invalid routing plan at epoch {t}')
            if mode == 'region_outage' and begin <= t < end:
                if abs(float(candidate[..., region_idx].sum())) > 1e-8:
                    raise RuntimeError('Traffic assigned to unavailable region')
            collected.append(np.asarray(candidate).copy())
            return candidate, info

    original = simulate.Policy
    try:
        simulate.Policy = Recorder
        summary, trace, _ = simulate.run_policy(pc, sc, st)
    finally:
        simulate.Policy = original
    plans = np.stack(collected)
    if plans.shape[0] != sc.T:
        raise RuntimeError('Recorded route count does not match epoch count')
    return summary, trace, plans


def route_tv_against_reference(actual, ref, demand):
    numer = 0.5 * (np.abs(actual - ref) * demand[..., None]).sum(axis=(1, 2, 3))
    denom = np.maximum(demand.sum(axis=(1, 2)), 1e-12)
    return numer / denom


def time_to_recovery(tv, end, threshold, sustain):
    # First K-consecutive *post*-outage steps close to the counterfactual
    for start in range(end, len(tv) - sustain + 1):
        if np.all(tv[start:start + sustain] <= threshold):
            return int(start - end), False
    return None, True


def write_plot(epochs, mode, begin, end, out, show_post_h):
    import matplotlib.pyplot as plt
    part = epochs.loc[epochs['mode'] == mode]
    if part.empty:
        return
    post_end = min(int(end + show_post_h), int(part.epoch.max()) + 1)
    part = part[(part.epoch >= max(begin - 8, 0)) & (part.epoch < post_end)].copy()
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.5), sharex=True, constrained_layout=True)
    for policy, group in part.groupby('policy', sort=False):
        group = group.sort_values('epoch')
        # Cumulative signed difference starting at disruption begins.
        # A line can go negative: that is a genuine decrease versus no outage.
        axes[0].plot(group.epoch - begin, group.cumulative_delta_kg_since_event,
                     linewidth=1.8, label=policy)
        axes[1].plot(group.epoch - begin, 100 * group.route_tv_vs_baseline,
                     linewidth=1.8, label=policy)
    for ax in axes:
        ax.axvspan(0, end - begin, alpha=0.10, label='_outage')
        ax.axvline(end - begin, linestyle='--', linewidth=1)
        ax.grid(True, alpha=0.20)
    axes[0].set_ylabel('Cumulative emissions difference (kg)')
    axes[1].set_ylabel('Routing distance vs. no outage (%)')
    axes[1].set_xlabel('Hours relative to outage start')
    axes[0].legend(fontsize=8, ncol=2, loc='best')
    axes[0].set_title(mode.replace('_', ' ').capitalize() + ' — comparison with uninterrupted policy')
    fig.savefig(out / f'fig_{mode}.pdf', bbox_inches='tight')
    fig.savefig(out / f'fig_{mode}.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default='configs/real_carboncast_constrained.yaml')
    ap.add_argument('--days', type=float, default=7)
    ap.add_argument('--start-hour', type=int, default=72)
    ap.add_argument('--gap-hours', type=int, default=3)
    ap.add_argument('--region', default='oregon')
    ap.add_argument('--recovery-threshold', type=float, default=0.01,
                    help='Demand-weighted TV distance vs uninterrupted plan; default 0.01')
    ap.add_argument('--sustain-hours', type=int, default=3,
                    help='Consecutive hours close to baseline required for recovery')
    ap.add_argument('--figure-post-hours', type=int, default=48)
    ap.add_argument('--output', default='results/reviewer_recovery')
    ap.add_argument('--allow-demo', action='store_true', help='SMOKE TEST ONLY')
    args = ap.parse_args()
    sc = load_scenario(args.config, {'days': args.days})
    if sc.carbon_source == 'demo' and not args.allow_demo:
        ap.error('Demo carbon cannot be used for publication figures')
    if 60 % sc.epoch_minutes:
        ap.error('Epoch minutes must divide 60 for hour-based disruptions')
    per_hour = 60 // sc.epoch_minutes
    if args.start_hour < 1 or args.gap_hours < 1 or args.sustain_hours < 1:
        ap.error('Outage start/duration/sustain must be positive')
    if not (0 <= args.recovery_threshold <= 1):
        ap.error('Recovery threshold must be between 0 and 1')
    begin, end = args.start_hour * per_hour, (args.start_hour + args.gap_hours) * per_hour
    sustain = args.sustain_hours * per_hour
    if end + sustain >= sc.T:
        ap.error('Need sufficient post-outage horizon for recovery assessment')
    region_names = [r.id for r in sc.regions]
    if args.region not in region_names:
        ap.error(f'Unknown region {args.region!r}; choose one of {region_names}')
    region_idx = region_names.index(args.region)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    altered_sc = hold_last_observations(sc, begin, end)
    modes = ['signal_last_known', 'signal_latency_fallback', 'region_outage']
    rows = []
    timelines = []
    for name, kind, penalty in POLICY_SPECS:
        pc = policy_config(sc, name, kind, penalty)
        print(f'Baseline {name}', flush=True)
        base_summary, base_trace, base_plans = replay(pc, sc, begin, end, 'baseline')
        base_carbon_g = base_trace['carbon_g'].to_numpy()
        for mode in modes:
            scenario = altered_sc if mode.startswith('signal_') else sc
            print(f'  {mode}', flush=True)
            try:
                summary, trace, plans = replay(pc, scenario, begin, end, mode, region_idx)
                actual_carbon = trace['carbon_g'].to_numpy()
                delta_g = actual_carbon - base_carbon_g
                tv = route_tv_against_reference(plans, base_plans, sc.demand_rps)
                # Pre-event outcomes must be identical; prevent accidental
                # comparison against different noise or demand realizations.
                if not np.allclose(delta_g[:begin], 0, rtol=0, atol=1e-6):
                    raise RuntimeError('No-outage and disrupted runs differ before event')
                if not np.allclose(tv[:begin], 0, rtol=0, atol=1e-8):
                    raise RuntimeError('Routing plans differ before event')
                for phase, sl in [('during', slice(begin, end)),
                                  ('post', slice(end, sc.T)),
                                  ('total', slice(0, sc.T))]:
                    actual = float(actual_carbon[sl].sum())
                    reference = float(base_carbon_g[sl].sum())
                    rows.append({
                        'policy': name, 'mode': mode, 'phase': phase, 'status': 'feasible',
                        'carbon_kg': actual / 1000,
                        'baseline_carbon_kg': reference / 1000,
                        'delta_carbon_kg': (actual - reference) / 1000,
                        'delta_pct_vs_phase_baseline': 100 * (actual/reference - 1) if reference > 0 else np.nan,
                        'delta_pct_vs_whole_run_baseline': 100 * (actual-reference)/base_carbon_g.sum(),
                        'change_epochs': int((trace['churn'].to_numpy()[sl] > .01).sum()),
                        'baseline_change_epochs': int((base_trace['churn'].to_numpy()[sl] > .01).sum()),
                        'max_route_tv_vs_baseline_pct': 100 * float(tv[sl].max()),
                        'mean_route_tv_vs_baseline_pct': 100 * float(tv[sl].mean()),
                        'slo_viol_cell_pct': summary['slo_viol_cell_pct'],
                        'overload_epochs': summary['overload_epochs'],
                        'fallbacks': summary['fallbacks'],
                        'budget_relaxed': summary['budget_relaxed'],
                    })
                recovery, censored = time_to_recovery(tv, end, args.recovery_threshold, sustain)
                # Supplement every phase with recovery status, which is a
                # post-restoration metric and thus identical for this run.
                for row in rows[-3:]:
                    row['recovery_hours'] = np.nan if censored else recovery / per_hour
                    row['recovery_censored'] = bool(censored)
                    row['recovery_threshold_pct'] = 100 * args.recovery_threshold
                cumulative_kg = np.cumsum(np.where(np.arange(sc.T) >= begin, delta_g, 0)) / 1000
                for i in range(sc.T):
                    timelines.append({
                        'policy': name, 'mode': mode, 'epoch': i,
                        'time': str(sc.index[i]),
                        'phase': ('pre' if i < begin else 'during' if i < end else 'post'),
                        'carbon_g': float(actual_carbon[i]),
                        'baseline_carbon_g': float(base_carbon_g[i]),
                        'delta_carbon_g': float(delta_g[i]),
                        'cumulative_delta_kg_since_event': float(cumulative_kg[i]),
                        'route_tv_vs_baseline': float(tv[i]),
                        'route_churn': float(trace['churn'].iloc[i]),
                        'solver': str(trace['solver'].iloc[i]),
                        'held': bool(trace['held'].iloc[i]),
                        'unavailable_region_share': float(plans[i, :, :, region_idx].mean()) if mode=='region_outage' else np.nan,
                    })
                print(f'    total Δ={delta_g.sum()/1000:+.4f} kg; post Δ={delta_g[end:].sum()/1000:+.4f} kg; '
                      f'recovery={"not observed" if censored else f"{recovery/per_hour:g}h"}', flush=True)
            except Exception as exc:
                print(f'    FAILED: {exc}', flush=True)
                rows.append({'policy': name, 'mode': mode, 'phase': 'total',
                             'status': 'infeasible_or_error', 'reason': str(exc)})
    df = pd.DataFrame(rows)
    tl = pd.DataFrame(timelines)
    df.to_csv(out/'segment_comparison.csv', index=False)
    tl.to_csv(out/'epoch_trajectories.csv', index=False)
    for mode in modes:
        write_plot(tl, mode, begin, end, out, args.figure_post_hours * per_hour)
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:
        commit = 'unknown'
    (out/'manifest.json').write_text(json.dumps({
        'config': str(Path(args.config).resolve()), 'carbon_source': sc.carbon_source,
        'git_commit': commit, 'start': str(sc.index[0]), 'epochs': sc.T,
        'days': args.days, 'disruption_start_hour': args.start_hour,
        'disruption_hours': args.gap_hours, 'region': args.region,
        'region_outage_semantics': 'per-epoch routing eligibility/capacity mask, not real hardware failure',
        'signal_fallback_semantics': 'verified latency plan; no carbon-estimator update during gap; fallback becomes next x_prev',
        'signal_last_known_semantics': 'causal last observed regional vector replicated across gap',
        'recovery_threshold_total_variation': args.recovery_threshold,
        'recovery_sustained_hours': args.sustain_hours,
        'comparisons': 'Each impaired controller compared to its own uninterrupted trajectory, same demand and true carbon.',
        'measurement': 'modeled emissions; route distance is demand-weighted TV to reference',
        'limits': 'Right-censoring if routing never returns near uninterrupted plan; no physical outage/network effects simulated.',
    }, indent=2))
    focus = df[(df.phase.isin(['during', 'post', 'total'])) & (df.status == 'feasible')]
    cols = ['policy', 'mode', 'phase', 'delta_carbon_kg',
            'delta_pct_vs_whole_run_baseline', 'recovery_hours', 'recovery_censored',
            'change_epochs', 'slo_viol_cell_pct', 'fallbacks']
    print('\n=== DISRUPTION / RECOVERY COMPARISON ===')
    print(focus[cols].round(3).to_string(index=False))
    print('\nOutput:', out.resolve())
    print('NOTE: Signed carbon differences may be negative. Censored recovery means not observed within the horizon.')


if __name__ == '__main__':
    main()
