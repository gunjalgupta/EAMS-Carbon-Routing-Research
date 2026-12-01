#!/usr/bin/env python3
"""Read-only scientific verification for EAMS manuscript (run from project root).

Modes:
  --stats-only: independently recompute 5-seed paired t intervals from existing raw rows.
  --annual-only: fresh 365-day run, preserving every trace under a unique output folder.
  (default): do both.

Never overwrites the simulator's results/real_carboncast/ directory.
Does not change source/configuration or retune any policy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

EXPECTED_COMMIT = '2939f89dec3a0ddab3bb956b442e840029d98454'
EXPECTED = {
 'Latency-only': (845.68, 0., 4),
 'Carbon-only': (405.91, 52.00, 4766),
 'Static-best': (430.56, 49.09, 0),
 'EAMS-greedy': (525.30, 37.89, 3240),
 'EAMS 0.50': (430.03, 49.15, 16),
 'EAMS 0.20': (412.34, 51.24, 2038),
 'Oracle': (402.42, 52.42, 4918),
}


def sha256(file):
    h = hashlib.sha256()
    with Path(file).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def git(cmd):
    return subprocess.check_output(['git',*cmd], text=True).strip()


def verify_stats(path, out):
    raw = pd.read_csv(path)
    need = {'seed','start','policy','status','carbon_reduction_pct','route_changes','churn_pct','p95_mean_ms'}
    missing = need - set(raw)
    if missing: raise ValueError(f'Missing columns from all_runs.csv: {missing}')
    if raw['status'].ne('feasible').any(): raise ValueError('Some multi-seed runs were not feasible')
    if raw.duplicated(['seed','start','policy']).any(): raise ValueError('Duplicate seed/start/policy observations')
    seeds = sorted(raw.seed.unique().tolist())
    starts = sorted(raw.start.unique().tolist())
    if len(seeds) != 5 or len(starts) != 2: raise ValueError(f'Expected 5 seeds x 2 fixed weeks; found {len(seeds)} x {len(starts)}')
    records=[]; descriptives=[]
    for metric in ['carbon_reduction_pct','route_changes','churn_pct','p95_mean_ms']:
        wide=raw.pivot(index=['seed','start'],columns='policy',values=metric)
        for penalty in ('0.20','0.50'):
            a,b=f'EAMS {penalty}',f'Simple LP {penalty}'
            paired=wide[[a,b]].dropna()
            if len(paired)!=10: raise ValueError(f'Not all 10 observations present for {a}/{b}')
            seed_diffs=(paired[a]-paired[b]).groupby(level='seed').mean()
            n=len(seed_diffs)
            m=float(seed_diffs.mean())
            sd=float(seed_diffs.std(ddof=1))
            half=float(stats.t.ppf(0.975,n-1)*sd/np.sqrt(n))
            records.append(dict(metric=metric,comparison=f'{a} minus {b}',independent_seeds=n,seed_windows=len(paired),difference_mean=m,ci95_low=m-half,ci95_high=m+half,seed_differences_json=json.dumps({str(k):float(v) for k,v in seed_diffs.items()})))
    policy_summary = raw.groupby('policy',sort=False)['carbon_reduction_pct'].agg(['mean','std','count']).reset_index()
    pair_df=pd.DataFrame(records)
    pair_df.to_csv(out/'independently_verified_pairs.csv',index=False)
    policy_summary.to_csv(out/'independently_verified_summary.csv',index=False)
    print('\nINDEPENDENTLY RECOMPUTED PAIRED RESULTS (5 seeds; 2 fixed weeks per seed)')
    print(pair_df[['metric','comparison','difference_mean','ci95_low','ci95_high']].round(5).to_string(index=False))
    print('\nDESCRIPTIVES (10 seed-week observations per policy, not 10 independent seeds)')
    print(policy_summary.round(5).to_string(index=False))
    published=path.parent/'paired_differences.csv'
    if published.exists():
        old=pd.read_csv(published)
        compare=pair_df.merge(old,on=['metric','comparison'],suffixes=('_new','_old'),validate='one_to_one')
        diffs={field:float((compare[f'{field}_new']-compare[f'{field}_old']).abs().max()) for field in ['difference_mean','ci95_low','ci95_high']}
        print('\nMaximum absolute difference from published paired CSV:',diffs)
        if any(v>1e-8 for v in diffs.values()):
            raise AssertionError('Published paired statistics do not exactly agree; inspect output.')
    return {'seeds':seeds,'starts':starts,'all_runs_sha256':sha256(path),'pairs':records}


def verify_annual(config, out, require_commit):
    from eams.scenario import load_scenario
    from eams.policies import PolicyConfig,build_static,default_policies
    from eams.simulate import run_policy

    commit=git(['rev-parse','HEAD'])
    if require_commit and commit!=EXPECTED_COMMIT: raise RuntimeError(f'Git HEAD changed: {commit} != frozen {EXPECTED_COMMIT}')
    cfgpath=Path(config).resolve()
    sc=load_scenario(cfgpath)
    if sc.carbon_source=='demo':raise RuntimeError('Refusing publication reproduction using synthetic carbon')
    if sc.T!=8760 or sc.epoch_minutes!=60:raise RuntimeError(f'Expected 8760 hourly epochs; found {sc.T} x {sc.epoch_minutes} minutes')
    if str(sc.index[0].date())!='2021-01-01' or str(sc.index[-1].date())!='2021-12-31': raise RuntimeError('Scenario does not cover Jan 1--Dec 31 2021')
    kwargs=dict(sc.meta['cfg'].get('policy',{}))
    if 'weights' in kwargs: kwargs['weights']=tuple(kwargs['weights'])
    config_base=default_policies(kwargs)
    policies=[]
    for pc in config_base:
        if pc.name=='EAMS':
            policies.extend([replace(pc,name='EAMS 0.50',switch_penalty=0.50), replace(pc,name='EAMS 0.20',switch_penalty=0.20)])
        else:
            policies.append(pc)
    st=build_static(sc)
    carbon_csv=sc.meta['cfg']['carbon'].get('csv')
    carbon_path=cfgpath.parent.parent/carbon_csv
    metadata={'git_commit':commit,'expected_git_commit':EXPECTED_COMMIT,'git_clean':not bool(git(['status','--porcelain'])), 'config_path':str(cfgpath),'config_sha256':sha256(cfgpath),'carbon_input_path':str(carbon_path.resolve()),'carbon_input_sha256':sha256(carbon_path) if carbon_path.exists() else None,'carbon_source':sc.carbon_source,'start':str(sc.index[0]),'end':str(sc.index[-1]),'epochs':sc.T,'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':__import__('scipy').__version__,'note':'Independently rerun matched policies on one shared Scenario and frozen inputs; raw traces preserved, no output collisions.'}
    (out/'annual_manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    results=[]
    for pc in policies:
        print(f'Running annual policy {pc.name}...',flush=True)
        summary,trace,_=run_policy(pc,sc,st)
        trace_path=out/f'annual_trace_{pc.name.replace(" ","_")}.csv'
        trace.to_csv(trace_path)
        summary=dict(summary)
        summary['trace_sha256']=sha256(trace_path)
        summary['trace_file']=trace_path.name
        results.append(summary)
        pd.DataFrame(results).to_csv(out/'annual_reproduced_progress.csv',index=False)
    df=pd.DataFrame(results).set_index('policy')
    baseline=float(df.loc['Latency-only','carbon_kg'])
    df['carbon_reduction_pct']=100*(1-df.carbon_kg/baseline)
    df.to_csv(out/'annual_reproduced.csv')
    comparisons=[]
    for name,(kg,saving,changes) in EXPECTED.items():
        d=df.loc[name]
        checks={'carbon_kg':abs(float(d.carbon_kg)-kg)<=0.025,'carbon_reduction_pct':abs(float(d.carbon_reduction_pct)-saving)<=0.015,'route_changes':int(d.route_changes)==changes,'zero_cell_slo':float(d.slo_viol_cell_pct)==0.,'zero_overloads':int(d.overload_epochs)==0}
        comparisons.append({'policy':name,'carbon_kg_computed':float(d.carbon_kg),'carbon_kg_expected':kg,'reduction_pct_computed':float(d.carbon_reduction_pct),'reduction_pct_expected':saving,'changes_computed':int(d.route_changes),'changes_expected':changes,'all_checks_pass':all(checks.values()),**checks})
    c=pd.DataFrame(comparisons)
    c.to_csv(out/'annual_comparison_checks.csv',index=False)
    print('\nFULL-YEAR REPRODUCTION COMPARISON:')
    print(c[['policy','carbon_kg_computed','reduction_pct_computed','changes_computed','all_checks_pass']].round(4).to_string(index=False))
    if not c.all_checks_pass.all():raise AssertionError('One or more annual checks failed; review annual_comparison_checks.csv')
    print('PASS: annual reported figures reproduced within rounding tolerance.')
    return metadata


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stats-only',action='store_true')
    p.add_argument('--annual-only',action='store_true')
    p.add_argument('--multiseed',default='results/reviewer_multiseed_heldout/all_runs.csv')
    p.add_argument('--config',default='configs/real_carboncast_constrained.yaml')
    p.add_argument('--output',default='results/repro_verification')
    p.add_argument('--allow-different-commit',action='store_true')
    a=p.parse_args()
    if a.stats_only and a.annual_only:p.error('Choose only one of --stats-only or --annual-only')
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    overall={'started_utc':datetime.now(timezone.utc).isoformat(),'expected_commit':EXPECTED_COMMIT}
    if not a.annual_only: overall['statistics']=verify_stats(Path(a.multiseed),out)
    if not a.stats_only: overall['annual']=verify_annual(a.config,out,not a.allow_different_commit)
    (out/'verification_manifest.json').write_text(json.dumps(overall,indent=2,default=str)+'\n')
    print('\nCompleted; outputs:',out)

if __name__=='__main__':main()
