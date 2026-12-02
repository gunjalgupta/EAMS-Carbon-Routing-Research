#!/usr/bin/env python3
"""Task 3: annual Simple LP comparison and matched 2x2 extension."""
from __future__ import annotations
import argparse, hashlib, json, subprocess, platform
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from eams.scenario import load_scenario
from eams.policies import PolicyConfig, build_static, InfeasibleRoutingError
from eams.simulate import run_policy


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/real_carboncast_constrained.yaml')
    p.add_argument('--days',type=int,default=365)
    p.add_argument('--start',default='2021-01-01T00:00:00Z')
    p.add_argument('--output',default='results/reviewer_annual_simple_lp')
    p.add_argument('--allow-demo',action='store_true')
    p.add_argument('--annual-only',action='store_true',help='Run only original variable-carbon/demand cell D')
    a=p.parse_args()
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'all_runs.csv').exists(): p.error('Output already exists; choose a fresh --output directory')
    cfg=Path(a.config).resolve()
    base=load_scenario(cfg,{'start':a.start,'days':a.days,'epoch_minutes':60})
    if base.carbon_source=='demo' and not a.allow_demo: p.error('Demo carbon not permitted for publication')
    cc=base.meta['cfg']['carbon']
    if cc.get('observation_noise_rel',0)!=0 or cc.get('observation_bias_rel',0)!=0: p.error('Control requires zero noise and bias')
    demand_mean=np.broadcast_to(base.demand_rps.mean(axis=0),base.demand_rps.shape).copy()
    carbon_mean=np.broadcast_to(base.carbon_true.mean(axis=0),base.carbon_true.shape).copy()
    np.testing.assert_allclose(demand_mean.sum(axis=0),base.demand_rps.sum(axis=0),rtol=1e-10)
    settings=dict(base.meta['cfg'].get('policy',{}))
    if 'weights' in settings: settings['weights']=tuple(settings['weights'])
    pc=PolicyConfig('EAMS','eams',**settings)
    policies=[PolicyConfig('Latency-only','latency_only'),PolicyConfig('Static-best','static_best',cost_budget_mult=pc.cost_budget_mult),replace(pc,name='EAMS 0.20',switch_penalty=.2),replace(pc,name='EAMS 0.50',switch_penalty=.5),replace(pc,name='Simple LP 0.20',kind='eams_lp',estimator='last',hysteresis_rel=0.,switch_penalty=.2),replace(pc,name='Simple LP 0.50',kind='eams_lp',estimator='last',hysteresis_rel=0.,switch_penalty=.5),replace(pc,name='Oracle',kind='oracle',switch_penalty=0)]
    try: commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError: commit=None
    carbon_path=cfg.parent.parent/cc.get('csv','')
    manifest=dict(git_commit=commit,config=str(cfg.name),config_sha256=digest(cfg),script_sha256=digest(__file__),carbon_sha256=digest(carbon_path) if carbon_path.is_file() else None,carbon_source=base.carbon_source,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,start=str(base.index[0]),end=str(base.index[-1]),epochs=base.T,workload_seed=base.meta['cfg']['workload'].get('seed'),policies=[vars(x) for x in policies],design='Constant carbon uses each region full-window mean for true AND observed carbon; constant demand uses each user-service full-window mean. Same regional resources and policies; static optimum refit per cell. Oracle is instantaneous, not intertemporal. Controls are retrospective, not forecasts.',demo_only=base.carbon_source=='demo')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    rows=[]
    cells=[('D',True,True)] if a.annual_only else [('A',False,False),('B',False,True),('C',True,False),('D',True,True)]
    for label,cv,dv in cells:
        sc=replace(base,carbon_true=(base.carbon_true if cv else carbon_mean).copy(),carbon_obs=(base.carbon_obs if cv else carbon_mean).copy(),demand_rps=(base.demand_rps if dv else demand_mean).copy())
        st=build_static(sc)
        for policy in policies:
            print(f'{label}: {policy.name}',flush=True)
            row=dict(cell=label,carbon_varies=cv,demand_varies=dv,policy=policy.name)
            try:
                summary,trace,_=run_policy(policy,sc,st)
                row.update(summary,status='completed',error='')
                trace.to_csv(out/f'{label}_{policy.name.replace(" ","_")}_trace.csv')
            except (InfeasibleRoutingError,RuntimeError) as exc:
                row.update(status='failed',error=str(exc))
            rows.append(row)
            pd.DataFrame(rows).to_csv(out/'all_runs.csv',index=False)
    raw=pd.DataFrame(rows)
    if not raw.status.eq('completed').all(): raise SystemExit('Incomplete design: inspect all_runs.csv; no factorial conclusions generated')
    checks=raw['slo_viol_cell_pct'] if 'slo_viol_cell_pct' in raw else raw['slo_viol_epoch_pct']
    if (checks>1e-8).any() or raw.overload_epochs.ne(0).any() or raw.budget_relaxed.ne(0).any() or raw.fallbacks.ne(0).any():
        raise SystemExit('Safety/budget/fallback checks need inspection; no factorial conclusions generated')
    table=raw.pivot(index='cell',columns='policy',values='carbon_kg')
    annual=raw.loc[raw.cell.eq('D')].copy()
    annual['carbon_reduction_pct']=100*(1-annual.carbon_kg/table.loc['D','Latency-only'])
    annual.to_csv(out/'annual_comparison.csv',index=False)
    cols=['policy','carbon_kg','carbon_reduction_pct','route_changes','churn_pct','p95_mean_ms','slo_viol_cell_pct','overload_epochs','budget_relaxed','fallbacks','lp_runs']
    print('\nANNUAL COMPARISON\n'+annual[cols].round(5).to_string(index=False))
    if a.annual_only: return
    gaps=[]; effects=[]
    for pol in ['EAMS 0.20','EAMS 0.50','Simple LP 0.20','Simple LP 0.50','Oracle']:
        g=table['Static-best']-table[pol]
        pp=100*g/table['Latency-only']
        for cell in table.index:
            gaps.append(dict(cell=cell,policy=pol,static_kg=table.loc[cell,'Static-best'],adaptive_kg=table.loc[cell,pol],incremental_kg=g[cell],incremental_pp=pp[cell]))
        for unit,v in [('kg',g),('percentage_points',pp)]:
            effects.append(dict(policy=pol,unit=unit,baseline_A=v.A,demand_only_B_minus_A=v.B-v.A,carbon_only_C_minus_A=v.C-v.A,interaction_D_minus_B_minus_C_plus_A=v.D-v.B-v.C+v.A,combined_D=v.D))
    gap=pd.DataFrame(gaps); effect=pd.DataFrame(effects)
    gap.to_csv(out/'adaptive_gaps.csv',index=False); effect.to_csv(out/'factorial_effects.csv',index=False)
    print('\nADAPTIVE GAPS (positive means adaptive saves more)\n'+gap.round(5).to_string(index=False))
    print('\nFACTORIAL CONTRASTS (descriptive, one workload realization)\n'+effect.round(5).to_string(index=False))
    print(f'Outputs: {out}')

if __name__=='__main__': main()
