#!/usr/bin/env python3
"""Task 16: matched capacity x carbon variability sensitivity, with resumable cells."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from eams.scenario import load_scenario
from eams.policies import PolicyConfig, build_static, InfeasibleRoutingError
from eams.simulate import run_policy


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def transform(x, multiplier):
    """Scale deviations; if negatives occur, clip and renormalize regional means."""
    mu=x.mean(axis=0)
    if multiplier==1: return x.copy()
    y=np.maximum(mu+multiplier*(x-mu),0)
    avg=y.mean(axis=0)
    y*=np.divide(mu,avg,out=np.zeros_like(mu),where=avg>0)
    np.testing.assert_allclose(y.mean(axis=0),mu,rtol=1e-10,atol=1e-10)
    return y


def scenario(base, cap, var, targets, fixed):
    regs=[replace(r,cores=max(1,round(r.cores*cap))) if r.id in targets else replace(r) for r in base.regions]
    true=transform(base.carbon_true,var)
    lag=int(base.meta['cfg']['carbon'].get('observation_lag_hours',1))
    obs=true[np.maximum(np.arange(base.T)-lag,0)]
    # Match the original loader's boundary convention exactly.
    np.testing.assert_allclose(base.carbon_obs,base.carbon_true[np.maximum(np.arange(base.T)-lag,0)],rtol=1e-10,atol=1e-10)
    demand=base.demand_rps.copy()
    if fixed: demand[:]=demand.mean(axis=0)
    return replace(base,regions=regs,carbon_true=true,carbon_obs=obs,demand_rps=demand)


def atomic_csv(df,path):
    tmp=path.with_suffix('.tmp'); df.to_csv(tmp,index=False); tmp.replace(path)


def run_cell(job):
    cfg,start,days,cap,var,targets,fixed,out,allow_demo=job
    out=Path(out); tag=f'cap_{cap:g}_var_{var:g}'; folder=out/tag; folder.mkdir(exist_ok=True)
    done=folder/'all_runs.csv'
    if done.exists(): return pd.read_csv(done).to_dict('records')
    base=load_scenario(cfg,{'start':start,'days':days,'epoch_minutes':60})
    if base.carbon_source=='demo' and not allow_demo: raise ValueError('Demo data not allowed')
    sc=scenario(base,cap,var,targets,fixed); st=build_static(sc)
    settings=dict(base.meta['cfg'].get('policy',{}))
    if 'weights' in settings: settings['weights']=tuple(settings['weights'])
    pc=PolicyConfig('EAMS','eams',**settings)
    policies=[PolicyConfig('Latency-only','latency_only'),PolicyConfig('Static-best','static_best',cost_budget_mult=pc.cost_budget_mult),replace(pc,name='EAMS 0.20',switch_penalty=.2),replace(pc,name='Simple LP 0.20',kind='eams_lp',estimator='last',hysteresis_rel=0.,switch_penalty=.2),replace(pc,name='Oracle',kind='oracle',switch_penalty=0)]
    mu=base.carbon_true.mean(axis=0); raw=mu+var*(base.carbon_true-mu)
    sd=base.carbon_true.std(axis=0); ratio=np.divide(sc.carbon_true.std(axis=0),sd,out=np.full_like(sd,np.nan),where=sd>0)
    diagnostics=pd.DataFrame({'region':[r.id for r in sc.regions],'cores':sc.cores,'original_cores':base.cores,'mean_original':mu,'mean_transformed':sc.carbon_true.mean(axis=0),'sd_original':sd,'sd_transformed':sc.carbon_true.std(axis=0),'realized_sd_multiplier':ratio,'negative_before_clip':(raw<0).sum(axis=0)})
    atomic_csv(diagnostics,folder/'inputs.csv')
    rows=[]
    for policy in policies:
        print(f'{tag}: {policy.name}',flush=True)
        row=dict(capacity_multiplier=cap,carbon_multiplier=var,demand_mode='fixed' if fixed else 'variable',policy=policy.name,eligible_routes=int(st.eligible.sum()),no_eligible_pairs=int(st.no_eligible.sum()),status='completed',error='')
        try:
            summary,trace,_=run_policy(policy,sc,st)
            row.update(summary)
            row['slo_viol_cell_pct']=summary.get('slo_viol_cell_pct',summary['slo_viol_epoch_pct'])
            row['max_util_pct']=100*float(trace.util_max.max())
            row['capacity_exceed_epochs']=int((trace.util_max>sc.rho_max+1e-7).sum())
            row['strict_checks_pass']=bool(row['slo_viol_cell_pct']<=1e-8 and all(row[k]==0 for k in ['overload_epochs','budget_relaxed','fallbacks','capacity_exceed_epochs']))
            atomic_csv(trace.reset_index(),folder/(policy.name.replace(' ','_')+'_trace.csv'))
        except InfeasibleRoutingError as exc:
            row.update(status='infeasible',error=str(exc),strict_checks_pass=False)
        except RuntimeError as exc:
            if policy.kind=='static_best' and ('no feasible' in str(exc).lower() or 'infeasible' in str(exc).lower()):
                row.update(status='infeasible',error=str(exc),strict_checks_pass=False)
            else: raise
        rows.append(row)
    atomic_csv(pd.DataFrame(rows),done)
    return rows


def aggregate(rows,out):
    df=pd.DataFrame(rows); atomic_csv(df,out/'all_runs.csv')
    gaps=[]
    for (cap,var),g in df.groupby(['capacity_multiplier','carbon_multiplier']):
        q=g.set_index('policy'); static=q.loc['Static-best']; lat=q.loc['Latency-only']
        for name in ['EAMS 0.20','Simple LP 0.20','Oracle']:
            p=q.loc[name]; valid=all(bool(x.strict_checks_pass) and x.status=='completed' for x in [static,lat,p]); gap=float(static.carbon_kg-p.carbon_kg) if valid else np.nan
            gaps.append(dict(capacity_multiplier=cap,carbon_multiplier=var,policy=name,comparison_valid=valid,incremental_kg=gap,incremental_pp=100*gap/lat.carbon_kg if valid and lat.carbon_kg>0 else np.nan,static_kg=static.get('carbon_kg',np.nan),adaptive_kg=p.get('carbon_kg',np.nan),latency_kg=lat.get('carbon_kg',np.nan),route_changes=p.get('route_changes',np.nan),lp_runs=p.get('lp_runs',np.nan)))
    g=pd.DataFrame(gaps); ref=g[g.carbon_multiplier==0][['capacity_multiplier','policy','incremental_kg']].rename(columns={'incremental_kg':'gap_at_zero_variability_kg'})
    g=g.merge(ref,on=['capacity_multiplier','policy'],how='left'); g['additional_gap_vs_zero_variability_kg']=g.incremental_kg-g.gap_at_zero_variability_kg
    atomic_csv(g,out/'adaptive_gaps.csv')
    print(g.round(4).to_string(index=False),flush=True)
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for policy in g.policy.unique():
            tab=g[g.policy==policy].pivot(index='capacity_multiplier',columns='carbon_multiplier',values='incremental_kg').sort_index().sort_index(axis=1)
            fig,ax=plt.subplots(figsize=(6,3.5)); arr=tab.to_numpy(); lim=max(1,float(np.nanmax(np.abs(arr))) if np.isfinite(arr).any() else 1)
            im=ax.imshow(arr,aspect='auto',cmap='RdBu',vmin=-lim,vmax=lim); ax.set_xticks(range(len(tab.columns)),[f'{x:g}x' for x in tab.columns]); ax.set_yticks(range(len(tab.index)),[f'{x:g}x' for x in tab.index]); ax.set_xlabel('Requested carbon variability multiplier'); ax.set_ylabel('Oregon / Stockholm capacity multiplier'); ax.set_title(policy+' vs Static-best (kg CO2e)')
            for i in range(arr.shape[0]):
                for j in range(arr.shape[1]): ax.text(j,i,f'{arr[i,j]:.2f}' if np.isfinite(arr[i,j]) else 'N/A',ha='center',va='center',fontsize=8,color='white' if np.isfinite(arr[i,j]) and abs(arr[i,j])>.65*lim else 'black')
            fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(out/(policy.replace(' ','_')+'_heatmap.pdf')); plt.close(fig)
    except ImportError: print('Matplotlib unavailable; CSV results retained')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',default='configs/real_carboncast_constrained.yaml'); p.add_argument('--days',type=int,default=365); p.add_argument('--start',default='2021-01-01T00:00:00Z'); p.add_argument('--capacity',type=float,nargs='+',default=[.5,1,2,4]); p.add_argument('--variability',type=float,nargs='+',default=[0,.5,1,1.5,2]); p.add_argument('--targets',nargs='+',default=['oregon','stockholm']); p.add_argument('--fixed-demand',action='store_true'); p.add_argument('--workers',type=int,default=1); p.add_argument('--output',default='results/reviewer_capacity_carbon_regimes'); p.add_argument('--resume',action='store_true'); p.add_argument('--allow-demo',action='store_true'); a=p.parse_args()
    if a.days<1 or a.workers<1 or any(not np.isfinite(x) or x<=0 for x in a.capacity) or any(not np.isfinite(x) or x<0 for x in a.variability) or len(set(a.capacity))!=len(a.capacity) or len(set(a.variability))!=len(a.variability): p.error('Invalid grid, days or workers')
    cfg=Path(a.config).resolve(); base=load_scenario(cfg,{'start':a.start,'days':a.days,'epoch_minutes':60}); cc=base.meta['cfg']['carbon']
    if base.carbon_source=='demo' and not a.allow_demo: p.error('Demo data not allowed')
    if cc.get('observation_noise_rel',0)!=0 or cc.get('observation_bias_rel',0)!=0 or int(cc.get('observation_lag_hours',1))<0: p.error('Requires nonnegative lag, zero noise and bias')
    if not set(a.targets)<=set(r.id for r in base.regions): p.error('Unknown target region')
    if not np.isfinite(base.carbon_true).all() or (base.carbon_true<0).any(): p.error('Invalid source carbon')
    out=Path(a.output).resolve(); out.mkdir(parents=True,exist_ok=True); mf=out/'manifest.json'
    cp=cfg.parent.parent/cc.get('csv',''); source_hashes={f.name:digest(f) for f in (cfg.parent.parent/'eams').glob('*.py')}
    manifest=dict(config=cfg.name,config_sha256=digest(cfg),script_sha256=digest(__file__),source_hashes=source_hashes,carbon_sha256=digest(cp) if cp.is_file() else None,carbon_source=base.carbon_source,start=a.start,days=a.days,epochs=base.T,capacity=a.capacity,variability=a.variability,targets=a.targets,fixed_demand=a.fixed_demand,seed=base.meta['cfg']['workload'].get('seed'),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,design='Scale only named regional cores; recompute eligibility and fixed optimum per cell. Scale regional deviations, clip negatives and renormalize means; lag transformed true series with original boundary convention. Variable-demand contrasts are conditional, not a carbon-only causal decomposition.')
    if mf.exists():
        if not a.resume or json.loads(mf.read_text())!=manifest: p.error('Existing run: use --resume with identical inputs/code or choose fresh output')
    else:
        if any(out.iterdir()): p.error('Nonempty output without manifest')
        mf.write_text(json.dumps(manifest,indent=2)+'\n')
    jobs=[(str(cfg),a.start,a.days,c,v,a.targets,a.fixed_demand,str(out),a.allow_demo) for c in a.capacity for v in a.variability]
    rows=[]
    if a.workers==1:
        for job in jobs: rows.extend(run_cell(job))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for result in pool.map(run_cell,jobs): rows.extend(result)
    aggregate(rows,out); print(f'Finished {len(rows)} policy runs; results: {out}')

if __name__=='__main__': main()
