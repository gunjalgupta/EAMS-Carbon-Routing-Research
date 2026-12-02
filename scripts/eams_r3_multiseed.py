#!/usr/bin/env python3
"""R3: paired annual workload-seed sensitivity and prior-year carbon means.
Run from repository root. Does not modify simulator source. Greedy guard is explicit.
"""
import argparse, hashlib, json, platform
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import scipy
from eams.scenario import load_scenario
from eams.policies import (Policy, PolicyConfig, build_static, latency_plan,
    greedy_fill, feasible, plan_cost, solve_lp, InfeasibleRoutingError)
import eams.simulate as sim


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class Control(Policy):
    def __init__(self, pc, sc, st):
        super().__init__(pc, sc, st)
        self.mean = np.asarray(pc.extra.get('fixed_carbon', sc.carbon_true.mean(axis=0)))
        self.audit = []
    def decide(self,t,lam,x_prev):
        sc,st,pc=self.sc,self.st,self.pc
        lat=latency_plan(lam,sc,st)
        budget=pc.extra['audit_budget_mult']*plan_cost(lat,lam,st.cost_req)
        if pc.kind not in ('fixed_priority','observed_priority','mean_lp','lag_lp'):
            x,info=super().decide(t,lam,x_prev)
        else:
            c=self.mean if pc.kind in ('fixed_priority','mean_lp') else sc.carbon_obs[t]
            info=dict(solver='none',solve_ms=0.,fallback=False,held=False,budget_relaxed=False)
            if pc.kind.endswith('priority'):
                score=np.broadcast_to((sc.energy_kwh_per_req[:,None]*sc.pue[None,:]*c[None,:])[None],st.eligible.shape).copy()
                reason=''
                try:
                    x=greedy_fill(score,lam,sc,st)
                    if not feasible(x,lam,sc,st,budget): reason='greedy_budget_or_feasibility'
                except InfeasibleRoutingError:
                    reason='greedy_capacity'; x=None
                # Guarded priority rule: use verified latency plan, not an unreported LP.
                if reason:
                    x=lat; info['fallback']=True
                info['solver']='greedy'
            else:
                reason=''
                x,li=solve_lp(lam,c,x_prev,sc,st,budget,pc.switch_penalty,0.)
                info.update(solver='lp',solve_ms=li['solve_ms'])
                if x is None or not feasible(x,lam,sc,st,budget,tol=1e-5):
                    raise RuntimeError(f'{pc.name} epoch {t}: matched-budget LP failed')
            if not feasible(x,lam,sc,st,budget,tol=1e-5):
                raise RuntimeError(f'{pc.name} epoch {t}: invalid guarded allocation')
        actual_cost=plan_cost(x,lam,st.cost_req)
        self.audit.append(dict(epoch=t,budget_rate=budget,cost_rate=actual_cost,
            budget_exceeded=actual_cost>budget*(1+1e-6),
            budget_excess_rate=max(0.,actual_cost-budget),
            hard_feasible=feasible(x,lam,sc,st,None,tol=1e-5),
            guard_reason=reason if pc.kind in ('fixed_priority','observed_priority','mean_lp','lag_lp') else ''))
        return x,info



from concurrent.futures import ProcessPoolExecutor
from scipy.stats import t as student_t


def run_seed(a, seed):
    cfg=Path(a.config).resolve(); out=Path(a.output)/f'seed_{seed}'; out.mkdir(parents=True,exist_ok=True)
    sc=load_scenario(cfg,{'start':a.start,'days':a.days,'epoch_minutes':60,'workload':{'seed':seed}}); st=build_static(sc)
    if sc.meta['cfg']['workload'].get('source')!='synthetic': raise ValueError('Requires seeded synthetic workload')
    mean=sc.carbon_true.mean(axis=0)
    carbon_path=cfg.parent.parent/sc.meta['cfg']['carbon'].get('csv','')
    if sc.carbon_source=='demo':
        if not a.allow_demo: raise ValueError('Demo carbon is smoke-test only')
        hist=load_scenario(cfg,{'start':'2020-01-01T00:00:00Z','days':2,'epoch_minutes':60})
        historical=hist.carbon_true.mean(axis=0)
    else:
        # Check raw processed hourly coverage rather than allowing silent gap filling.
        raw=pd.read_csv(carbon_path,index_col=0,parse_dates=True)
        raw.index=pd.to_datetime(raw.index,utc=True)
        if not raw.index.is_unique: raise ValueError('Duplicate carbon timestamps')
        idx=pd.date_range('2020-01-01',periods=8784,freq='h',tz='UTC')
        hist=raw.reindex(idx)[[r.id for r in sc.regions]]
        ev=raw.reindex(sc.index)[[r.id for r in sc.regions]]
        for block in (hist,ev):
            if not np.isfinite(block.to_numpy()).all() or (block.to_numpy()<0).any(): raise ValueError('Incomplete/invalid raw carbon coverage')
        if sc.index[0]<=idx[-1]: raise ValueError('Historical training overlaps evaluation')
        if not np.allclose(ev.to_numpy(),sc.carbon_true,rtol=0,atol=1e-9): raise ValueError('Evaluation carbon differs from raw hourly series')
        historical=hist.mean().to_numpy()
    settings=dict(sc.meta['cfg'].get('policy',{})); settings.pop('extra',None)
    if 'weights' in settings: settings['weights']=tuple(settings['weights'])
    pc=PolicyConfig('EAMS','eams',**settings); b=pc.cost_budget_mult
    if b is None or b<1: raise ValueError('Invalid budget')
    extra=dict(audit_budget_mult=b,fixed_carbon=mean.tolist())
    def new(name,kind,carbon=mean):
        return replace(pc,name=name,kind=kind,switch_penalty=0.,estimator='last',hysteresis_rel=0.,latency_weight=0.,extra=dict(audit_budget_mult=b,fixed_carbon=carbon.tolist()))
    policies=[PolicyConfig('Latency-only','latency_only',extra=extra),PolicyConfig('Static-best','static_best',cost_budget_mult=b,extra=extra),new('Fixed-priority spillover (guarded)','fixed_priority'),new('Mean-carbon LP','mean_lp'),new('Historical-mean LP','mean_lp',historical),new('Lagged-carbon LP','lag_lp'),replace(pc,name='Oracle',kind='oracle',switch_penalty=0.,extra=extra),replace(pc,name='EAMS 0.20',switch_penalty=.2,extra=extra),replace(pc,name='Simple LP 0.20',kind='eams_lp',estimator='last',hysteresis_rel=0.,switch_penalty=.2,extra=extra)]
    manifest=dict(seed=seed, start=str(sc.index[0]),end=str(sc.index[-1]),epochs=sc.T,config=cfg.name,config_sha256=sha(cfg),script_sha256=sha(__file__),source_hashes={f.name:sha(f) for f in sorted((cfg.parent.parent/'eams').glob('*.py'))},carbon_sha256=sha(carbon_path) if carbon_path.is_file() else None,carbon_source=sc.carbon_source,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,policies=[vars(p) for p in policies],historical_training='2020 calendar year (demo: 2 days)',tuning_exclusion_days=a.exclude_days, note='Full-year replay retains controller state; post-tuning slice is retrospective, not independent confirmation. Static-best uses full evaluation horizon; fixed-priority and Mean-carbon LP use hindsight annual means; Historical-mean LP uses prior-year means only.')
    mf=out/'manifest.json'; serialized=json.loads(json.dumps(manifest))
    if mf.exists():
        if not a.resume or json.loads(mf.read_text())!=serialized: raise ValueError(f'{out}: resume requires identical manifest')
    else:
        if any(out.iterdir()): raise ValueError(f'{out}: nonempty without manifest')
        mf.write_text(json.dumps(manifest,indent=2)+'\n')
    pd.DataFrame(dict(region=[r.id for r in sc.regions],retrospective_mean=mean,historical_mean=historical)).to_csv(out/'carbon_means.csv',index=False)
    rows=[]
    for policy in policies:
        tag=policy.name.replace(' ','_').replace('(','').replace(')',''); done=out/(tag+'_summary.json'); tracepath=out/(tag+'_trace.csv')
        if done.exists():
            saved=json.loads(done.read_text());
            if not tracepath.exists() or sha(tracepath)!=saved['trace_sha256']: raise ValueError(f'Bad checkpoint: {tracepath}')
            rows.extend(saved['rows']); continue
        print(f'seed={seed}: {policy.name}',flush=True)
        instances=[]
        class Capture(Control):
            def __init__(self,*args): super().__init__(*args); instances.append(self)
        original=sim.Policy; sim.Policy=Capture
        try: summary,trace,_=sim.run_policy(policy,sc,st)
        finally: sim.Policy=original
        audit=pd.DataFrame(instances[0].audit)
        if len(trace)!=sc.T or len(audit)!=sc.T: raise ValueError('Incomplete trace')
        trace=pd.concat([trace.reset_index(),audit],axis=1)
        results=[]
        for window, frame in [('annual',trace),('post_tuning',trace.iloc[a.exclude_days*24:])]:
            if frame.empty: continue
            result=sim.summarise(policy.name,frame)
            cell=100*frame.viol_cells.sum()/frame.cells.sum()
            result.update(seed=seed,window=window,slo_viol_cell_pct=cell,budget_exceed_epochs=int(frame.budget_exceeded.sum()),capacity_exceed_epochs=int((frame.util_max>sc.rho_max+1e-6).sum()),budget_guard_epochs=int(frame.guard_reason.ne('').sum()),hard_feasible=bool(frame.hard_feasible.all()))
            result['matched_valid']=bool(result['hard_feasible'] and cell<=1e-8 and all(result[k]==0 for k in ['budget_exceed_epochs','capacity_exceed_epochs','overload_epochs','budget_relaxed']))
            results.append(result)
        trace.to_csv(tracepath,index=False)
        tmp=done.with_suffix('.tmp'); tmp.write_text(json.dumps(dict(trace_sha256=sha(tracepath),rows=results),default=lambda v:v.item(),indent=2)); tmp.replace(done)
        rows.extend(results)
    df=pd.DataFrame(rows); df.to_csv(out/'all_runs.csv',index=False); return rows


def aggregate(rows,out):
    df=pd.DataFrame(rows).sort_values(['seed','window','policy']); df.to_csv(out/'all_runs.csv',index=False)
    capture=[]; paired=[]
    for window,group in df.groupby('window'):
        wide=group.pivot(index='seed',columns='policy',values='carbon_kg')
        valid=group.pivot(index='seed',columns='policy',values='matched_valid')
        for seed,r in wide.iterrows():
            denom=r['Static-best']-r['Oracle']
            for p in ['Fixed-priority spillover (guarded)','Mean-carbon LP','Historical-mean LP','Lagged-carbon LP']:
                ok=bool(valid.loc[seed,[p,'Static-best','Oracle']].all())
                capture.append(dict(seed=seed,window=window,policy=p,matched_valid=ok,oracle_gap_kg=denom,savings_kg=r['Static-best']-r[p],remaining_oracle_gap_kg=r[p]-r['Oracle'],capture_pct=100*(r['Static-best']-r[p])/denom if ok and denom>1e-9 else np.nan))
        for metric in ['carbon_kg','route_changes','lp_runs','churn_pct','p95_mean_ms']:
            w=group.pivot(index='seed',columns='policy',values=metric)
            for p,q in [('Mean-carbon LP','Static-best'),('Historical-mean LP','Mean-carbon LP'),('Historical-mean LP','Static-best'),('Lagged-carbon LP','Mean-carbon LP'),('Oracle','Lagged-carbon LP'),('EAMS 0.20','Simple LP 0.20')]:
                mask=valid[p]&valid[q]; d=(w[p]-w[q])[mask]; n=len(d); avg=d.mean(); half=student_t.ppf(.975,n-1)*d.std(ddof=1)/np.sqrt(n) if n>1 else np.nan
                paired.append(dict(window=window,metric=metric,policy_a=p,policy_b=q,n=n,mean_difference=avg,ci95_low=avg-half,ci95_high=avg+half))
    cap=pd.DataFrame(capture); cap.to_csv(out/'capture_by_seed.csv',index=False); pd.DataFrame(paired).to_csv(out/'paired_differences.csv',index=False)
    print(cap.groupby(['window','policy']).capture_pct.agg(['count','mean','min','max']).to_string())
    print('Invalid policy-window summaries:',int((~df.matched_valid).sum()),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',default='configs/real_carboncast_constrained.yaml'); p.add_argument('--output',default='results/reviewer_r3_multiseed'); p.add_argument('--seeds',default='7,11,19,33,47'); p.add_argument('--workers',type=int,default=3); p.add_argument('--start',default='2021-01-01T00:00:00Z'); p.add_argument('--days',type=int,default=365); p.add_argument('--exclude-days',type=int,default=7); p.add_argument('--resume',action='store_true'); p.add_argument('--allow-demo',action='store_true'); a=p.parse_args()
    seeds=[int(x) for x in a.seeds.split(',')]; out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    if len(set(seeds))!=len(seeds) or a.workers<1 or not 0<=a.exclude_days<a.days: p.error('Invalid seeds/workers/window')
    if not a.allow_demo and (a.start!='2021-01-01T00:00:00Z' or a.days!=365): p.error('Publication design requires full 2021')
    rows=[]
    with ProcessPoolExecutor(max_workers=min(a.workers,len(seeds))) as pool:
        jobs=[pool.submit(run_seed,a,seed) for seed in seeds]
        for j in jobs: rows.extend(j.result())
    aggregate(rows,out); print('Outputs:',out)

if __name__=='__main__': main()
