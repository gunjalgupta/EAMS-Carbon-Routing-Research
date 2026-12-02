#!/usr/bin/env python3
"""R1/R2: demand-responsive fixed-carbon controls; actual-carbon evaluation.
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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/real_carboncast_constrained.yaml')
    p.add_argument('--start',default='2021-01-01T00:00:00Z'); p.add_argument('--days',type=int,default=365)
    p.add_argument('--output',default='results/reviewer_demand_carbon_controls')
    p.add_argument('--allow-demo',action='store_true'); p.add_argument('--resume',action='store_true')
    p.add_argument('--historical-start',help='Optional separate carbon mean training window start; e.g. 2020-01-01T00:00:00Z')
    p.add_argument('--historical-days',type=int,default=366)
    p.add_argument('--new-only',action='store_true',help='Reuse verified original annual comparison separately; run only new controls plus Carbon-only audit')
    a=p.parse_args(); cfg=Path(a.config).resolve(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    sc=load_scenario(cfg,{'start':a.start,'days':a.days,'epoch_minutes':60}); st=build_static(sc)
    if sc.carbon_source=='demo' and not a.allow_demo: p.error('Demo carbon is smoke-test only')
    mean=sc.carbon_true.mean(axis=0)
    if a.historical_start:
        hist=load_scenario(cfg,{'start':a.historical_start,'days':a.historical_days,'epoch_minutes':60})
        if hist.index[-1]>=sc.index[0] or hist.carbon_source!=sc.carbon_source: p.error('Historical window must end before evaluation and use same source')
        mean=hist.carbon_true.mean(axis=0)
    if not np.isfinite(mean).all() or (mean<0).any(): p.error('Invalid mean carbon')
    settings=dict(sc.meta['cfg'].get('policy',{})); settings.pop('extra',None)
    if 'weights' in settings: settings['weights']=tuple(settings['weights'])
    pc=PolicyConfig('EAMS','eams',**settings); b=pc.cost_budget_mult
    if b is None or b<1: p.error('Requires common budget >= latency-reference cost')
    extra=dict(audit_budget_mult=b,fixed_carbon=mean.tolist())
    def new(name,kind,pen=0): return replace(pc,name=name,kind=kind,switch_penalty=pen,estimator='last',hysteresis_rel=0.,latency_weight=0.,extra=extra)
    policies=[new('Fixed-priority spillover (guarded)','fixed_priority'),new('Mean-carbon LP','mean_lp'),new('Lagged-carbon LP','lag_lp'),new('Mean-carbon LP 0.20','mean_lp',.2),new('Observed-carbon priority (guarded)','observed_priority'),PolicyConfig('Carbon-only','carbon_only',cost_budget_mult=None,extra=extra)]
    if not a.new_only:
        policies += [PolicyConfig('Latency-only','latency_only',extra=extra),PolicyConfig('Static-best','static_best',cost_budget_mult=b,extra=extra),replace(pc,name='EAMS 0.20',switch_penalty=.2,extra=extra),replace(pc,name='Simple LP 0.20',kind='eams_lp',estimator='last',hysteresis_rel=0.,switch_penalty=.2,extra=extra),replace(pc,name='Oracle',kind='oracle',switch_penalty=0.,extra=extra)]
    carbon_path=cfg.parent.parent/sc.meta['cfg']['carbon'].get('csv','')
    manifest=dict(config=cfg.name,config_sha256=sha(cfg),script_sha256=sha(__file__),source_hashes={f.name:sha(f) for f in sorted((cfg.parent.parent/'eams').glob('*.py'))},carbon_sha256=sha(carbon_path) if carbon_path.is_file() else None,carbon_source=sc.carbon_source,start=str(sc.index[0]),end=str(sc.index[-1]),epochs=sc.T,seed=sc.meta['cfg']['workload'].get('seed'),mean_training_start=a.historical_start or 'evaluation-window hindsight',mean_training_days=a.historical_days if a.historical_start else a.days,fixed_carbon=mean.tolist(),budget_multiplier=b,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,policies=[vars(x) for x in policies],design='Actual carbon unchanged for evaluation. Mean-carbon LP and lagged-carbon LP use zero penalty; matched regularized comparison uses gamma=.20. Greedy priority uses fixed/observed carbon ranking and shared capacity, falling back to latency allocation on greedy failure or budget breach. Guard activation is explicitly counted. Carbon-only has no enforced cost cap.')
    mf=out/'manifest.json'
    if mf.exists():
        if not a.resume or json.loads(mf.read_text())!=json.loads(json.dumps(manifest)): p.error('Existing output; resume requires identical inputs and code')
    else:
        if any(out.iterdir()): p.error('Nonempty output without manifest')
        mf.write_text(json.dumps(manifest,indent=2)+'\n')
    pd.DataFrame(dict(region=[r.id for r in sc.regions],fixed_carbon=mean,actual_mean=sc.carbon_true.mean(axis=0))).to_csv(out/'carbon_means.csv',index=False)
    rows=[]
    for policy in policies:
        tag=policy.name.replace(' ','_').replace('(','').replace(')',''); summary_path=out/(tag+'_summary.json')
        if summary_path.exists():
            rows.append(json.loads(summary_path.read_text())); continue
        print(policy.name,flush=True)
        instances=[]
        class Capture(Control):
            def __init__(self,*args): super().__init__(*args); instances.append(self)
        original=sim.Policy; sim.Policy=Capture
        try: summary,trace,_=sim.run_policy(policy,sc,st)
        finally: sim.Policy=original
        audit=pd.DataFrame(instances[0].audit)
        if len(audit)!=sc.T or len(trace)!=sc.T: raise RuntimeError('Incomplete trace')
        trace=trace.reset_index(); trace=pd.concat([trace,audit],axis=1)
        if not audit.hard_feasible.all(): raise RuntimeError('Hard feasibility failed')
        cell=float(summary.get('slo_viol_cell_pct',summary.get('slo_viol_epoch_pct',np.nan)))
        summary.update(slo_viol_cell_pct=cell,budget_exceed_epochs=int(audit.budget_exceeded.sum()),budget_excess_cost=float(audit.budget_excess_rate.sum()*sc.epoch_seconds),budget_guard_epochs=int(audit.guard_reason.ne('').sum()),guard_capacity_epochs=int(audit.guard_reason.eq('greedy_capacity').sum()),guard_budget_epochs=int(audit.guard_reason.eq('greedy_budget_or_feasibility').sum()),capacity_exceed_epochs=int((trace.util_max>sc.rho_max+1e-6).sum()),cost_budget_enforced=policy.kind!='carbon_only',status='completed')
        summary['matched_valid']=bool(policy.kind!='carbon_only' and summary['budget_exceed_epochs']==0 and summary['budget_relaxed']==0 and summary['capacity_exceed_epochs']==0 and summary['overload_epochs']==0 and cell<=1e-8)
        trace.to_csv(out/(tag+'_trace.csv'),index=False)
        summary_path.write_text(json.dumps(summary,indent=2,default=lambda v:v.item())+'\n'); rows.append(summary)
        pd.DataFrame(rows).to_csv(out/'all_runs.csv',index=False)
    df=pd.DataFrame(rows); df.to_csv(out/'all_runs.csv',index=False)
    cols=['policy','carbon_kg','cost','route_changes','lp_runs','slo_viol_cell_pct','slo_viol_req_pct','budget_exceed_epochs','budget_guard_epochs','matched_valid']
    print(df[cols].to_string(index=False)); print('Outputs:',out)

if __name__=='__main__': main()
