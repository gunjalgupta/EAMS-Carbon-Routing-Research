#!/usr/bin/env python3
"""R4/R6: controlled restoration and trigger ablations, no core source edits."""
import argparse, hashlib, json, platform
from pathlib import Path
from dataclasses import replace
from copy import copy
import numpy as np
import pandas as pd
import scipy
from eams.scenario import load_scenario
from eams.policies import Policy, PolicyConfig, build_static, feasible, latency_plan, plan_cost
import eams.simulate as sim


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def replay(sc, pc, mode='baseline', intervention='original', begin=72, end=75, region=0):
    st=build_static(sc); plans=[]; audit=[]
    local=copy(sc)
    if mode=='signal_last_known':
        local.carbon_obs=sc.carbon_obs.copy()
        local.carbon_obs[begin:end]=sc.carbon_obs[begin-1]
    class Recorder(Policy):
        def decide(self,t,lam,x_prev):
            self.st=st
            if mode=='region_outage' and begin<=t<end:
                elig=st.eligible.copy(); elig[:,:,region]=False
                cap=st.cap_work.copy(); cap[region]=0
                self.st=replace(st,eligible=elig,cap_work=cap)
            lat=latency_plan(lam,local,self.st)
            budget=pc.cost_budget_mult*plan_cost(lat,lam,self.st.cost_req)
            if mode=='signal_latency_fallback' and begin<=t<end:
                x=lat; info=dict(solver='signal_fallback',solve_ms=0.,fallback=False,held=False,budget_relaxed=False)
            else:
                # At restoration force a solve. Reset means omit movement penalty
                # for this solve only; retain actual prior plan for hysteresis/churn.
                old=self.pc
                if mode!='baseline' and t==end and intervention!='original':
                    self.pc=replace(old,lp_every=1,switch_penalty=0. if intervention=='reset' else old.switch_penalty)
                try: x,info=super().decide(t,lam,x_prev)
                finally: self.pc=old
            if not feasible(x,lam,local,self.st,None,tol=1e-5): raise RuntimeError(f'invalid hard allocation at {t}')
            if mode=='region_outage' and begin<=t<end and np.any(np.abs(x[:,:,region])>1e-8): raise RuntimeError('outage traffic')
            plans.append(x.copy()); audit.append(plan_cost(x,lam,self.st.cost_req)>budget*(1+1e-6))
            return x,info
    old=sim.Policy; sim.Policy=Recorder
    try: summary,trace,_=sim.run_policy(pc,local,st)
    finally: sim.Policy=old
    summary['budget_exceed_epochs']=int(sum(audit)); summary['slo_viol_cell_pct']=100*trace.viol_cells.sum()/trace.cells.sum()
    summary['matched_valid']=bool(not any(audit) and not trace.overload.any() and not trace.viol_cells.any() and not trace.budget_relaxed.any() and not trace.fallback.any())
    trace=trace.copy(); trace['budget_exceeded']=audit
    return summary,trace,np.stack(plans)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',default='configs/real_carboncast_constrained.yaml'); p.add_argument('--task',choices=['r4','r6','both'],default='both'); p.add_argument('--output',default='results/reviewer_r4_r6'); p.add_argument('--days',type=int,default=7); p.add_argument('--start',default='2021-01-01T00:00:00Z'); p.add_argument('--event-hour',type=int,default=72); p.add_argument('--gap-hours',type=int,default=3); p.add_argument('--region',default='oregon'); p.add_argument('--allow-demo',action='store_true'); a=p.parse_args()
    cfg=Path(a.config).resolve(); sc=load_scenario(cfg,{'start':a.start,'days':a.days,'epoch_minutes':60}); st=build_static(sc)
    if sc.carbon_source=='demo' and not a.allow_demo: p.error('demo only for smoke tests')
    begin=a.event_hour; end=begin+a.gap_hours
    if a.task!='r6' and not (0<begin<end<=sc.T-3): p.error('need pre-event and >=3 post-event hours')
    region=[r.id for r in sc.regions].index(a.region)
    kw=dict(sc.meta['cfg']['policy']); kw.pop('extra',None)
    if 'weights' in kw: kw['weights']=tuple(kw['weights'])
    pc=PolicyConfig('EAMS','eams',**kw)
    if pc.cost_budget_mult is None: p.error('common cost budget required')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): p.error('choose empty output directory')
    carbon_path=cfg.parent.parent/sc.meta['cfg']['carbon'].get('csv','')
    manifest=dict(config=cfg.name,config_sha256=sha(cfg),script_sha256=sha(__file__),source_hashes={f.name:sha(f) for f in sorted((cfg.parent.parent/'eams').glob('*.py'))},carbon_sha256=sha(carbon_path) if carbon_path.is_file() else None,carbon_source=sc.carbon_source,start=str(sc.index[0]),epochs=sc.T,seed=sc.meta['cfg']['workload'].get('seed'),task=a.task,event_hour=begin,gap_hours=a.gap_hours,region=a.region,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,policy_settings=kw,reset='At restoration force LP and set movement penalty to zero for one solve; keep hysteresis, estimator and actual previous weights; force-only comparator retains penalty.',trigger='Disable carbon-change trigger using infinity; scheduled and feasibility-triggered solves retained. Every-hour comparator retains estimator and hysteresis.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    rows=[]; timeline=[]
    for pen in (.2,.5):
        base=replace(pc,switch_penalty=pen)
        print(f'gamma={pen} baseline',flush=True)
        s0,t0,x0=replay(sc,base)
        if a.task in ('r6','both'):
            for label,conf in [('original',base),('no_carbon_trigger',replace(base,lp_trigger_rel=float('inf'))),('every_epoch',replace(base,lp_every=1))]:
                print(f'R6 {pen} {label}',flush=True)
                s,t,x=(s0,t0,x0) if label=='original' else replay(sc,conf)
                rows.append(dict(task='R6',penalty=pen,mode='baseline',intervention=label,**s))
                t.to_csv(out/f'r6_{pen}_{label}_trace.csv')
        if a.task in ('r4','both'):
            for mode in ('signal_latency_fallback','signal_last_known','region_outage'):
                for intervention in ('original','force_only','reset'):
                    print(f'R4 {pen} {mode} {intervention}',flush=True)
                    s,t,x=replay(sc,base,mode,intervention,begin,end,region)
                    tv=.5*(np.abs(x-x0)*sc.demand_rps[...,None]).sum(axis=(1,2,3))/np.maximum(sc.demand_rps.sum(axis=(1,2)),1e-12)
                    delta=t.carbon_g.to_numpy()-t0.carbon_g.to_numpy()
                    assert np.allclose(tv[:begin],0,atol=1e-8) and np.allclose(delta[:begin],0,atol=1e-6), 'pre-event mismatch'
                    rec=next((i-end for i in range(end,sc.T-2) if np.all(tv[i:i+3]<=.01)),None)
                    rows.append(dict(task='R4',penalty=pen,mode=mode,intervention=intervention,baseline_kg=s0['carbon_kg'],during_delta_kg=delta[begin:end].sum()/1000,post_delta_kg=delta[end:].sum()/1000,total_delta_kg=delta.sum()/1000,recovery_hours=rec,recovery_censored=rec is None,final_distance_pct=100*tv[-1],**s))
                    t=t.copy(); t['route_tv_vs_baseline']=tv; t['delta_carbon_g']=delta; t['cumulative_delta_kg']=np.cumsum(delta)/1000
                    t.to_csv(out/f'r4_{pen}_{mode}_{intervention}_trace.csv')
    df=pd.DataFrame(rows); df.to_csv(out/'summary.csv',index=False)
    print(df[[c for c in ['task','penalty','mode','intervention','carbon_kg','route_changes','lp_runs','post_delta_kg','recovery_hours','recovery_censored','matched_valid'] if c in df]].to_string(index=False))
    print('Output:',out)

if __name__=='__main__': main()
