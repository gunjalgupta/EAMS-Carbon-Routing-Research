#!/usr/bin/env python3
"""R32–R34: annual paired experiments. Run from repository root.
Reconstructed from tracked simulator and prior experiment descriptions; first
reproduce the frozen ladder before interpreting new results. No source edits.
"""
import argparse, hashlib, json, platform
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from eams.scenario import load_scenario
from eams.policies import (Policy, PolicyConfig, build_static, greedy_fill,
                           latency_plan, feasible, plan_cost, InfeasibleRoutingError)
import eams.simulate as sim
from eams_capacity_carbon_regimes import scenario, atomic_csv
from independent_workload import alternate_demand

HIST='Historical-mean LP'; RETRO='Mean-carbon LP'; LAG='Lagged-carbon LP'
STATIC='Static-best'; ORACLE='Oracle'; PRIOR='Fixed-priority spillover (guarded)'
ROOT=Path(__file__).resolve().parent.parent

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(obj,p):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); tmp.replace(p)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=['all','r32','r33','r34'],default='all')
    p.add_argument('--config',default='configs/real_carboncast_constrained.yaml')
    p.add_argument('--output',default='results/reviewer_r32_r34')
    p.add_argument('--recompute-baselines',action='store_true',help='Recompute Task 16 baselines instead of using archived traces')
    p.add_argument('--smoke',action='store_true',help='24-hour pipeline check with synthetic carbon; never publication data')
    a=p.parse_args(); cfg=Path(a.config).resolve(); out=Path(a.output)
    if a.smoke: out=out/'smoke'
    out.mkdir(parents=True,exist_ok=True)
    overrides={'start':'2021-01-01T00:00:00Z','days':1 if a.smoke else 365,'epoch_minutes':60,'workload':{'seed':7}}
    if a.smoke: overrides['carbon']={'source':'demo'}
    base=load_scenario(cfg,overrides); ids=[r.id for r in base.regions]
    if not a.smoke and (base.T!=8760 or base.carbon_source!='processed_csv'): raise ValueError('Expected annual CarbonCast scenario')
    budget=base.meta['cfg']['policy']['cost_budget_mult']; retro=base.carbon_true.mean(axis=0)
    cp=cfg.parent.parent/base.meta['cfg']['carbon']['csv']
    if a.smoke: hist=retro*1.05
    else:
        raw=pd.read_csv(cp,index_col=0); raw.index=pd.to_datetime(raw.index,utc=True)
        if raw.index.has_duplicates: raise ValueError('Duplicate carbon timestamps')
        for year in [2020,2021]:
            idx=pd.date_range(f'{year}-01-01',f'{year+1}-01-01',freq='h',inclusive='left',tz='UTC')
            vals=raw.reindex(idx)[ids].to_numpy(float)
            if not np.isfinite(vals).all() or (vals<0).any(): raise ValueError(f'Incomplete or invalid {year} carbon; no imputation permitted')
            if year==2020: hist=vals.mean(axis=0)
            else: np.testing.assert_allclose(vals,base.carbon_true,rtol=1e-12,atol=1e-12)
    manifest=dict(config=digest(cfg),script=digest(__file__),carbon=None if a.smoke else digest(cp),source={str(f.relative_to(ROOT)):digest(f) for f in sorted(list((ROOT/'eams').glob('*.py'))+[ROOT/'independent_workload.py',ROOT/'scripts/eams_capacity_carbon_regimes.py'])},python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,seed=7,epochs=base.T,smoke=a.smoke,recompute_baselines=a.recompute_baselines,history='2020 full UTC calendar year',priority='2021 retrospective mean, greedy with latency fallback',budget=budget)
    mf=out/'manifest.json'
    if mf.exists() and json.loads(mf.read_text())!=manifest: raise ValueError('Checkpoint inputs changed: choose a fresh --output')
    dump(manifest,mf)
    atomic_csv(pd.DataFrame({'region':ids,'historical_2020':hist,'retrospective_2021':retro}),out/'carbon_means.csv')

    def run(sc,name,folder):
        folder.mkdir(parents=True,exist_ok=True); tag=name.split(' (')[0].replace(' ','_'); done=folder/(tag+'.json'); tensor=folder/(tag+'.npy')
        if done.exists():
            row=json.loads(done.read_text()); return row
        print(f'{folder.name}: {name}',flush=True)
        st=build_static(sc); signal=hist if name==HIST else retro if name in [RETRO,PRIOR] else None
        # Change controller inputs only; simulator retains true carbon for scoring.
        controller_sc=replace(sc,carbon_obs=np.broadcast_to(signal,sc.carbon_obs.shape).copy()) if signal is not None else sc
        kind='static_best' if name==STATIC else 'oracle' if name==ORACLE else 'eams_lp'
        pc=PolicyConfig(name,kind,estimator='last',hysteresis_rel=0,switch_penalty=0,cost_budget_mult=budget,latency_weight=0)
        alloc=[]; guard_count=0
        class Recorder(Policy):
            def __init__(self,pc,unused,st): super().__init__(pc,controller_sc,st)
            def decide(self,t,lam,x_prev):
                nonlocal guard_count
                if name==PRIOR:
                    lat=latency_plan(lam,sc,st); b=budget*plan_cost(lat,lam,st.cost_req)
                    score=np.broadcast_to((sc.energy_kwh_per_req[:,None]*sc.pue[None,:]*retro[None,:])[None],st.eligible.shape)
                    try: x=greedy_fill(score,lam,sc,st)
                    except InfeasibleRoutingError: x=None
                    bad=not feasible(x,lam,sc,st,b)
                    if bad: x=lat; guard_count+=1
                    info=dict(solver='greedy',solve_ms=0.,fallback=bad,held=False,budget_relaxed=False)
                else: x,info=super().decide(t,lam,x_prev)
                if not feasible(x,lam,sc,st,budget*plan_cost(latency_plan(lam,sc,st),lam,st.cost_req)): raise InfeasibleRoutingError(f'Hard constraint violation at epoch {t}')
                if name in [HIST,RETRO]: alloc.append(x.copy())
                return x,info
        old=sim.Policy; sim.Policy=Recorder
        try: row,trace,_=sim.run_policy(pc,sc,st)
        except InfeasibleRoutingError as e:
            row=dict(policy=name,status='infeasible',error=str(e),strict_checks_pass=False); dump(row,done); return row
        finally: sim.Policy=old
        row.update(status='completed',guard_activations=guard_count,capacity_exceed_epochs=int((trace.util_max>sc.rho_max+1e-7).sum()),max_util_pct=float(100*trace.util_max.max()))
        row['strict_checks_pass']=bool(row['slo_viol_cell_pct']<=1e-8 and all(row[k]==0 for k in ['overload_epochs','budget_relaxed','capacity_exceed_epochs']) and (name==PRIOR or row['fallbacks']==0))
        atomic_csv(trace.reset_index(),folder/(tag+'_trace.csv'))
        if alloc:
            tmp=tensor.with_suffix('.tmp');
            with tmp.open('wb') as f: np.save(f,np.stack(alloc))
            tmp.replace(tensor)
        dump(row,done); return row

    def archive(sc,cap,name,folder):
        if a.recompute_baselines or a.smoke: return run(sc,name,folder)
        d=ROOT/'artifacts/research_runs/capacity_carbon_regimes'/f'cap_{cap:g}_var_1'
        tab=pd.read_csv(d/'all_runs.csv'); q=tab[tab.policy==name]
        if len(q)!=1: raise ValueError('Missing unique Task 16 baseline')
        row=q.iloc[0].to_dict(); inp=pd.read_csv(d/'inputs.csv').set_index('region').loc[ids]
        for col,values in [('cores',sc.cores),('mean_original',sc.carbon_true.mean(0)),('sd_original',sc.carbon_true.std(0))]: np.testing.assert_allclose(inp[col],values,rtol=1e-9,atol=1e-9)
        if row['status']=='completed':
            tr=pd.read_csv(d/(name.replace(' ','_')+'_trace.csv'))
            np.testing.assert_array_equal(pd.to_datetime(tr.time,utc=True).asi8 if isinstance(pd.to_datetime(tr.time,utc=True),pd.DatetimeIndex) else pd.DatetimeIndex(pd.to_datetime(tr.time,utc=True)).asi8,sc.index.asi8)
            np.testing.assert_allclose(tr.requests,sc.demand_rps.sum((1,2))*sc.epoch_seconds,rtol=1e-10)
            np.testing.assert_allclose(tr.carbon_g.sum()/1000,row['carbon_kg'],rtol=1e-10)
            if not bool(row['strict_checks_pass']): raise ValueError('Archived baseline failed strict checks')
        if row['demand_mode']!='variable' or row['capacity_multiplier']!=cap or row['carbon_multiplier']!=1: raise ValueError('Baseline mismatch')
        row['baseline_source']=str(d); return row

    def capture(rows):
        q={r['policy']:r for r in rows}; records=[]
        for name in [HIST,LAG,PRIOR]:
            if name not in q: continue
            s,o,v=[q[n] for n in [STATIC,ORACLE,name]]
            valid=all(r.get('strict_checks_pass',False) and r.get('status')=='completed' for r in [s,o,v])
            if valid:
                den=s['carbon_kg']-o['carbon_kg']; num=s['carbon_kg']-v['carbon_kg']
            else: den=num=np.nan
            records.append(dict(policy=name,valid=valid,static_kg=s.get('carbon_kg'),oracle_kg=o.get('carbon_kg'),policy_kg=v.get('carbon_kg'),incremental_kg=num,oracle_gap_kg=den,remaining_to_oracle_kg=v.get('carbon_kg',np.nan)-o.get('carbon_kg',np.nan),capture_pct=100*num/den if valid and den>1e-8 else np.nan,small_denominator=bool(valid and den<1)))
        return records

    # Gate all new experiments on the already reported seed-7 ladder results.
    f=out/'original_1x'; reference=[archive(base,1,n,f) for n in [STATIC,ORACLE]]+[run(base,n,f) for n in [HIST,LAG,PRIOR]]
    capref=pd.DataFrame(capture(reference)).set_index('policy'); atomic_csv(pd.DataFrame(reference),f/'all_runs.csv'); atomic_csv(capref.reset_index(),f/'capture.csv')
    if not a.smoke:
        np.testing.assert_allclose(capref.loc[[HIST,LAG],'capture_pct'],[85.81,98.83],rtol=0,atol=.025,err_msg='Frozen capture ratios not reproduced: stop and recover exact earlier runner')
        np.testing.assert_allclose(capref.loc[PRIOR,'policy_kg'],410.536727,rtol=0,atol=.0001,err_msg='Frozen priority emissions not reproduced')
    if a.task in ['all','r32']:
        rows=[]; caps=[]
        for c in [.5,1,2,4]:
            sc=scenario(base,c,1,['oregon','stockholm'],False); f=out/f'capacity_{c:g}x'
            rr=reference[:4] if c==1 else [archive(sc,c,n,f) for n in [STATIC,ORACLE]]+[run(sc,n,f) for n in [HIST,LAG]]
            rows.extend(dict(r,capacity_multiplier=c) for r in rr); caps.extend(dict(r,capacity_multiplier=c) for r in capture(rr))
            atomic_csv(pd.DataFrame(rows),out/'r32_all_runs.csv'); atomic_csv(pd.DataFrame(caps),out/'r32_capture.csv')
    if a.task in ['all','r33']:
        sc=replace(base,demand_rps=alternate_demand(base)); np.testing.assert_allclose(sc.demand_rps.sum(),base.demand_rps.sum(),rtol=1e-12)
        rr=[]
        for n in [STATIC,PRIOR,HIST,LAG,ORACLE]:
            rr.append(run(sc,n,out/'bursty')); atomic_csv(pd.DataFrame(rr),out/'r33_all_runs.csv')
        atomic_csv(pd.DataFrame(capture(rr)),out/'r33_capture.csv')
    if a.task in ['all','r34']:
        f=out/'original_1x'; rr=[run(base,n,f) for n in [HIST,RETRO]]
        if not all(r['strict_checks_pass'] for r in rr): raise ValueError('R34 requires two strictly feasible policies')
        h=np.load(f/'Historical-mean_LP.npy'); r=np.load(f/'Mean-carbon_LP.npy'); delta=np.abs(h-r); tol=1e-8; demand=base.demand_rps
        st=build_static(base); result=dict(tolerance=tol,epochs=base.T,differing_epoch_fraction=float((delta>tol).any((1,2,3)).mean()),differing_variable_fraction=float((delta>tol).mean()),differing_eligible_variable_fraction=float((delta[:,st.eligible]>tol).mean()),max_abs_difference=float(delta.max()),demand_weighted_routing_distance=float(.5*(delta*demand[...,None]).sum()/demand.sum()),historical_kg=rr[0]['carbon_kg'],retrospective_kg=rr[1]['carbon_kg'])
        dump(result,out/'r34_equivalence.json'); region=[]
        for j,id in enumerate(ids):
            for name,x in [(HIST,h),(RETRO,r)]:
                w=x[:,:,:,j]*demand; util=(w*base.cpu_ms[None,None,:]).sum((1,2))/(base.cores[j]*1000)
                region.append(dict(region=id,policy=name,eligible_pairs=int(st.eligible[:,:,j].sum()),traffic_share=float(w.sum()/demand.sum()),mean_utilization=float(util.mean()),max_utilization=float(util.max()),nonzero_traffic_epochs=int((w.sum((1,2))>1e-8).sum())))
        atomic_csv(pd.DataFrame(region),out/'r34_regional_diagnostics.csv'); print(result,flush=True)
    print('Results:',out,flush=True)

if __name__=='__main__': main()
