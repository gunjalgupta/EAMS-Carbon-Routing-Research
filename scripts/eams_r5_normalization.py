#!/usr/bin/env python3
"""R5: hold normalization eligibility at original capacity; preserve actual LP constraints."""
import argparse, hashlib, inspect, json, platform
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import scipy
import eams.policies as pol
import eams.simulate as sim
from eams.scenario import load_scenario
from eams_capacity_carbon_regimes import scenario, atomic_csv

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def scale(lam,c,sc,mask):
    u,s,r=np.where(mask); w=lam[u,s]
    return float(np.sum(w*sc.energy_kwh_per_req[s]*sc.pue[r]*c[r])/max(w.sum(),1e-12))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/real_carboncast_constrained.yaml'); p.add_argument('--days',type=int,default=365); p.add_argument('--start',default='2021-01-01T00:00:00Z'); p.add_argument('--output',default='results/reviewer_r5_normalization'); p.add_argument('--reference',default='artifacts/research_runs/capacity_carbon_regimes/all_runs.csv'); p.add_argument('--reference-manifest',default='artifacts/research_runs/capacity_carbon_regimes/manifest.json'); p.add_argument('--allow-demo',action='store_true'); p.add_argument('--resume',action='store_true'); a=p.parse_args()
    cfg=Path(a.config).resolve(); base=load_scenario(cfg,{'start':a.start,'days':a.days,'epoch_minutes':60}); ref=pol.build_static(base); original=pol.solve_lp
    src=inspect.getsource(original)
    for token in ['mean_g_per_req = carbon_coef.sum() / max(lam_v.sum(), 1e-12)','eta = switch_penalty * mean_g_per_req','carbon_coef = lam_v * sc.energy_kwh_per_req[s_i] * sc.pue[r_i] * c_hat[r_i]']:
        if token not in src: raise RuntimeError('LP normalization implementation differs; inspect before running: '+token)
    if base.carbon_source=='demo' and not a.allow_demo: raise RuntimeError('Demo data not allowed')
    kw=dict(base.meta['cfg']['policy']); kw.pop('extra',None)
    if 'weights' in kw: kw['weights']=tuple(kw['weights'])
    pc=pol.PolicyConfig('EAMS','eams',**kw)
    if pc.cost_budget_mult is None: raise RuntimeError('Matched cost budget required')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); mf=out/'manifest.json'; cp=cfg.parent.parent/base.meta['cfg']['carbon'].get('csv',''); rp=Path(a.reference)
    if not rp.is_file() and not a.allow_demo: raise RuntimeError('Missing original capacity summary')
    old=pd.read_csv(rp) if rp.is_file() else None
    manifest=dict(config=cfg.name,config_sha256=sha(cfg),script_sha256=sha(__file__),helper_sha256=sha(inspect.getfile(scenario)),source_hashes={f.name:sha(f) for f in Path(inspect.getfile(pol)).parent.glob('*.py')},carbon_sha256=sha(cp) if cp.is_file() else None,reference_sha256=sha(rp) if rp.is_file() else None,carbon_source=base.carbon_source,start=a.start,days=a.days,epochs=base.T,seed=base.meta['cfg']['workload'].get('seed'),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,design='Reference eligibility mask at 1x capacity; recompute normalization using current demand and controller estimate on reference mask. Actual LP feasibility mask and all other mechanisms unchanged. Not constant eta across time or policies.')
    rm=Path(a.reference_manifest)
    if not a.allow_demo:
        if not rm.is_file(): raise RuntimeError('Missing original capacity experiment manifest')
        prior=json.loads(rm.read_text())
        for key in ('config_sha256','source_hashes','carbon_sha256','carbon_source','start','days','epochs','seed'):
            if prior.get(key)!=manifest.get(key): raise RuntimeError('Original capacity experiment differs: '+key)
        if prior['targets']!=['oregon','stockholm'] or prior['fixed_demand'] or prior['script_sha256']!=manifest['helper_sha256']:
            raise RuntimeError('Original capacity experiment design/helper differs')
        if not set(('oregon','stockholm')) <= {r.id for r in base.regions}: raise RuntimeError('Missing target regions')
        manifest['reference_manifest_sha256']=sha(rm)
    if mf.exists():
        if not a.resume or json.loads(mf.read_text())!=manifest: raise RuntimeError('Resume requires identical manifest')
    else:
        if any(out.iterdir()): raise RuntimeError('Choose empty output directory')
        mf.write_text(json.dumps(manifest,indent=2)+'\n')
    rows=[]
    for cap in (.5,1.,2.,4.):
        sc=scenario(base,cap,1.,['oregon','stockholm'],False); st=pol.build_static(sc)
        for conf in [replace(pc,name='EAMS 0.20',switch_penalty=.2),replace(pc,name='Simple LP 0.20',kind='eams_lp',estimator='last',hysteresis_rel=0.,switch_penalty=.2)]:
            tag=f'cap_{cap:g}_{conf.name.replace(" ","_")}'; done=out/(tag+'_summary.csv'); tr=out/(tag+'_trace.csv'); au=out/(tag+'_normalization.csv')
            if done.exists():
                row=pd.read_csv(done).iloc[0].to_dict()
                if sha(tr)!=row['trace_sha256'] or sha(au)!=row['audit_sha256']: raise RuntimeError('Checkpoint checksum mismatch')
                rows.append(row); continue
            audit=[]; epoch_audit=[]; current_epoch=[None]
            class AuditedPolicy(pol.Policy):
                def decide(self,t,lam,x_prev):
                    current_epoch[0]=t
                    x,info=super().decide(t,lam,x_prev)
                    lat=pol.latency_plan(lam,self.sc,self.st)
                    budget=self.pc.cost_budget_mult*pol.plan_cost(lat,lam,self.st.cost_req)
                    cost=pol.plan_cost(x,lam,self.st.cost_req)
                    epoch_audit.append(dict(epoch=t,budget_exceeded=cost>budget*(1+1e-6),hard_feasible=pol.feasible(x,lam,self.sc,self.st,None,tol=1e-5)))
                    return x,info
            def controlled(lam,c_hat,x_prev,sc,st,budget,switch_penalty,latency_weight=0.):
                actual=scale(lam,c_hat,sc,st.eligible); target=scale(lam,c_hat,sc,ref.eligible)
                if actual<=0 and target>0 and switch_penalty>0: raise RuntimeError('Cannot rescale zero normalization')
                ratio=target/actual if actual>0 else 1.
                adjusted=switch_penalty*ratio
                audit.append(dict(epoch=current_epoch[0],original_scale=actual,reference_scale=target,scale_ratio=ratio,original_eta=switch_penalty*actual,controlled_eta=adjusted*actual,reference_eta=switch_penalty*target))
                np.testing.assert_allclose(adjusted*actual,switch_penalty*target,rtol=1e-12,atol=1e-15)
                return original(lam,c_hat,x_prev,sc,st,budget,adjusted,latency_weight)
            print(tag,flush=True); pol.solve_lp=controlled; old_policy=sim.Policy; sim.Policy=AuditedPolicy
            try: s,t,_=sim.run_policy(conf,sc,st)
            finally: pol.solve_lp=original; sim.Policy=old_policy
            assert len(epoch_audit)==len(t)==sc.T
            ea=pd.DataFrame(epoch_audit); t=t.assign(budget_exceeded=ea.budget_exceeded.to_numpy(),hard_feasible=ea.hard_feasible.to_numpy())
            s['budget_exceed_epochs']=int(ea.budget_exceeded.sum()); s['hard_infeasible_epochs']=int((~ea.hard_feasible).sum())
            s.update(capacity_multiplier=cap,eligible_routes=int(st.eligible.sum()),reference_routes=int(ref.eligible.sum()),capacity_exceed_epochs=int((t.util_max>sc.rho_max+1e-7).sum()),slo_viol_cell_pct=100*t.viol_cells.sum()/t.cells.sum())
            s['strict_checks_pass']=bool(not any(s[k] for k in ['capacity_exceed_epochs','slo_viol_cell_pct','overload_epochs','budget_relaxed','fallbacks','budget_exceed_epochs','hard_infeasible_epochs']))
            aa=pd.DataFrame(audit); s.update(scale_ratio_min=aa.scale_ratio.min(),scale_ratio_mean=aa.scale_ratio.mean(),scale_ratio_max=aa.scale_ratio.max())
            if old is not None:
                if not old[(old.capacity_multiplier==cap)&(old.carbon_multiplier==1)&(old.policy.isin([conf.name,'Static-best']))].strict_checks_pass.all(): raise RuntimeError('Original comparison invalid')
                q=old[(old.capacity_multiplier==cap)&(old.carbon_multiplier==1)&(old.policy==conf.name)].iloc[0]
                s.update(original_carbon_kg=q.carbon_kg,original_route_changes=q.route_changes,original_lp_runs=q.lp_runs,original_strict_checks_pass=q.strict_checks_pass,carbon_delta_kg=s['carbon_kg']-q.carbon_kg,route_changes_delta=s['route_changes']-q.route_changes,static_kg=old[(old.capacity_multiplier==cap)&(old.carbon_multiplier==1)&(old.policy=='Static-best')].iloc[0].carbon_kg)
                s['incremental_kg']=s['static_kg']-s['carbon_kg'] if s['strict_checks_pass'] else np.nan
                s['original_incremental_kg']=s['static_kg']-s['original_carbon_kg']
                if cap==1:
                    np.testing.assert_allclose(s['carbon_kg'],q.carbon_kg,rtol=1e-8,atol=1e-7)
                    assert s['route_changes']==q.route_changes and s['lp_runs']==q.lp_runs
            atomic_csv(t.reset_index(),tr); atomic_csv(aa,au); s.update(trace_sha256=sha(tr),audit_sha256=sha(au)); atomic_csv(pd.DataFrame([s]),done); rows.append(s)
    df=pd.DataFrame(rows); atomic_csv(df,out/'all_runs.csv'); print(df[['capacity_multiplier','policy','carbon_kg','route_changes','lp_runs','scale_ratio_mean','strict_checks_pass']].to_string(index=False))
if __name__=='__main__': main()
