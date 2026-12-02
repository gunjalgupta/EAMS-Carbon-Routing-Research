#!/usr/bin/env python3
"""Replay nominal routing once per policy, then evaluate uniform unobserved RTT offsets.
Seven-day default matches the headroom audit; no optimizer sees perturbed RTT.
"""
import argparse, json, hashlib
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
from eams.scenario import load_scenario
from eams.policies import Policy, PolicyConfig, build_static
from eams.latency import region_queue_state, mixture_quantile, tail_single


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/real_carboncast_constrained.yaml')
    p.add_argument('--days',type=int,default=7)
    p.add_argument('--start',default='2021-01-01T00:00:00Z')
    p.add_argument('--out',default='results/reviewer_latency_stress')
    p.add_argument('--allow-demo',action='store_true')
    a=p.parse_args()
    if a.days<1: p.error('days must be positive')
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.csv').exists(): p.error('Choose a fresh output directory')
    sc=load_scenario(a.config,{'start':a.start,'days':a.days,'epoch_minutes':60})
    if sc.carbon_source=='demo' and not a.allow_demo: p.error('Demo is smoke-test only')
    st=build_static(sc)
    opts=dict(sc.meta['cfg'].get('policy',{}))
    if 'weights' in opts: opts['weights']=tuple(opts['weights'])
    pc=PolicyConfig('EAMS','eams',**opts)
    policies=[PolicyConfig('Latency-only','latency_only'),PolicyConfig('Static-best','static_best',cost_budget_mult=pc.cost_budget_mult),replace(pc,name='EAMS 0.20',switch_penalty=.2),replace(pc,name='EAMS 0.50',switch_penalty=.5),replace(pc,name='Simple LP 0.20',kind='eams_lp',estimator='last',hysteresis_rel=0.,switch_penalty=.2),replace(pc,name='Oracle',kind='oracle',switch_penalty=0)]
    rows=[]
    for config in policies:
        print(config.name,flush=True)
        pol=Policy(config,sc,st); prev=None
        for t,lam in enumerate(sc.demand_rps):
            x,info=pol.decide(t,lam,prev)
            work=np.einsum('usr,us,s->r',x,lam,sc.cpu_ms)
            rate=np.einsum('usr,us->r',x,lam)
            C,theta,ov=region_queue_state(work,rate,sc.cores)
            if ov.any(): raise RuntimeError('Nominal overload; uniform quantile translation not valid')
            rtt=np.broadcast_to(sc.rtt_ms[:,None,:],x.shape)
            nu=np.broadcast_to((1/sc.cpu_ms)[None,:,None],x.shape)
            cb,th,ob=[np.broadcast_to(v[None,None,:],x.shape) for v in (C,theta,ov)]
            q=mixture_quantile(.95,x,rtt,cb,th,nu,ob)
            if not np.isfinite(q).all() or (q>=19999).any(): raise RuntimeError('Invalid nominal quantile')
            weights=lam*sc.epoch_seconds
            for delta in (0,5,10,20):
                margin=sc.slo_ms[None,:]-q-delta
                tails=(x*tail_single(sc.slo_ms[None,:,None],rtt+delta,cb,th,nu,ob)).sum(-1)
                rows.append(dict(policy=config.name,epoch=t,rtt_offset_ms=delta,cells=margin.size,viol_cells=int((margin < -1e-6).sum()),requests=weights.sum(),viol_requests=(tails*weights).sum(),min_headroom_ms=margin.min(),weighted_headroom_sum=(margin*weights).sum(),fallback=int(info['fallback']),budget_relaxed=int(info['budget_relaxed'])))
            prev=x.copy()
    raw=pd.DataFrame(rows)
    summary=[]
    for (name,d),g in raw.groupby(['policy','rtt_offset_ms'],sort=False):
        summary.append(dict(policy=name,rtt_offset_ms=d,epochs=len(g),slo_viol_cell_pct=100*g.viol_cells.sum()/g.cells.sum(),slo_viol_req_pct=100*g.viol_requests.sum()/g.requests.sum(),min_headroom_ms=g.min_headroom_ms.min(),weighted_headroom_ms=g.weighted_headroom_sum.sum()/g.requests.sum(),fallbacks=g.fallback.sum(),budget_relaxed=g.budget_relaxed.sum()))
    s=pd.DataFrame(summary)
    for _,g in s.groupby('policy'):
        g=g.sort_values('rtt_offset_ms'); assert (np.diff(g.slo_viol_cell_pct)>=-1e-8).all() and (np.diff(g.slo_viol_req_pct)>=-1e-8).all()
    raw.to_csv(out/'epoch_stress.csv',index=False); s.to_csv(out/'summary.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(config=Path(a.config).name,config_sha256=hashlib.sha256(Path(a.config).read_bytes()).hexdigest(),start=str(sc.index[0]),end=str(sc.index[-1]),epochs=sc.T,carbon_source=sc.carbon_source,design='Uniform additive RTT error on all routes during evaluation only; nominal policy replay, fixed queue and routing per epoch; analytical model, not physical measurement'),indent=2))
    print(s.round(4).to_string(index=False))
if __name__=='__main__': main()
