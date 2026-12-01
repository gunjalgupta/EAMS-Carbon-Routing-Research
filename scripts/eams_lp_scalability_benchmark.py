#!/usr/bin/env python3
"""Benchmark the *existing* EAMS LP solver on synthetic scaling instances.

Does not modify the optimizer, run CarbonCast experiments, or use actual deployment timings.
Run from project root: PYTHONPATH=. python3 scripts/eams_lp_scalability_benchmark.py
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
import numpy as np
import scipy
from eams.policies import Static, feasible, solve_lp

DEFAULT_CASES = [(3,3,10),(3,10,10),(5,20,10),(10,20,20),(10,50,10),(10,100,10)]

def make_case(U,S,R,seed):
    rng=np.random.default_rng(seed)
    cpu_ms=rng.choice([15.,25.,40.],size=S)
    lam=rng.uniform(0.2,2.0,size=(U,S))
    pue=rng.uniform(1.1,1.3,size=R)
    c_hat=rng.uniform(80,620,size=R)
    # Fully eligible synthetic case to control problem size and guarantee a
    # feasible uniform previous routing plan (a favorable case for the solver).
    eligible=np.ones((U,S,R),dtype=bool)
    cost_req=np.outer(cpu_ms / 1000.,rng.uniform(0.8,1.2,size=R))
    x_prev=np.full((U,S,R),1.0/R)
    total_work=float(np.sum(lam*cpu_ms))
    cap_work=np.full(R,1.5*total_work/R)
    sc=SimpleNamespace(U=U,S=S,R=R,cpu_ms=cpu_ms,
        energy_kwh_per_req=cpu_ms*8.0/(1000*3.6e6),pue=pue,
        carbon_true=c_hat[None,:],rtt_ms=rng.uniform(10,120,size=(U,R)))
    st=Static(eligible=eligible,no_eligible=np.zeros((U,S),dtype=bool),
        cap_work=cap_work,cost_req=cost_req,predicted_p95=np.zeros((U,S,R)))
    uniform_cost=float(np.einsum('usr,us,sr->',x_prev,lam,cost_req))
    budget=1.25*uniform_cost
    assert feasible(x_prev,lam,sc,st,budget)
    return lam,c_hat,x_prev,sc,st,budget

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='results/reviewer_lp_scalability')
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--switch-penalty',type=float,default=0.2)
    p.add_argument('--max-seconds-per-case',type=float,default=20.,help='Stop before next larger case if this case takes longer; cannot interrupt an in-flight solve')
    p.add_argument('--cases',nargs='*',help='Optional U,S,R values e.g. 3,3,10 10,50,10')
    args=p.parse_args()
    if args.repeats<1: p.error('repeats must be >=1')
    cases=[tuple(map(int,c.split(','))) for c in args.cases] if args.cases else DEFAULT_CASES
    if any(len(c)!=3 or min(c)<1 for c in cases):p.error('cases must be positive U,S,R triples')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).resolve()
    import eams.policies as pol
    policy_file=Path(pol.__file__).resolve()
    try:commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except Exception:commit='unknown'
    meta={'git_commit':commit,'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,
        'machine':platform.platform(),'processor':platform.processor(),'policy_file':str(policy_file),
        'policy_sha256':sha256(policy_file),'seed':args.seed,'repeats':args.repeats,
        'switch_penalty':args.switch_penalty,'max_seconds_per_case':args.max_seconds_per_case,
        'design':'Synthetic fully eligible routing instances; uniform feasible previous plan; 1.5x average regional CPU capacity; 1.25x previous-plan cost budget. Timing includes only SciPy HiGHS optimizer call, not problem construction, end-to-end routing or network actuation.',
        'cases':cases}
    (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    raw=[]; summaries=[]
    for j,(U,S,R) in enumerate(cases):
        lam,c_hat,x_prev,sc,st,budget=make_case(U,S,R,args.seed+j)
        # Warm-up to avoid conflating solver first-call initialization with steady state.
        warm_x,warm_info=solve_lp(lam,c_hat,x_prev,sc,st,budget,args.switch_penalty)
        if warm_x is None:
            print(f'ERROR warm-up infeasible at {U}x{S}x{R}: {warm_info}',flush=True)
            break
        wall=[];solver=[];statuses=[];memory=[]
        for i in range(args.repeats):
            t0=time.perf_counter()
            x,info=solve_lp(lam,c_hat,x_prev,sc,st,budget,args.switch_penalty)
            elapsed=(time.perf_counter()-t0)*1000
            valid=x is not None and feasible(x,lam,sc,st,budget)
            row={'U':U,'S':S,'R':R,'routing_candidates':U*S*R,'repeat':i+1,
                 'lp_variables':info['n_vars'],'lp_constraints':info['n_cons'],
                 'optimizer_ms':float(info['solve_ms']),'end_to_end_solve_lp_ms':float(elapsed),
                 'success':bool(valid),'solver_status':int(info['status'])}
            raw.append(row);wall.append(elapsed);solver.append(float(info['solve_ms']));statuses.append(valid)
            print(f'{U}x{S}x{R} repeat {i+1}: nvars={info["n_vars"]} constraints={info["n_cons"]} HiGHS={info["solve_ms"]:.2f} ms valid={valid}',flush=True)
            if not valid:break
        summary={'U':U,'S':S,'R':R,'routing_candidates':U*S*R,
                 'lp_variables':int(raw[-1]['lp_variables']),'lp_constraints':int(raw[-1]['lp_constraints']),
                 'samples':len(solver),'successful':all(statuses),'optimizer_ms_median':statistics.median(solver),
                 'optimizer_ms_min':min(solver),'optimizer_ms_max':max(solver),
                 'end_to_end_ms_median':statistics.median(wall)}
        summaries.append(summary)
        write_csv(out/'raw_runs.csv',raw)
        write_csv(out/'summary.csv',summaries)
        if not all(statuses) or max(wall)/1000 > args.max_seconds_per_case:
            print('Stopping before the next case (failure or per-case time limit exceeded).',flush=True)
            break
    print('\nSUMMARY')
    for r in summaries:
        print(f'{r["U"]}x{r["S"]}x{r["R"]}: {r["routing_candidates"]} candidates, {r["lp_variables"]} LP vars, median HiGHS {r["optimizer_ms_median"]:.2f} ms, valid={r["successful"]}')
    print(f'Wrote {out}/summary.csv, raw_runs.csv, manifest.json')

def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__':main()
