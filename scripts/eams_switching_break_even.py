"""Postprocess annual results; no simulator or additional experiments required."""
import argparse,itertools,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def run(policies,out):
    out.mkdir(parents=True,exist_ok=True)
    def cost(p,h): return p[1]+p[2]*h/1000
    pairs=[]
    for a,b in itertools.combinations(policies,2):
        if a[2]==b[2]: continue
        h=1000*(b[1]-a[1])/(a[2]-b[2])
        if h>=0: pairs.append((a[0],b[0],h))
    cuts=sorted({0.,*[p[2] for p in pairs]})
    intervals=[]
    for lo,hi in zip(cuts,cuts[1:]+[float('inf')]):
        mid=(lo+hi)/2 if np.isfinite(hi) else lo+1
        winner=min(policies,key=lambda p:cost(p,mid))[0]
        if intervals and intervals[-1][2]==winner: intervals[-1]=(intervals[-1][0],hi,winner)
        else: intervals.append((lo,hi,winner))
    for name,header,rows in [('pairwise_break_even.csv',['policy_a','policy_b','overhead_g_per_change_epoch'],pairs),('optimal_intervals.csv',['lower_g','upper_g','policy'],intervals),('annual_inputs.csv',['policy','carbon_kg','route_changes'],policies)]:
        with (out/name).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(header);w.writerows(rows)
    x=np.linspace(0,40,401)
    fig,ax=plt.subplots(figsize=(6.8,3.4))
    winners={p[2] for p in intervals}
    for p in policies:
        if p[0] in ('Latency-only','EAMS-greedy'): continue
        ax.plot(x,cost(p,x),label=p[0],lw=1.3,alpha=1 if p[0] in winners else .5,ls='-' if p[0] in winners else '--')
    ax.plot(x,np.min([cost(p,x) for p in policies],axis=0),color='black',lw=2.5,label='Lower envelope')
    ax.set(xlabel='Hypothetical emissions per change epoch (g CO₂e)',ylabel='Annual adjusted emissions (kg CO₂e)',ylim=(400,455),xlim=(0,40))
    ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(out/'switching_break_even.pdf');plt.close(fig)
    for lo,hi,p in intervals: print(f'{lo:.4f} – {hi:.4f} g: {p}')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--annual',type=Path,default=Path('artifacts/research_runs/annual_simple_lp/annual_comparison.csv'));ap.add_argument('--original',type=Path,default=Path('artifacts/research_runs/verification/annual_reproduced.csv'));ap.add_argument('--out',type=Path,default=Path('results/reviewer_switching_break_even'));args=ap.parse_args()
    policies={}
    for path in (args.original,args.annual):
        with path.open(newline='') as f:
            for row in csv.DictReader(f):
                name=row['policy']; c=float(row['carbon_kg']); n=int(float(row['route_changes'])); assert np.isfinite(c) and c>=0 and n>=0
                policies[name]=(name,c,n)
    expected={'Latency-only','Carbon-only','Static-best','EAMS-greedy','EAMS 0.50','EAMS 0.20','Simple LP 0.50','Simple LP 0.20','Oracle'}
    if set(policies)!=expected: raise ValueError(f'Expected nine annual policies, got {list(policies)}')
    run(list(policies.values()),args.out)
