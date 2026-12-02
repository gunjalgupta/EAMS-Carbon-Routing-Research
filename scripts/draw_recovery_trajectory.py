#!/usr/bin/env python3
"""Plot recorded recovery trajectories; no simulation or interpolation."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

POLICIES = ['EAMS 0.20','Simple LP 0.20','EAMS 0.50','Simple LP 0.50']
MODES = [('signal_latency_fallback','Missing signal + latency fallback'),('region_outage','Regional outage')]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('artifacts/research_runs/recovery/epoch_trajectories.csv'))
    p.add_argument('--output',type=Path,default=Path('results/reviewer_recovery/fig_recovery_trajectories.pdf'))
    a=p.parse_args(); d=pd.read_csv(a.input)
    cols=['policy','mode','epoch','time','phase','delta_carbon_g','cumulative_delta_kg_since_event','route_tv_vs_baseline']
    if not set(cols)<=set(d): raise ValueError('Missing required columns: '+str(set(cols)-set(d)))
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig, axes=plt.subplots(2,2,figsize=(7.0,4.0),sharex=True,constrained_layout=True)
    for j,(mode,title) in enumerate(MODES):
        for i,policy in enumerate(POLICIES):
            g=d[(d['mode']==mode)&(d.policy==policy)].sort_values('epoch')
            if len(g)!=168 or not np.array_equal(g.epoch.to_numpy(),np.arange(168)): raise ValueError(f'{mode}/{policy}: expected 168 unique hourly epochs')
            ts=pd.to_datetime(g.time,utc=True)
            if ts.iloc[0]!=pd.Timestamp('2021-01-01',tz='UTC') or not (ts.diff().iloc[1:]==pd.Timedelta(hours=1)).all(): raise ValueError('Expected original January 1–7, 2021 hourly experiment, not smoke data')
            if list(g.phase)!=['pre']*72+['during']*3+['post']*93: raise ValueError('Unexpected disruption window')
            delta=g.delta_carbon_g.to_numpy(); tv=g.route_tv_vs_baseline.to_numpy(); cum=g.cumulative_delta_kg_since_event.to_numpy()
            if not np.isfinite(np.r_[delta,tv,cum]).all() or (tv<0).any() or (tv>1+1e-8).any(): raise ValueError('Invalid measurements')
            if not np.allclose(delta[:72],0,atol=1e-6) or not np.allclose(tv[:72],0,atol=1e-8) or not np.allclose(cum,np.cumsum(np.where(g.epoch>=72,delta,0))/1000,atol=1e-8): raise ValueError('Inconsistent paired trace')
            x=g.epoch-72; keep=x>=-8
            color=['#0072B2','#0072B2','#D55E00','#D55E00'][i]; style=['-','--','-','--'][i]
            for ax,y in [(axes[0,j],cum),(axes[1,j],100*tv)]: ax.plot(x[keep],y[keep],color=color,ls=style,lw=1.35,label=policy)
            rec=next((k-75 for k in range(75,166) if (tv[k:k+3]<=.01).all()),None)
            print(f'{mode:25} {policy:15} during={delta[72:75].sum()/1000:+.6f} kg post={delta[75:].sum()/1000:+.6f} kg recovery={str(rec)+" h" if rec is not None else "censored"}')
        axes[0,j].set_title(title)
        axes[1,j].axhline(1,color='0.5',ls=':',lw=.8)
        axes[1,j].set_xlabel('Hours since disruption began')
        for ax in axes[:,j]:
            ax.axvspan(0,3,color='0.8',alpha=.45,zorder=0); ax.axvline(3,color='0.5',lw=.7); ax.axhline(0,color='0.7',lw=.5); ax.grid(axis='y',alpha=.2); ax.set_xlim(-8,95)
    axes[0,0].set_ylabel('Cumulative excess (kg CO₂e)'); axes[1,0].set_ylabel('Routing distance (%)')
    axes[0,0].legend(loc='upper left',fontsize=7,frameon=False,ncol=1)
    a.output.parent.mkdir(parents=True,exist_ok=True); fig.savefig(a.output); fig.savefig(a.output.with_suffix('.png'),dpi=300); plt.close(fig)
    print('Saved',a.output)
if __name__=='__main__': main()
