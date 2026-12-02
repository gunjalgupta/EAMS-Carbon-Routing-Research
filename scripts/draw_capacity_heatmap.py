import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('results/reviewer_capacity_carbon_regimes/adaptive_gaps.csv'));p.add_argument('--output',type=Path,default=Path('results/reviewer_capacity_carbon_regimes/capacity_regimes'));a=p.parse_args()
d=pd.read_csv(a.input); caps=[.5,1,2,4]; vs=[0,.5,1,1.5,2]; names=['EAMS 0.20','Simple LP 0.20','Oracle']; assert len(d)==60 and not d.duplicated(['capacity_multiplier','carbon_multiplier','policy']).any(); assert d.comparison_valid.all(); assert set(d.policy)==set(names)
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
fig,axs=plt.subplots(1,3,figsize=(7.1,2.65),layout='constrained'); norm=Normalize(0,100)
for i,(ax,name) in enumerate(zip(axs,names)):
 z=d[d.policy==name].pivot(index='capacity_multiplier',columns='carbon_multiplier',values='incremental_kg').reindex(index=caps,columns=vs).to_numpy(); assert np.isfinite(z).all(); im=ax.imshow(z,cmap='viridis',norm=norm,aspect='auto'); ax.set_title(f'({chr(97+i)}) {name}',fontsize=10);ax.set_xticks(range(5),[f'{v:g}' for v in vs]);ax.set_yticks(range(4),[f'{v:g}' for v in caps] if i==0 else ['']*4); ax.set_xlabel('Nominal carbon variability (×)',fontsize=8)
 if i==0:ax.set_ylabel('Clean-region capacity (×)',fontsize=8)
 for y,x in np.ndindex(z.shape):ax.text(x,y,f'{z[y,x]:.1f}',ha='center',va='center',fontsize=8,color='white' if z[y,x]<52 else 'black')
 ax.add_patch(plt.Rectangle((1.5,.5),1,1,fill=False,edgecolor='white',linewidth=1.6,linestyle='--'))
 ax.tick_params(length=0)
fig.colorbar(im,ax=axs,shrink=.86,pad=.025,label='Incremental savings (kg CO₂e/year)');a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output.with_suffix('.pdf'),bbox_inches='tight');fig.savefig(a.output.with_suffix('.png'),dpi=300,bbox_inches='tight')
