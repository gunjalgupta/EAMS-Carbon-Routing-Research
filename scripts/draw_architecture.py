from pathlib import Path
import shutil,re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image,ImageDraw,ImageFont
f=Path('results/reviewer_final_figures'); f.mkdir(parents=True,exist_ok=True)
# compact landscape architecture; explicit bypass and failure paths
fig,ax=plt.subplots(figsize=(7.1,2.65)); ax.set_xlim(0,14); ax.set_ylim(0,5.2); ax.axis('off')
def node(x,y,w,h,s,c='#edf2f7'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.05',facecolor=c,edgecolor='#42566b',linewidth=.7)); ax.text(x+w/2,y+h/2,s,ha='center',va='center',fontsize=6.2)
def arrow(a,b): ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=.8,color='#42566b',shrinkA=0,shrinkB=0))
ax.text(.1,5.05,'CONTROL PLANE • hourly epochs',fontsize=8,weight='bold')
node(.2,3.7,2.3,.85,'Lagged carbon\nEMA smoothing');node(.2,2.55,2.3,.85,'Demand, RTT, cores\nSLO, budget, health');node(3.1,3.7,2.15,.85,'Solve trigger\nSchedule / signal /\nfeasibility');node(5.85,3.7,2.15,.85,'Constrained LP\n+ switching penalty','#e1eef8');node(8.6,3.7,2.3,.85,'Verify candidate\nHysteresis if old\nplan feasible','#e1eef8');node(11.5,3.7,2.25,.85,'Validated plan\nAccept / retain /\nfallback','#e1f3e9');node(8.6,2.45,2.3,.65,'No feasible plan:\nexplicit error','#f9e8e4');node(5.85,2.45,2.15,.65,'Previous plan');
for a,b in [((2.5,4.125),(3.1,4.125)),((2.5,2.98),(3.1,3.85)),((5.25,4.125),(5.85,4.125)),((8,4.125),(8.6,4.125)),((10.9,4.125),(11.5,4.125)),((9.75,3.7),(9.75,3.1)),((6.92,3.1),(6.92,3.7)),((8,2.78),(8.6,3.85)),((5.85,2.78),(4.3,3.7))]:arrow(a,b)
ax.plot([12.65,12.65,6.92],[3.7,2.22,2.22],color='#42566b',lw=.8);arrow((6.92,2.22),(6.92,2.45)); ax.text(11.7,2.29,'state update',fontsize=6.5,ha='center');ax.plot([4.15,4.15,11.2],[4.55,4.8,4.8],lw=.7,color='#42566b');arrow((11.2,4.8),(12.0,4.55));ax.text(7.4,4.84,'no solve: retain feasible plan',fontsize=7,ha='center')
ax.axhline(2.05,color='#82909d',ls='--',lw=.8);ax.text(.1,1.72,'DATA PLANE • request-time forwarding',fontsize=8,weight='bold');node(.5,.55,2.8,.7,'User requests');node(5.0,.55,3.4,.7,'Istio / ingress\nWeighted forwarding','#e1eef8');node(10.1,.55,3.4,.7,'Regional replicas','#e1f3e9');arrow((3.3,.9),(5,.9));arrow((8.4,.9),(10.1,.9));ax.plot([12.65,13.9,13.9,6.7],[3.7,3.7,1.55,1.55],color='#42566b',lw=.8);arrow((6.7,1.55),(6.7,1.25));ax.text(10,1.63,'validated weights',fontsize=7,ha='center');fig.savefig(f/'architecture.pdf',bbox_inches='tight',pad_inches=.06);plt.close(fig)
