import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def draw(root):
    root=Path(root)
    a=json.loads((root/'all_models_three_seed_summary.json').read_text())
    keys=['M0','M1','M2','O1']
    labels=['Physics only','Pure neural','Hybrid','Oracle form']
    y=[a[x]['position_rmse_mean'] for x in keys]
    s=[a[x]['position_rmse_sd'] for x in keys]
    fig,ax=plt.subplots(figsize=(8,4.7))
    ax.bar(labels,y,yerr=s,capsize=4,alpha=.8)
    ax.set_yscale('log');ax.set_ylabel('Position RMSE at 30 steps (log scale)')
    ax.set_title('Missing damping: trained model comparison (3 optimizer seeds)')
    ax.grid(axis='y',alpha=.25);fig.tight_layout()
    dest=root.parent/'figures/damped_model_comparison.png';dest.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest,dpi=190);plt.close(fig)
    # Parameter identifiability illustration
    fig,ax=plt.subplots(figsize=(7.4,4))
    ax.axhline(.1,linestyle='--',linewidth=1.5,label='True spring k = 0.1')
    for m in ('M0','M2','O1'):
        ax.scatter(np.arange(3),a[m]['fitted_k'],s=55,label=m)
    ax.set_xticks(np.arange(3),['Seed 2026','Seed 11','Seed 22'])
    ax.set_ylabel('Recovered spring coefficient')
    ax.set_title('Accurate trajectories need not identify spring stiffness')
    ax.grid(alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(root.parent/'figures/damped_stiffness.png',dpi=190);plt.close(fig)

if __name__=='__main__':
 import sys
 draw(sys.argv[1] if len(sys.argv)>1 else 'external_bench/damped_fixture')
