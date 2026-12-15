"""Generate plots only from existing held-out inference and measured model metrics."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot(root):
    root=Path(root)
    p=root/'checkpoints'
    results=json.loads((root/'reports/three_seed_summary.json').read_text())
    labels=['Physics only (M0)','Pure neural (M1)','Hybrid (M2)']
    vals=[results[x]['test_pos_rmse']['mean'] for x in ('M0','M1','M2')]
    err=[results[x]['test_pos_rmse']['sd'] for x in ('M0','M1','M2')]
    fig,ax=plt.subplots(figsize=(8,4.7))
    ax.bar(labels,vals,yerr=err,capsize=5,alpha=.8)
    ax.set_ylabel('30-step position RMSE (simulation units)')
    ax.set_title('NRI-style spring fixture: independent optimizer seeds (n=3)')
    ax.grid(axis='y',alpha=.25)
    fig.tight_layout();fig.savefig(root/'figures/three_seed_position_rmse.png',dpi=180);plt.close(fig)

    stored={}
    for key in ('M0','M1','M2'):
        with np.load(p/f'{key}_test_predictions.npz') as f:stored[key]=f['predictions']
    truth=np.load(p/'M2_test_predictions.npz')['truth']
    t=np.arange(truth.shape[1])*.02
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    ax=axes[0]; ax.plot(t,truth[0,:,0,0,0],label='Reference',linewidth=2.5)
    for key in ('M0','M1','M2'): ax.plot(t,stored[key][0,:,0,0,0],label=key,linestyle='--',alpha=.8)
    ax.set_title('Held-out x position: particle 1, test trajectory 1')
    ax.set_xlabel('Simulation time');ax.set_ylabel('x position');ax.legend()
    ax=axes[1]
    for key in ('M0','M1','M2'):
        e=np.sqrt(np.mean((stored[key][:,:,0]-truth[:,:,0])**2,axis=(0,2,3)))
        ax.plot(t,e,label=key)
    ax.set_title('Position RMSE versus rollout horizon, 20 held-out trajectories')
    ax.set_xlabel('Simulation time');ax.set_ylabel('Position RMSE');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(root/'figures/heldout_inference.png',dpi=180);plt.close(fig)

if __name__=='__main__':
    import sys
    plot(sys.argv[1] if len(sys.argv)>1 else 'external_bench')
