"""Figures derived from saved model checkpoints and evaluation records (never mock data)."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .evaluate import evaluate_run
from .physics import graph,initial_state,simulate,projection_bias

LABELS={'M0':'Physics only','M1':'Pure GNN','M2':'Unconstrained hybrid','M3':'Residual-norm','M4':'Projection'}

def generate(root):
    root=Path(root); out=root/'figures';out.mkdir(exist_ok=True)
    rows=json.loads((root/'results'/'evaluation.json').read_text())
    fig,ax=plt.subplots(figsize=(9,5.1))
    x=np.arange(5)
    width=.23
    for idx,r in enumerate(['R0','R1','R2']):
        vals=[np.mean([row['rmse_200'] for row in rows if row['regime']==r and row['model']==m and row['split']=='test']) for m in LABELS]
        ax.bar(x+(idx-1)*width,vals,width,label=r)
    ax.set_yscale('log');ax.set_ylabel('RMSE at step 200 (log scale)')
    ax.set_xticks(x,[LABELS[k] for k in LABELS],rotation=17,ha='right')
    ax.set_title('Held-out long-horizon error: 3 seeds, 160 training iterations')
    ax.legend(title='Regime');fig.tight_layout();fig.savefig(out/'heldout_rmse_200.png',dpi=160);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,5))
    for r in ['R0','R1','R2']:
        for m in ['M0','M2','M3','M4']:
            rr=[row for row in rows if row['regime']==r and row['model']==m and row['split']=='test']
            ax.scatter(np.mean([z['k_estimate'] for z in rr]), np.mean([z['rmse_200'] for z in rr]),s=70,label=f'{r} {m}')
    ax.axvline(1,ls='--',lw=1,label='Assigned k=1')
    ax.set_xlabel('Recovered stiffness k');ax.set_ylabel('Held-out RMSE at step 200')
    ax.set_yscale('log');ax.set_title('Parameter fidelity versus trajectory accuracy');ax.legend(ncol=3,fontsize=7)
    fig.tight_layout();fig.savefig(out/'accuracy_identifiability.png',dpi=160);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4.8))
    for m in ['M2','M4']:
        rr=json.loads((root/'results'/f'profile_R3_{m}.json').read_text())
        ax.plot([d['k_fixed'] for d in rr], [d['val_mse'] for d in rr],marker='o',label=m+' raw validation MSE')
    ax.axvline(1.,ls='--',lw=1,label='assigned k=1')
    ax.axvline(1.3,ls=':',lw=1,label='k_eff=1.3')
    ax.set_yscale('log');ax.set_xlabel('Fixed k in hybrid');ax.set_ylabel('Validation MSE (log)')
    ax.set_title('R3 finite-optimization profiles (not identifiability proofs)')
    ax.legend();fig.tight_layout();fig.savefig(out/'R3_profiles.png',dpi=160);plt.close(fig)

    amplitudes=np.array([.2,.4,.55,.8,1.1])
    fitted=[];expected=[]
    for amp in amplitudes:
        rng=np.random.default_rng(651)
        y0=initial_state(rng,6,amplitude=float(amp),vel_amplitude=.2)
        _,tr=simulate(y0,graph(),'R2')
        q=tr[:,0,:];e=graph();d=q[:,e[:,1]]-q[:,e[:,0]]
        f=d+.25*d**3
        fitted.append(float((d*f).sum()/(d*d).sum()))
        expected.append(projection_bias(d))
    fig,ax=plt.subplots(figsize=(8,4.8))
    ax.plot(amplitudes,fitted,'o-',label='Oracle force least-squares')
    ax.plot(amplitudes,expected,'x--',label='Analytical identity')
    ax.axhline(1,ls=':',label='assigned k')
    ax.set_xlabel('Initial displacement amplitude parameter')
    ax.set_ylabel('Projected stiffness estimate')
    ax.set_title('R2 excitation-dependent projection bias (oracle diagnostic)')
    ax.legend();fig.tight_layout();fig.savefig(out/'R2_analytical_bias.png',dpi=160);plt.close(fig)

    regime='R2';variant='M2';seed=11
    _,truth,pred=evaluate_run(root,regime,variant,seed,'test')
    fig,ax=plt.subplots(figsize=(9,4.3))
    t=np.arange(len(truth[0]))*.05
    ax.plot(t,truth[0,:,0,0],label='True q[0]')
    ax.plot(t,pred[0,:,0,0],ls='--',label='Hybrid predicted q[0]')
    ax.set_xlabel('Time');ax.set_ylabel('Position')
    ax.set_title('Example R2 held-out trajectory (M2, seed 11)')
    ax.legend();fig.tight_layout();fig.savefig(out/'R2_heldout_trajectory.png',dpi=160);plt.close(fig)
    return sorted(p.name for p in out.glob('*.png'))

if __name__=='__main__':
    print('\n'.join(generate('.')))
