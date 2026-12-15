"""Independent posthoc numerical analysis of frozen Cycle12 result JSON files."""
from pathlib import Path
import json,itertools,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path('runs/cycle12_projection');DS=(1202,1203,1204,1205)

def projection_target(regime,seed):
    with np.load(Path('runs/cycle10_multidata/data_seeds')/f'data_{seed}'/'data'/f'{regime}_train.npz') as z:
        s=z['states'][:24,::10];e=z['edges'];n=s.shape[-1]
    d=s[:,:,0,e[:,1]]-s[:,:,0,e[:,0]]
    w=s[:,:,1,e[:,1]]-s[:,:,1,e[:,0]]
    B=np.zeros((n,len(e)),dtype=float)
    for col,(i,j) in enumerate(e):B[i,col]=1;B[j,col]=-1
    phi=(d@B.T).reshape(-1)
    g=((.15*w if regime=='R1' else .25*d**3)@B.T).reshape(-1)
    return float(1.+np.dot(phi,g)/np.dot(phi,phi))

def exact_signflip_two_sided(differences):
    d=np.asarray(differences,float);original=abs(d.mean())
    permutations=[abs((d*np.asarray(sign)).mean()) for sign in itertools.product([-1,1],repeat=len(d))]
    return float(np.mean(np.asarray(permutations)>=original-1e-15))

def bootstrap_paired(differences,seed=651,reps=20000):
    d=np.asarray(differences,float);rng=np.random.default_rng(seed)
    choices=rng.integers(0,len(d),size=(reps,len(d)))
    values=d[choices].mean(1)
    return [float(np.quantile(values,q)) for q in (.025,.975)]

def main():
    rows=json.loads((BASE/'prospective_rows.json').read_text())
    comparisons=[];targets=[]
    for r in ('R1','R2'):
        target_vals={d:projection_target(r,d) for d in DS}
        for d in DS:
            p=np.mean([x['k'] for x in rows if x['train_data_seed']==d and x['regime']==r and x['method']=='P25'])
            targets.append({'regime':r,'train_data_seed':d,'ideal_node_projection':target_vals[d],
                            'fitted_global_projection_k':float(p),'difference':float(p-target_vals[d])})
        for method in ('M4','P25'):
            for metric in ('position_rmse_200','velocity_rmse_200','k'):
                deltas=[]
                for d in DS:
                    a=np.mean([x[metric] for x in rows if x['train_data_seed']==d and x['regime']==r and x['method']==method])
                    b=np.mean([x[metric] for x in rows if x['train_data_seed']==d and x['regime']==r and x['method']=='M2'])
                    deltas.append(float(a-b))
                comparisons.append({'regime':r,'contrast':method+'_minus_M2','metric':metric,
                                    'paired_cluster_values':deltas,'mean_difference':float(np.mean(deltas)),
                                    'bootstrap95':bootstrap_paired(deltas),
                                    'exact_signflip_two_sided_p_exploratory':exact_signflip_two_sided(deltas),
                                    'significance_warning':'Only four train-data clusters, do not infer significance.'})
    noise=json.loads((BASE/'noise/holdout_rows.json').read_text())
    strength=json.loads((BASE/'strength/holdout_rows.json').read_text())
    report={'n_primary_training_fits':24,'n_primary_model_evaluations':len(rows),
            'n_neural_noise_fits':24,'n_neural_noise_evaluations':len(noise),
            'n_force_strength_fits':12,'n_force_strength_evaluations':len(strength),
            'projections_by_training_dataset':targets,'paired_comparisons':comparisons,
            'caveats':['P25 transfers the 2025 equation to continuous-time node acceleration; no author replication',
                       'Four independent training-dataset clusters in primary comparison',
                       'Noise comparison uses only two independent datasets and one optimizer seed',
                       'Strength pilot uses only one independent dataset and optimizer seed',
                       'Ground-truth force coefficients are for posthoc ideal projection checks only',
                       'Exudyn cross-engine run remains unavailable']}
    (BASE/'analysis_report.json').write_text(json.dumps(report,indent=2))
    out=Path('figures/cycle12');out.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for ax,r in zip(axes,('R1','R2')):
        for i,method in enumerate(('M2','M4','P25')):
            sel=[x['position_rmse_200'] for x in rows if x['regime']==r and x['method']==method]
            ax.bar(i,float(np.mean(sel)),label=method)
        ax.set_xticks([0,1,2],['M2','M4','P25']);ax.set_yscale('log')
        ax.set_title(r+' — 200-step position RMSE');ax.set_ylabel('RMSE (log scale)')
    fig.tight_layout();fig.savefig(out/'primary_comparison.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for ax,r in zip(axes,('R1','R2')):
        x=[a for a in targets if a['regime']==r]
        ax.scatter([a['ideal_node_projection'] for a in x],[a['fitted_global_projection_k'] for a in x],s=45)
        lo=min(min(a['ideal_node_projection'],a['fitted_global_projection_k']) for a in x)-.004
        hi=max(max(a['ideal_node_projection'],a['fitted_global_projection_k']) for a in x)+.004
        ax.plot([lo,hi],[lo,hi],ls='--')
        ax.set_xlabel('Ideal node-level projection target');ax.set_ylabel('P25 fitted stiffness');ax.set_title(r)
    fig.tight_layout();fig.savefig(out/'projection_target_fit.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for ax,r in zip(axes,('R1','R2')):
        for method in ('M2','M4','P25'):
            x=[.005,.02];y=[]
            for noise_val in x:
                vals=[z['position_rmse_200'] for z in noise if z['regime']==r and z['method']==method and z['noise']==noise_val]
                y.append(float(np.mean(vals)))
            ax.plot(x,y,marker='o',label=method)
        ax.set_title(r+' — retrained neural models');ax.set_xlabel('Observation-noise fraction')
        ax.set_ylabel('Clean 200-step position RMSE');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'neural_noise.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for ax,r in zip(axes,('R1','R2')):
        ar=[x for x in strength if x['regime']==r and x['method']=='P25']
        ar.sort(key=lambda x:x['force_strength']); xs=[x['force_strength'] for x in ar]
        ax.plot(xs,[x['fitted_k'] for x in ar],marker='o',label='P25 fit')
        ax.plot(xs,[x['oracle_node_projection'] for x in ar],marker='x',ls='--',label='Ideal projection')
        ax.axhline(1.,ls=':',label='True k=1.0')
        ax.set_title(r+' — force-strength pilot');ax.set_xlabel('Missing-force coefficient')
        ax.set_ylabel('Stiffness');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'strength_projection.png',dpi=170);plt.close(fig)
    print(json.dumps({'counts':{k:report[k] for k in report if k.startswith('n_')},
                      'primary_figures':[str(p) for p in out.glob('*.png')]},indent=2))

if __name__=='__main__':main()
