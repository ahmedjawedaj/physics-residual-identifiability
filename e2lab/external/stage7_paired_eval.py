"""Trajectory-clustered paired uncertainty analysis for Stuttgart-style splits.

Windows from the same trajectory are NOT independent samples. Test/OOD data
are evaluated only after validation-selected checkpoints exist; this module
never trains or selects a model.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .stuttgart_scalar import ScalarDynamics,rollout,_load,HISTORY
from .stage8_provenance import verify_checkpoint_set

MODELS=('persistence','linear','physics','neural','hybrid')

def mse_matrix(data_root,models,group,horizon=20,windows=6):
    data,dt=_load(data_root,group);y,u=data['y'],data['u'];n,t=y.shape
    if t < HISTORY+horizon+3:raise ValueError('Trajectory shorter than history+horizon')
    starts=np.unique(np.linspace(HISTORY+2,t-horizon,windows,dtype=int))
    # Per model, (trajectory,window) MSE: grouping windows by source trajectory.
    losses={name:np.empty((n,len(starts)),dtype=np.float64) for name in MODELS}
    with torch.no_grad():
        for j,s in enumerate(starts):
            yh=y[:,s-HISTORY:s]; uh=u[:,s-HISTORY:s]; uf=u[:,s:s+horizon];truth=y[:,s:s+horizon].numpy()
            pred_p=np.repeat(yh[:,-1:].numpy(),horizon,axis=1)
            pred_l=yh[:,-1:].numpy()+np.arange(1,horizon+1)[None,:]*(yh[:,-1:]-yh[:,-2:-1]).numpy()
            pred={'persistence':pred_p,'linear':pred_l}
            for name,m in models.items():
                pred[name]=rollout(m,yh,uh,uf,dt,horizon).numpy()
            for name in MODELS:
                if not np.isfinite(pred[name]).all():
                    raise FloatingPointError(f'{group}/{name}: nonfinite prediction')
                losses[name][:,j]=((pred[name]-truth)**2).mean(axis=1)
    return {name:val.mean(axis=1) for name,val in losses.items()}  # one score per trajectory

def bootstrap_paired(by_group,a='hybrid',b='neural',n_boot=500,seed=7319):
    rng=np.random.default_rng(seed)
    idg=by_group['test'];n=len(idg[a]);idx=rng.integers(n,size=(n_boot,n))
    def delta(metrics,indices):
        return np.sqrt(metrics[a][indices].mean(axis=1))-np.sqrt(metrics[b][indices].mean(axis=1))
    id_delta=delta(idg,idx)
    groups=[group for group in sorted(by_group) if group.startswith('ood_')]
    ood_boot=[]
    for i in range(n_boot):
        chosen=rng.integers(len(groups),size=len(groups))
        deltas=[]
        for choice in chosen:
            arr=by_group[groups[choice]]
            take=rng.integers(len(arr[a]),size=len(arr[a]))
            deltas.append(float(np.sqrt(arr[a][take].mean())-np.sqrt(arr[b][take].mean())))
        ood_boot.append(np.mean(deltas))
    ood_obs=np.mean([float(np.sqrt(by_group[k][a].mean())-np.sqrt(by_group[k][b].mean())) for k in groups])
    return {'contrast':f'{a}_minus_{b}','unit':'observed-output RMSE; lower is better',
            'ID_delta_rmse':float(np.sqrt(idg[a].mean())-np.sqrt(idg[b].mean())),
            'ID_95pct_bootstrap_CI':np.quantile(id_delta,[.025,.975]).tolist(),
            'OOD_macro_delta_rmse':float(ood_obs),
            'OOD_95pct_hierarchical_bootstrap_CI':np.quantile(ood_boot,[.025,.975]).tolist(),
            'bootstrap_draws':n_boot,
            'caveat':'Windows clustered within each trajectory; OOD groups are synthetic stress groups, not population-representative independent domains.'}

def evaluate(data_root,run_dir,out,horizon=20,windows=6,allow_fixture=False,allow_legacy=False,source_zip=None):
    data_root=Path(data_root);run_dir=Path(run_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    provenance, checkpoints, binding_audit = verify_checkpoint_set(
        data_root,run_dir,allow_fixture=allow_fixture,allow_legacy=allow_legacy,source_zip=source_zip)
    models={}
    for name in ('physics','neural','hybrid'):
        ck=checkpoints[name]
        m=ScalarDynamics(name,int(ck['width']));m.load_state_dict(ck['weights']);m.eval();models[name]=m
    torch.set_num_threads(1)
    groups=['test']+sorted(p.stem for p in data_root.glob('ood_*.npz'))
    if provenance['official_archive_verified'] and len(groups)!=11:
        raise ValueError('Official benchmark requires ten OOD groups')
    raw={group:mse_matrix(data_root,models,group,horizon,windows) for group in groups}
    report={'origin':'OFFICIAL_VERIFIED' if provenance['official_archive_verified'] else 'LOCAL_SYNTHETIC_FIXTURE_ONLY',
            'test_horizon':horizon,'windows_per_trajectory':windows,
            'model_metrics':{group:{name:{'rmse':float(np.sqrt(val.mean())),
                                            'trajectories':len(val)} for name,val in modelscores.items()} for group,modelscores in raw.items()},
            'contrast':bootstrap_paired(raw,seed=7319),
            'checkpoint_binding_audit':binding_audit,
            'notes':['No tests were used for fitting or checkpoint selection.',
                     'Training seed variation is distinct from independent training-dataset variation.',
                     'Confidence intervals are conditional on a fixed trained model and data-generating setup.']}
    (out/'stage7_paired_metrics.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--runs',required=True);p.add_argument('--out',required=True)
    p.add_argument('--allow-fixture',action='store_true');p.add_argument('--allow-legacy',action='store_true');p.add_argument('--source-zip');p.add_argument('--horizon',type=int,default=20);p.add_argument('--windows',type=int,default=6)
    a=p.parse_args();r=evaluate(a.data,a.runs,a.out,a.horizon,a.windows,a.allow_fixture,a.allow_legacy,a.source_zip)
    print(json.dumps({'origin':r['origin'],'ID':r['contrast']['ID_delta_rmse'],'OOD':r['contrast']['OOD_macro_delta_rmse']},indent=2))
