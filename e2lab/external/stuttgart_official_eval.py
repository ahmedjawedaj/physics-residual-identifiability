"""Frozen multi-window evaluation for imported scalar input/output benchmarks.

Official release provides noisy y(t), not clean reference states: use observed
RMSE only. The trained models are those in `stuttgart_scalar.py`. Do not call
this file until all checkpoints have been selected using train/validation only.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .stage8_provenance import verify_checkpoint_set
from .stuttgart_scalar import ScalarDynamics,rollout,_load,HISTORY


def score_split(models,data_root,split,horizon=20,windows=8):
    data,dt=_load(data_root,split)
    y,u=data['y'],data['u'];N,T=y.shape
    if T< HISTORY+2+horizon:raise ValueError('Trajectory too short for horizon')
    starts=np.unique(np.linspace(HISTORY+2,T-horizon,windows,dtype=int))
    all_rows=[]
    for start in starts:
        yh=y[:,start-HISTORY:start];uh=u[:,start-HISTORY:start]
        future=u[:,start:start+horizon]
        truth=y[:,start:start+horizon].numpy()
        for name,m in models.items():
            if name=='persistence':
                pred=np.repeat(yh[:,-1:].numpy(),horizon,axis=1)
            elif name=='linear':
                last=yh[:,-1:].numpy(); slope=(yh[:,-1:]-yh[:,-2:-1]).numpy()
                pred=last+np.arange(1,horizon+1)[None,:]*slope
            else:
                with torch.no_grad():
                    pred=rollout(m,yh,uh,future,dt,horizon).numpy()
            all_rows.append({'start':int(start),'model':name,
                             'mse_observed':float(np.mean((pred-truth)**2)),
                             'trajectories':int(N)})
    summary=[]
    for name in models:
        vals=[r['mse_observed'] for r in all_rows if r['model']==name]
        summary.append({'split':split,'model':name,'horizon':horizon,'window_count':len(starts),
                        'trajectories':int(N),'rmse_observed':float(np.sqrt(np.mean(vals))),
                        'per_window_mse':vals})
    return summary


def evaluate(data_root,checkpoint_dir,out,horizon=20,windows=8,allow_fixture=False,allow_legacy=False,source_zip=None):
    data_root=Path(data_root); checkpoint_dir=Path(checkpoint_dir)
    provenance, checkpoints, binding_audit = verify_checkpoint_set(
        data_root,checkpoint_dir,allow_fixture=allow_fixture,allow_legacy=allow_legacy,source_zip=source_zip)
    if not provenance.get('official_archive_verified',False) and not allow_fixture:
        raise ValueError('Refusing to label an unverified fixture as official Stuttgart evaluation')
    models={'persistence':None,'linear':None}
    for variant in ('physics','neural','hybrid'):
        ck=checkpoints[variant]
        m=ScalarDynamics(variant,int(ck['width']))
        m.load_state_dict(ck['weights']);m.eval();models[variant]=m
    groups=['test']+sorted(x.stem for x in data_root.glob('ood_*.npz'))
    if len(groups)<2:raise ValueError('Missing explicit OOD groups in imported benchmark')
    if provenance['official_archive_verified'] and len(groups)!=11:
        raise ValueError('Official benchmark requires test plus exactly ten OOD groups')
    torch.set_num_threads(1)
    all_rows=[]
    for group in groups:
        all_rows.extend(score_split(models,data_root,group,horizon,windows))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    report={'source':'official_stuttgart_dataset' if provenance['official_archive_verified'] else 'TEST_FIXTURE_NOT_OFFICIAL',
            'method':'multi-window rolling predictions; observed-y RMSE only; input u is known',
            'model_selection':'preselected train/validation checkpoints; no hyperparameter search on test/OOD',
            'evaluation':all_rows,'checkpoint_binding_audit':binding_audit}
    (out/'multiwindow_results.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--runs',required=True)
    p.add_argument('--out',required=True);p.add_argument('--allow-fixture',action='store_true')
    p.add_argument('--horizon',type=int,default=20);p.add_argument('--windows',type=int,default=8)
    p.add_argument('--allow-legacy',action='store_true');p.add_argument('--source-zip',default=None)
    a=p.parse_args()
    r=evaluate(a.data,a.runs,a.out,a.horizon,a.windows,a.allow_fixture,a.allow_legacy,a.source_zip)
    print(json.dumps({'source':r['source'],'evaluated_groups':sorted(set(x['split'] for x in r['evaluation']))},indent=2))
