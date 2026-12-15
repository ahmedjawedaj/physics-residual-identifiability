"""Frozen-checkpoint, per-lead-time error analysis for Stuttgart-style data.

No fitting, no tuning, no test-set selection. Intended as an adversarial review
of the average RMSE reported at Stage 7. All OOD names retain the source split
labels and synthetic groups must never be described as independent domains.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .stuttgart_scalar import ScalarDynamics,rollout,_load,HISTORY
from .stage8_provenance import verify_checkpoint_set

MODEL_NAMES=('persistence','linear','physics','neural','hybrid')


def lead_squared_errors(data_root, checkpoints, split, horizon=20, windows=6):
    data,dt=_load(data_root,split)
    u,y=data['u'],data['y']
    n,t=y.shape
    if t < HISTORY+horizon+3:
        raise ValueError('Trajectory is too short')
    starts=np.unique(np.linspace(HISTORY+2,t-horizon,windows,dtype=int))
    models={}
    for name in ('physics','neural','hybrid'):
        ck=checkpoints[name]
        model=ScalarDynamics(name,int(ck['width']))
        model.load_state_dict(ck['weights']);model.eval()
        models[name]=model
    errs={name:np.empty((n,len(starts),horizon),dtype=np.float64) for name in MODEL_NAMES}
    with torch.no_grad():
        for j,s in enumerate(starts):
            yh=y[:,s-HISTORY:s];uh=u[:,s-HISTORY:s]
            future=u[:,s:s+horizon]
            truth=y[:,s:s+horizon].numpy()
            last=yh[:,-1:].numpy()
            preds={'persistence':np.repeat(last,horizon,axis=1),
                   'linear':last+np.arange(1,horizon+1)[None,:]*(last-yh[:,-2:-1].numpy())}
            for name,model in models.items():
                preds[name]=rollout(model,yh,uh,future,dt,horizon).numpy()
            for name,pred in preds.items():
                if not np.isfinite(pred).all():
                    raise FloatingPointError(f'Nonfinite prediction: {split}/{name}/{s}')
                errs[name][:,j,:]=(pred-truth)**2
    return errs


def score_horizons(errs):
    out={}
    for name,values in errs.items():
        if values.ndim!=3 or not np.isfinite(values).all() or (values<0).any():
            raise ValueError(f'Malformed error tensor: {name}')
        h=values.shape[-1]
        lead_rmse=np.sqrt(values.mean(axis=(0,1)))
        out[name]={'rmse_all':float(np.sqrt(values.mean())),
            'rmse_first5':float(np.sqrt(values[...,:min(5,h)].mean())),
            'rmse_last5':float(np.sqrt(values[...,-min(5,h):].mean())),
            'lead_rmse':lead_rmse.tolist(),
            'trajectories':values.shape[0], 'windows':values.shape[1]}
    return out


def audit(data_root,run_dirs,out,horizon=20,windows=6,allow_fixture=False,
          allow_legacy=False,source_zip=None):
    data_root=Path(data_root)
    run_dirs=[Path(p) for p in run_dirs]
    if not run_dirs:raise ValueError('No checkpoint directories')
    groups=['test']+sorted(x.stem for x in data_root.glob('ood_*.npz'))
    if len(groups)<2:raise ValueError('No OOD splits')
    run_reports=[]
    registry_ids=[]
    torch.set_num_threads(1)
    for run in run_dirs:
        provenance,ck,audit_info=verify_checkpoint_set(
            data_root,run,allow_fixture=allow_fixture,allow_legacy=allow_legacy,source_zip=source_zip)
        if provenance['official_archive_verified'] and len(groups)!=11:
            raise ValueError('The official benchmark must have exactly 10 OOD groups')
        registry_ids.append(audit_info.get('registry_digest'))
        by_group={group:score_horizons(lead_squared_errors(
            data_root,ck,group,horizon,windows)) for group in groups}
        run_reports.append({'run':str(run),'binding':audit_info,'groups':by_group})
    if len(set(registry_ids))!=1:
        raise ValueError('Checkpoints were not bound to one dataset revision')
    # Evaluate each run independently; averaging over optimizer seeds is
    # descriptive, not extra independent physical datasets.
    summary={}
    for name in MODEL_NAMES:
        in_dist=np.array([r['groups']['test'][name]['lead_rmse'] for r in run_reports])
        ood=np.array([[r['groups'][g][name]['lead_rmse'] for g in groups[1:]]
                      for r in run_reports])
        summary[name]={
            'id_lead_rmse_mean_over_seeds':in_dist.mean(axis=0).tolist(),
            'ood_macro_lead_rmse_mean_over_seeds_and_groups':ood.mean(axis=(0,1)).tolist(),
            'id_rmse_mean_over_seeds':float(np.mean([r['groups']['test'][name]['rmse_all'] for r in run_reports])),
            'ood_macro_rmse_mean_over_seeds':float(np.mean([
                np.mean([r['groups'][g][name]['rmse_all'] for g in groups[1:]]) for r in run_reports])),
            'id_final5_rmse_mean_over_seeds':float(np.mean([
                r['groups']['test'][name]['rmse_last5'] for r in run_reports])),
        }
    report={'dataset':'OFFICIAL' if provenance['official_archive_verified'] else 'SYNTHETIC_PIPELINE_TEST_ONLY',
            'regime':'FROZEN_CHECKPOINTS_NO_FURTHER_TUNING',
            'run_count':len(run_reports),'evaluation_horizon':horizon,
            'windows_per_trajectory':windows,
            'groups':groups,'results':summary,'individual_runs':run_reports,
            'scientific_limits':[
                'The Stage 7 fixture reuses one training dataset across optimizer seeds.',
                'The ten fixture OOD partitions do not represent ten independent physical shift mechanisms.',
                'Lead-time profiles summarize observed output error, not physical parameter recovery.',
                'Historical legacy checkpoints are unbound and only used with explicit opt-in.'
            ]}
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/'horizon_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',required=True)
    ap.add_argument('--run',required=True,action='append')
    ap.add_argument('--out',required=True)
    ap.add_argument('--horizon',type=int,default=20)
    ap.add_argument('--windows',type=int,default=6)
    ap.add_argument('--allow-fixture',action='store_true')
    ap.add_argument('--allow-legacy',action='store_true')
    ap.add_argument('--source-zip')
    args=ap.parse_args()
    report=audit(args.data,args.run,args.out,args.horizon,args.windows,
                 args.allow_fixture,args.allow_legacy,args.source_zip)
    print(json.dumps({k:{'id_rmse':round(v['id_rmse_mean_over_seeds'],6),
                          'ood_rmse':round(v['ood_macro_rmse_mean_over_seeds'],6),
                          'id_final5_rmse':round(v['id_final5_rmse_mean_over_seeds'],6)}
                     for k,v in report['results'].items()},indent=2))

if __name__=='__main__': main()
