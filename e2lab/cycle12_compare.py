"""Locked Cycle12 paper-aligned baseline experiment with separate calibration/test."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np,torch
from .train_published_projection import fit
from .upgrade_experiments import make_set
from .models import GraphDynamics,rollout
from .rigorous import channel_metrics

BASE=Path('runs/cycle12_projection')
REGIMES=('R1','R2')
BETA=(.01,.1,1.,10.)
DATA_SEEDS=(1202,1203,1204,1205)
TRAIN_SEEDS=(11,22,33)


def calibrate(root):
    out=root/BASE/'calibration'
    rows=[]
    for regime in REGIMES:
        for beta in BETA:
            path=out/regime/f'beta_{beta}'
            if (path/'run.json').exists():
                info=json.loads((path/'run.json').read_text())
            else:
                _,info=fit(root/'runs/cycle10_multidata/data_seeds/data_1201',regime,seed=11,
                        beta=beta,iterations=180,out=path)
            rows.append({'regime':regime,'beta':beta,'validation':info['best_validation'],
                         'k':info['fitted_k'],'step':info['best_step']})
            print('CAL',regime,beta,'val',info['best_validation'],flush=True)
    selection={r:min((x for x in rows if x['regime']==r),key=lambda x:(x['validation'],x['beta']))['beta']
               for r in REGIMES}
    (root/BASE/'calibration_grid.json').write_text(json.dumps(rows,indent=2))
    (root/BASE/'SELECTED_BETA.json').write_text(json.dumps(selection,indent=2))
    return selection


def train(root):
    selection=json.loads((root/BASE/'SELECTED_BETA.json').read_text())
    summary=[]
    for d in DATA_SEEDS:
        for r in REGIMES:
            for seed in TRAIN_SEEDS:
                path=root/BASE/'fit'/f'data_{d}'/r/f'seed_{seed}'
                if (path/'run.json').exists(): info=json.loads((path/'run.json').read_text())
                else: _,info=fit(root/'runs/cycle10_multidata/data_seeds'/f'data_{d}',r,
                                 seed=seed,beta=selection[r],iterations=180,out=path)
                summary.append({'data_seed':d,'regime':r,'train_seed':seed,
                                'beta':selection[r],'validation':info['best_validation'],'fitted_k':info['fitted_k']})
                (root/BASE/'fit_progress.json').write_text(json.dumps(summary,indent=2))
                print('P25 TRAIN',d,r,seed,'val',info['best_validation'],flush=True)
    (root/BASE/'fit_complete.json').write_text(json.dumps(summary,indent=2))
    return len(summary)


def evaluate(root):
    missing=[]
    for d in DATA_SEEDS:
        for r in REGIMES:
            for seed in TRAIN_SEEDS:
                for method in ('M2','M4','P25'):
                    if method=='P25': p=root/BASE/'fit'/f'data_{d}'/r/f'seed_{seed}'/'model.pt'
                    else:p=root/'runs/cycle10_multidata/fit'/f'data_{d}'/r/method/f'seed_{seed}'/'model.pt'
                    if not p.exists():missing.append(str(p))
    if missing:raise RuntimeError(f'{len(missing)} model checkpoints missing; no test data accessed')
    rows=[];torch.set_num_threads(1)
    for d in DATA_SEEDS:
        for r in REGIMES:
            # Prospective independently generated holdout. Before this function,
            # no training or validation script has any access to these states.
            truth,edges,dt=make_set(r,'test',8400+(d-1200),12)
            for seed in TRAIN_SEEDS:
                for method in ('M2','M4','P25'):
                    if method=='P25':p=root/BASE/'fit'/f'data_{d}'/r/f'seed_{seed}'/'model.pt'
                    else:p=root/'runs/cycle10_multidata/fit'/f'data_{d}'/r/method/f'seed_{seed}'/'model.pt'
                    ck=torch.load(p,map_location='cpu',weights_only=True)
                    model=GraphDynamics(ck['variant'],hidden=ck['hidden'])
                    model.load_state_dict(ck['weights']);model.eval()
                    with torch.no_grad():pred=rollout(model,torch.from_numpy(truth[:,0]),torch.from_numpy(edges.copy()),dt,200).numpy()
                    rmse=channel_metrics(pred,truth,horizons=(10,50,200))
                    rows.append({'train_data_seed':d,'prospective_test_seed':8400+d-1200,'regime':r,
                                 'optimizer_seed':seed,'method':method,'k':float(model.k.detach()),**rmse})
            print('PROSPECTIVE TEST',d,r,flush=True)
    (root/BASE/'prospective_rows.json').write_text(json.dumps(rows,indent=2))
    sums=[]
    for r in REGIMES:
        for method in ('M2','M4','P25'):
            sel=[a for a in rows if a['regime']==r and a['method']==method]
            for metric in ('position_rmse_200','velocity_rmse_200','k'):
                cluster=np.array([np.mean([x[metric] for x in sel if x['train_data_seed']==d]) for d in DATA_SEEDS])
                sums.append({'regime':r,'method':method,'metric':metric,'n_train_data_clusters':4,
                             'mean':float(cluster.mean()),'cluster_values':cluster.tolist()})
        for comp in ('M4','P25'):
            for metric in ('position_rmse_200','k'):
                diffs=[]
                for d in DATA_SEEDS:
                    a=np.mean([x[metric] for x in rows if x['regime']==r and x['method']==comp and x['train_data_seed']==d])
                    b=np.mean([x[metric] for x in rows if x['regime']==r and x['method']=='M2' and x['train_data_seed']==d])
                    diffs.append(float(a-b))
                sums.append({'regime':r,'method':comp+'_minus_M2','metric':metric,
                             'n_train_data_clusters':4,'mean':float(np.mean(diffs)),
                             'cluster_values':diffs,'not_for_significance':'four independent datasets only'})
    (root/BASE/'prospective_summary.json').write_text(json.dumps(sums,indent=2))
    return len(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='.')
    p.add_argument('--stage',choices=['calibrate','fit','evaluate','all'],default='all');a=p.parse_args()
    root=Path(a.root)
    if a.stage in ('calibrate','all'):print('selected',calibrate(root),flush=True)
    if a.stage in ('fit','all'):print('fits',train(root),flush=True)
    if a.stage in ('evaluate','all'):print('evaluations',evaluate(root),flush=True)
