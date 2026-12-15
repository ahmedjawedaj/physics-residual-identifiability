"""Cycle10: independent TRAIN datasets and optimizer seeds, with sealed tests.

M2 vs M4 on R1/R2, 5 independent training-data seeds x 3 model seeds.
Models are selected ONLY on each dataset's validation trajectories.
Sealed test files cannot be reached through train_fair.read_split.
"""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np,torch
from .upgrade_experiments import make_set,mean_ci
from .train_fair import fit_fair
from .models import GraphDynamics,rollout
from .rigorous import channel_metrics

DATA_SEEDS=(1201,1202,1203,1204,1205)
MODEL_SEEDS=(11,22,33)
REGIMES=('R1','R2')
VARIANTS=('M2','M4')


def generate(out):
    out=Path(out);(out/'data_seeds').mkdir(parents=True,exist_ok=True)
    for dseed in DATA_SEEDS:
        root=out/'data_seeds'/f'data_{dseed}';data=root/'data';sealed=root/'sealed_test'
        data.mkdir(parents=True,exist_ok=True);sealed.mkdir(parents=True,exist_ok=True)
        for reg in REGIMES:
            for split,count in (('train',24),('val',8),('test',12)):
                path=(sealed if split=='test' else data)/f'{reg}_{split}.npz'
                if path.exists():continue
                states,edges,dt=make_set(reg,split,dseed,count)
                np.savez_compressed(path,states=states,edges=edges,dt=np.float32(dt))
                (path.with_suffix('.sha256')).write_text(hashlib.sha256(path.read_bytes()).hexdigest()+'\n')
        print('GENERATED',dseed,flush=True)


def fit_all(out):
    out=Path(out)
    summary=[]
    for dseed in DATA_SEEDS:
        root=out/'data_seeds'/f'data_{dseed}'
        for reg in REGIMES:
            for variant in VARIANTS:
                for seed in MODEL_SEEDS:
                    dest=out/'fit'/f'data_{dseed}'/reg/variant/f'seed_{seed}'
                    if (dest/'run.json').exists():
                        info=json.loads((dest/'run.json').read_text())
                    else:
                        _,info=fit_fair(root,reg,variant,seed,iterations=180,lambda_pen=.01 if variant=='M4' else 0.,out=dest)
                    summary.append({'data_seed':dseed,'regime':reg,'variant':variant,'train_seed':seed,
                                    'k':info['fitted_k'],'validation':info['best_validation'],'best_step':info['best_step']})
                    (out/'fits_partial.json').write_text(json.dumps(summary,indent=2))
                    print('TRAIN',dseed,reg,variant,seed,'val',round(info['best_validation'],7),flush=True)
    (out/'fits.json').write_text(json.dumps(summary,indent=2))
    return len(summary)


def evaluate(out):
    out=Path(out)
    missing=[str(out/'fit'/f'data_{d}'/r/v/f'seed_{s}'/'run.json')
             for d in DATA_SEEDS for r in REGIMES for v in VARIANTS for s in MODEL_SEEDS
             if not (out/'fit'/f'data_{d}'/r/v/f'seed_{s}'/'run.json').exists()]
    if missing:raise RuntimeError(f'Cannot open sealed tests until all training complete: {len(missing)} runs missing')
    torch.set_num_threads(1);rows=[]
    for dseed in DATA_SEEDS:
        for reg in REGIMES:
            with np.load(out/'data_seeds'/f'data_{dseed}'/'sealed_test'/f'{reg}_test.npz') as f:
                states=f['states'];edges=f['edges'].copy();dt=float(f['dt'])
            for variant in VARIANTS:
                for seed in MODEL_SEEDS:
                    ck=out/'fit'/f'data_{dseed}'/reg/variant/f'seed_{seed}'/'model.pt'
                    pkg=torch.load(ck,map_location='cpu',weights_only=True)
                    m=GraphDynamics(pkg['variant'],hidden=pkg['hidden']);m.load_state_dict(pkg['weights']);m.eval()
                    with torch.no_grad():pred=rollout(m,torch.from_numpy(states[:,0]),torch.from_numpy(edges),dt,200).numpy()
                    metrics=channel_metrics(pred,states,(10,50,200))
                    rows.append({'data_seed':dseed,'regime':reg,'variant':variant,'train_seed':seed,
                                 'fitted_k':float(m.k.detach()),**metrics})
            print('TESTED',dseed,reg,flush=True)
    (out/'multidata_test_results.json').write_text(json.dumps(rows,indent=2))
    summary=[]
    for reg in REGIMES:
        for variant in VARIANTS:
            rr=[r for r in rows if r['regime']==reg and r['variant']==variant]
            for metric in ('position_rmse_200','velocity_rmse_200','fitted_k'):
                mean_by_dataset=[float(np.mean([r[metric] for r in rr if r['data_seed']==dseed])) for dseed in DATA_SEEDS]
                summary.append({'regime':reg,'variant':variant,'metric':metric,'train_data_seeds':5,'optimizer_seeds':3,
                                **mean_ci(mean_by_dataset)})
    for reg in REGIMES:
        for metric in ('position_rmse_200','velocity_rmse_200'):
            by_seed=[]
            for dseed in DATA_SEEDS:
                a=np.mean([r[metric] for r in rows if r['regime']==reg and r['variant']=='M4' and r['data_seed']==dseed])
                b=np.mean([r[metric] for r in rows if r['regime']==reg and r['variant']=='M2' and r['data_seed']==dseed])
                by_seed.append(float(a-b))
            summary.append({'regime':reg,'variant':'M4_minus_M2','metric':metric,
                'design':'paired differences, optimizer seed averaged within independent training data seeds',
                **mean_ci(by_seed)})
    (out/'multidata_summary.json').write_text(json.dumps(summary,indent=2))
    return len(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--stage',choices=['generate','fit','test','all'],default='all')
    a=p.parse_args();out=Path(a.root)/'runs'/'cycle10_multidata';out.mkdir(parents=True,exist_ok=True)
    if a.stage in ('generate','all'):generate(out)
    if a.stage in ('fit','all'):print('fit count',fit_all(out),flush=True)
    if a.stage in ('test','all'):print('test count',evaluate(out),flush=True)
