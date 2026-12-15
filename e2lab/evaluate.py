"""Evaluation-only entry point. Ground truth available here, NEVER in training."""
import json
from pathlib import Path
import numpy as np
import torch
from .models import GraphDynamics,rollout

HORIZONS=(10,50,200)

def evaluate_run(root,regime,variant,seed=11,split='test'):
    torch.set_num_threads(1)
    root=Path(root)
    with np.load(root/'data'/f'{regime}_{split}.npz') as f:
        states=torch.from_numpy(f['states']);edges=torch.from_numpy(f['edges'].copy());dt=float(f['dt'])
    modelpath=root/'results'/regime/variant/f'seed_{seed}'/'model.pt'
    info=torch.load(modelpath,map_location='cpu',weights_only=True)
    model=GraphDynamics(info['variant'],hidden=info['hidden']);model.load_state_dict(info['weights']);model.eval()
    with torch.no_grad():
        predicted=rollout(model,states[:,0],edges,dt,max(HORIZONS)).numpy()
    truth=states.numpy()
    scores={}
    for h in HORIZONS:
        d=predicted[:,:h+1]-truth[:,:h+1]
        # use error at exact horizon and average over 1..h separately
        scores[f'rmse_{h}']=float(np.sqrt(np.mean(d[:,-1]**2)))
        scores[f'avg_rmse_{h}']=float(np.sqrt(np.mean(d[:,1:]**2)))
        scores[f'q_rmse_{h}']=float(np.sqrt(np.mean(d[:,-1,0]**2)))
        scores[f'v_rmse_{h}']=float(np.sqrt(np.mean(d[:,-1,1]**2)))
    k_est=float(model.k.detach()) if model.k is not None else None
    k_error=None if regime=='R3' or k_est is None else abs(k_est-1.0)
    result={'regime':regime,'model':variant,'seed':seed,'split':split,'n_examples':len(states),
            'n_nodes':states.shape[-1], 'k_estimate':k_est,'absolute_k_error':k_error,**scores}
    return result,truth,predicted

def evaluate_all(root,seeds=(11,22,33),splits=('test','ood_energy','ood_size','ood_topology')):
    root=Path(root); rows=[]
    for regime in ('R0','R1','R2','R3'):
        for variant in ('M0','M1','M2','M3','M4'):
            for seed in seeds:
                for split in splits:
                    if not (root/'results'/regime/variant/f'seed_{seed}'/'model.pt').exists():
                        continue
                    row,_,_=evaluate_run(root,regime,variant,seed,split)
                    rows.append(row)
    (root/'results'/'evaluation.json').write_text(json.dumps(rows,indent=2))
    return rows

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',default='.')
    args=p.parse_args();print('evaluated',len(evaluate_all(args.root)),'condition/run/split rows')
