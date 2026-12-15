"""Paired independent-test/optimizer-seed evaluation for validation-selected models.

Training data is still one fixed base dataset (seed 651): multiple optimizer
seeds and independent TEST initial-state seeds, not multiple training datasets.
"""
from pathlib import Path
import json,torch
import numpy as np
from .upgrade_experiments import SEEDS,make_set,mean_ci
from .models import GraphDynamics,rollout
from .rigorous import channel_metrics

def execute(root):
    root=Path(root);out=root/'runs'/'cycle9_fair';out.mkdir(parents=True,exist_ok=True)
    p=out/'optimizer_grid_partial.json'
    rows=json.loads(p.read_text()) if p.exists() else []
    torch.set_num_threads(1)
    for reg in ('R0','R1','R2'):
        for data_seed in SEEDS:
            # no retraining or tuning during evaluation
            states,edges,dt=make_set(reg,'test',data_seed,12)
            for variant in ('M0','M2','M4','O2'):
                for train_seed in (11,22,33):
                    key=(reg,data_seed,variant,train_seed)
                    if any((r['regime'],r['data_seed'],r['variant'],r['train_seed'])==key for r in rows):continue
                    pkg=torch.load(out/reg/variant/f'seed_{train_seed}'/'model.pt',weights_only=True,map_location='cpu')
                    model=GraphDynamics(pkg['variant'],hidden=pkg['hidden']);model.load_state_dict(pkg['weights']);model.eval()
                    with torch.no_grad():
                        pred=rollout(model,torch.from_numpy(states[:,0]),torch.from_numpy(edges.copy()),dt,200).numpy()
                    metrics=channel_metrics(pred,states,(10,50,200))
                    rows.append({'regime':reg,'data_seed':data_seed,'variant':variant,'train_seed':train_seed,
                                 'fitted_k':float(model.k.detach()) if model.k is not None else None,**metrics})
                    p.write_text(json.dumps(rows,indent=2))
            print('GRID',reg,data_seed,'rows',len(rows),flush=True)
    (out/'optimizer_grid.json').write_text(json.dumps(rows,indent=2))
    summary=[]
    for reg in ('R0','R1','R2'):
        for mod in ('M0','M2','M4','O2'):
            grp=[r for r in rows if r['regime']==reg and r['variant']==mod]
            for metric in ('position_rmse_200','velocity_rmse_200'):
                seed_means=[np.mean([r[metric] for r in grp if r['data_seed']==d]) for d in SEEDS]
                summary.append({'regime':reg,'variant':mod,'metric':metric,
                                'optimizer_seeds':3,'heldout_data_seeds':5,
                                **mean_ci(seed_means)})
    (out/'optimizer_grid_summary.json').write_text(json.dumps(summary,indent=2))
    return len(rows)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',default='.');a=p.parse_args()
    print(execute(a.root))
