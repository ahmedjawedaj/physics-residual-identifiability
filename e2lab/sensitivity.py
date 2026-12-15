"""Post hoc sensitivity study. Dedicated outputs; never overwrite primary run.

Training uses train trajectories; checkpoint selection uses val trajectories.
The test split is evaluated only after each checkpoint is selected.
All combinations are retained, including worse outcomes.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from .train import fit, read_split
from .models import rollout


def eval_trained(model, root, regime, split):
    states, edges, dt = read_split(root,regime,split)
    model.eval()
    with torch.no_grad():
        y=rollout(model,states[:,0],edges,dt,200)
        return float(torch.sqrt((y[:,-1]-states[:,-1]).square().mean()))


def study(root, regimes=('R1','R2'), variants=('M3','M4'),
          seeds=(11,22,33), lambdas=(0.,.001,.01,.1), iterations=160):
    root=Path(root)
    records=[]
    for regime in regimes:
        for variant in variants:
            for lam in lambdas:
                for seed in seeds:
                    model,info=fit(root,regime,variant,seed=seed,iterations=iterations,
                                   lambda_pen=lam,out=None)
                    z={'regime':regime,'variant':variant,'lambda':lam,'seed':seed,
                       'iterations':iterations,'best_iter':info['best_iter'],
                       'validation_mse':info['best_val_mse'],
                       'estimated_k':info['fitted_k'],
                       'heldout_rmse_200':eval_trained(model,root,regime,'test')}
                    records.append(z)
                    print(regime,variant,lam,seed,'val',round(z['validation_mse'],9),
                          'k',round(z['estimated_k'],5),'rmse',round(z['heldout_rmse_200'],5),flush=True)
    out=root/'results'/'sensitivity.json'
    out.write_text(json.dumps(records,indent=2))
    return records

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='.')
    p.add_argument('--iterations',type=int,default=160)
    a=p.parse_args();study(a.root,iterations=a.iterations)
