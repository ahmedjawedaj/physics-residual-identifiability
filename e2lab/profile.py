import json,argparse
from pathlib import Path
import numpy as np
import torch
from .train import fit,read_split,sample_windows

def profile_one(root,regime,variant='M2',seed=11,kgrid=(.6,.8,1.,1.2,1.4),iterations=160):
    rows=[]
    for k in kgrid:
        model, info=fit(root,regime,variant,seed=seed,iterations=iterations,
                        lambda_pen=.1,fixed_k=k,out=None)
        val,edges,_=read_split(root,regime,'val')
        rng=np.random.default_rng(7000)
        target=sample_windows(val,5,40,rng)
        with torch.no_grad():
            pen=float(model.penalty(target,edges))
        rows.append({'regime':regime,'variant':variant,'k_fixed':k,'val_mse':info['best_val_mse'],
                     'sampled_projection_penalty':pen if variant=='M4' else None,
                     'val_objective_proxy':info['best_val_mse']/.25**2 + (.1*pen if variant=='M4' else 0)})
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='.')
    p.add_argument('--regime',default='R2');p.add_argument('--variant',default='M2');p.add_argument('--iters',type=int,default=160)
    args=p.parse_args()
    rows=profile_one(args.root,args.regime,args.variant,iterations=args.iters)
    loc=Path(args.root)/'results'/f'profile_{args.regime}_{args.variant}.json';loc.write_text(json.dumps(rows,indent=2))
    print(rows,flush=True)
