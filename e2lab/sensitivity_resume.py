"""Resumable sensitivity check: one JSON per completed run, atomically committed.
Train on trajectory windows; select weights on validation; read test after selection.
Posthoc exploration; results MUST NOT be described as a prespecified confirmatory experiment.
"""
import argparse, json, os
from pathlib import Path
from .train import fit
from .sensitivity import eval_trained


def run(root='.', regime='R1',variant='M4', lambdas=(0.,0.001,0.01,0.1), seeds=(11,22,33)):
    root=Path(root);base=root/'results'/'sensitivity_runs'
    base.mkdir(parents=True,exist_ok=True)
    rows=[]
    for lam in lambdas:
        for seed in seeds:
            f=base/f'{regime}_{variant}_lam{lam:g}_seed{seed}.json'
            if f.exists():
                z=json.loads(f.read_text())
            else:
                model,info=fit(root,regime,variant,seed=seed,iterations=160,lambda_pen=lam,out=None)
                z={'regime':regime,'variant':variant,'lambda':lam,'seed':seed,
                   'iterations':160,'best_iter':info['best_iter'],'validation_mse':info['best_val_mse'],
                   'estimated_k':info['fitted_k'],
                   'heldout_rmse_200':eval_trained(model,root,regime,'test')}
                temp=f.with_suffix('.tmp');temp.write_text(json.dumps(z,indent=2));temp.replace(f)
            rows.append(z)
            print(regime,variant,'lambda',lam,'seed',seed,'k',round(z['estimated_k'],5),
                  'test200',round(z['heldout_rmse_200'],6),flush=True)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='.')
    p.add_argument('--regime',default='R1');p.add_argument('--variant',default='M4')
    args=p.parse_args();run(args.root,args.regime,args.variant)
