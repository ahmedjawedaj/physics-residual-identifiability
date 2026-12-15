"""Five variants x four regimes x 3 seeds, fixed predeclared exploratory setup.
NOT a fully validation-tuned hyperparameter study.
"""
import argparse,json
from pathlib import Path
from .train import fit

def run(root,iterations=120,seeds=(11,22,33)):
    rows=[]
    for regime in ('R0','R1','R2','R3'):
        for variant in ('M0','M1','M2','M3','M4'):
            for seed in seeds:
                model,info=fit(root,regime,variant,seed=seed,iterations=iterations,
                               lambda_pen=.1,out=Path(root)/'results')
                rows.append({k:val for k,val in info.items() if k!='history'})
                print(f"{regime} {variant} seed={seed} val={info['best_val_mse']:.6g} k={info['fitted_k']}",flush=True)
    (Path(root)/'results'/'training_matrix.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='.')
    p.add_argument('--iterations',type=int,default=120)
    args=p.parse_args();run(args.root,args.iterations)
