import argparse,json
from pathlib import Path
from .train import fit
p=argparse.ArgumentParser();p.add_argument('--root',default='.')
p.add_argument('--iterations',type=int,default=160);p.add_argument('--max-jobs',type=int,default=9)
a=p.parse_args()
root=Path(a.root);done=0
for regime in ('R0','R1','R2','R3'):
 for variant in ('M0','M1','M2','M3','M4'):
  for seed in (11,22,33):
   if (root/'results'/regime/variant/f'seed_{seed}'/'model.pt').exists():continue
   _,v=fit(root,regime,variant,seed=seed,iterations=a.iterations,lambda_pen=.1,out=root/'results')
   print(regime,variant,seed,'val',v['best_val_mse'],'k',v['fitted_k'],flush=True)
   done+=1
   if done>=a.max_jobs:raise SystemExit(0)
