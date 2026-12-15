"""Resumable matched Stage5 run; never examine test before training finishes."""
import argparse,json,hashlib
from pathlib import Path
from e2lab.external.statesim_mechanistic_hybrid import run_training,evaluate

def main():
 a=argparse.ArgumentParser();a.add_argument('--data',required=True);a.add_argument('--out',required=True)
 a.add_argument('--seed',type=int,default=11);a.add_argument('--iters',type=int,default=75)
 a.add_argument('--horizon',type=int,default=64);args=a.parse_args()
 out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
 for name in ('structured','hybrid'):
  if (out/f'{name}_seed{args.seed}.pt').exists():
   print('RESUMING: existing checkpoint',name,flush=True)
   continue
  r=run_training(args.data,out,name,seed=args.seed,iters=args.iters,horizon=args.horizon,
                  batch=8,lr=.004,substeps=2)
  print('TRAINED',json.dumps(r),flush=True)
 if not all((out/f'{name}_seed{args.seed}.pt').exists() for name in ('structured','hybrid')):
  raise RuntimeError('Blocked test access until all checkpoints exist')
 rows=evaluate(args.data,out,out/'heldout',seed=args.seed,horizon=args.horizon,substeps=4)
 print('EVALUATED',json.dumps(rows),flush=True)

if __name__=='__main__': main()
