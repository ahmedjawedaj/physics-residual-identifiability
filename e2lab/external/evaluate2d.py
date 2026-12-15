"""Out-of-distribution graph-size and repeated-checkpoint evaluation."""
from pathlib import Path
import json
import numpy as np
from .train2d import load_split,infer


def evaluate(checkpoint,root,split='test',horizon=30):
    states,graphs,dt,ids=load_split(root,split)
    horizon=min(horizon,states.shape[1]-1)
    pred=infer(checkpoint,states[:,0],graphs,steps=horizon)
    tr=states[:,:horizon+1].numpy()
    d=pred-tr
    return {'model':Path(checkpoint).stem,'split':split,'num_graphs':len(states),'num_nodes':states.shape[-1],
      'steps':horizon, 'position_rmse_at_horizon':float(np.sqrt(np.mean(d[:,-1,0]**2))),
      'velocity_rmse_at_horizon':float(np.sqrt(np.mean(d[:,-1,1]**2))),
      'position_rmse_over_rollout':float(np.sqrt(np.mean(d[:,1:,0]**2)))}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--checkpoints',required=True);p.add_argument('--test',required=True);p.add_argument('--ood',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();res=[]
    for ck in sorted(Path(a.checkpoints).glob('M*.pt')):
        for root in (a.test,a.ood):res.append(evaluate(ck,root))
    Path(a.out).write_text(json.dumps(res,indent=2))
    print(json.dumps(res,indent=2))
