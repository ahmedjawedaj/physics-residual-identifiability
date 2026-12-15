"""Recompute exact test metrics from saved checkpoints; no metadata fabrication."""
import json
from pathlib import Path
import numpy as np
import torch
from .train2d import load_split,infer


def collate(root,rows=('M0','M1','M2','O1'),seeds=(2026,11,22)):
    p=Path(root)
    d=p/'data'
    ts,gs,dt,ids=load_split(d,'test')
    rec=[]
    for seed in seeds:
        chk=p/'checkpoints' if seed==2026 else p/f'replicates/seed_{seed}'
        for variant in rows:
            f=chk/f'{variant}.pt'
            if not f.exists():continue
            pred=infer(f,ts[:,0],gs,steps=30)
            true=ts[:,:31].numpy();e=pred-true
            c=torch.load(f,map_location='cpu',weights_only=True)
            from .physics2d import HybridSpring2D
            model=HybridSpring2D(c['variant'],c['hidden']);model.load_state_dict(c['weights'])
            rec.append({'variant':variant,'seed':seed,'test_pos_rmse':float(np.sqrt(np.mean(e[:,-1,0]**2))),
            'test_vel_rmse':float(np.sqrt(np.mean(e[:,-1,1]**2))),
            'k_fit':float(model.k.detach()) if model.k is not None else None,
            'c_fit':float(model.c.detach()) if model.c is not None else None,
            'saved_checkpoint':str(f)})
    (p/'collated_checkpoint_evaluation.json').write_text(json.dumps(rec,indent=2))
    summary={}
    for m in rows:
        a=[x for x in rec if x['variant']==m]
        if not a:continue
        summary[m]={'n_seeds':len(a),'position_rmse_mean':float(np.mean([x['test_pos_rmse'] for x in a])),
            'position_rmse_sd':float(np.std([x['test_pos_rmse'] for x in a],ddof=1)) if len(a)>1 else None,
            'velocity_rmse_mean':float(np.mean([x['test_vel_rmse'] for x in a])),
            'fitted_k':[x['k_fit'] for x in a],'fitted_c':[x['c_fit'] for x in a]}
    (p/'all_models_three_seed_summary.json').write_text(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
 import sys
 print(json.dumps(collate(sys.argv[1]),indent=2))
