"""Exploratory gauge-invariant excitation diagnostic (not yet a novel method).

Compute coefficient from total learned force over an evaluation distribution.
It is invariant under the exact learned k/residual gauge transformation.
For multiple excitation populations, its shift measures the chosen projection's
population dependence; it NEVER proves the assigned k is uniquely identified.
"""
import json
from pathlib import Path
import numpy as np
import torch
from .models import GraphDynamics
from .physics import REGIMES


def learned_projection(model,states,edges,chunk=512):
    s=np.asarray(states,dtype=np.float32)
    e=torch.from_numpy(np.asarray(edges,dtype=np.int64).copy())
    sf=s.reshape(-1,2,s.shape[-1]);num=0.;den=0.
    model.eval()
    with torch.no_grad():
        for start in range(0,len(sf),chunk):
            x=torch.from_numpy(sf[start:start+chunk])
            d,prior,resid=model.forces(x,e)
            F=prior+resid
            num+=(d*F).double().sum().item()
            den+=(d*d).double().sum().item()
    return float(num/den)


def compare_excitation(root,variants=('M2','M4'),seed=11):
    root=Path(root);rows=[]
    for regime in ('R0','R1','R2','R3'):
        for modelname in variants:
            path=root/'results'/regime/modelname/f'seed_{seed}'/'model.pt'
            pkg=torch.load(path,map_location='cpu',weights_only=True)
            model=GraphDynamics(pkg['variant'],hidden=pkg['hidden']);model.load_state_dict(pkg['weights'])
            vals={}
            for split in ('train','ood_energy'):
                with np.load(root/'data'/f'{regime}_{split}.npz') as f:
                    states=f['states'];edges=f['edges'].copy()
                vals[split]=learned_projection(model,states,edges)
            rows.append({'regime':regime,'model':modelname,'seed':seed,
                'learned_k_train_projection':vals['train'],
                'learned_k_high_excitation_projection':vals['ood_energy'],
                'projection_shift':vals['ood_energy']-vals['train'],
                'note':'Gauge invariant slope of TOTAL learned force; exploratory diagnostic only'})
    dest=root/'runs'/'cycle12_diagnostic';dest.mkdir(parents=True,exist_ok=True)
    (dest/'diagnostic.json').write_text(json.dumps(rows,indent=2))
    return rows

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',default='.');a=p.parse_args();print(json.dumps(compare_excitation(a.root),indent=2))
