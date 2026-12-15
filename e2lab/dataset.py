"""Deterministic, leakage-resistant synthetic trajectories.

Training file contains states and graph ONLY, never true coefficients, forces, or
accelerations. Oracle metadata is stored in a separate path for evaluation.
"""
from pathlib import Path
import json, hashlib
import numpy as np
from .physics import REGIMES, graph, initial_state, simulate

SPLITS={'train':200,'val':40,'test':40}

def trajectories(regime,split,n,seed=651,ood=False,topology='chain',steps=201):
    # Separate generators, deterministic per split and regime; never split windows from a shared trajectory.
    codes={'train':11,'val':23,'test':37,'ood_energy':41,'ood_size':43,'ood_topology':43}
    rng=np.random.default_rng(np.random.SeedSequence([seed,ord(regime[-1]),codes[split]]))
    edges=graph(topology,n)
    states=[]; ids=[]
    for j in range(SPLITS.get(split,40)):
        y0=initial_state(rng,n=n,amplitude=(1.1 if ood else .55), vel_amplitude=.2)
        _, x=simulate(y0,edges,regime=regime,steps=steps)
        states.append(x);ids.append(f'{regime}-{split}-{j:04}')
    return np.asarray(states,dtype=np.float32),edges,np.array(ids)

def generate(root,seed=651,steps=201):
    root=Path(root);data_dir=root/'data';oracle_dir=root/'oracle'
    data_dir.mkdir(parents=True,exist_ok=True);oracle_dir.mkdir(parents=True,exist_ok=True)
    manifests={}
    for r in REGIMES:
        entries={}
        for split in list(SPLITS)+['ood_energy','ood_size','ood_topology']:
            topology='ring' if split=='ood_topology' else 'chain'
            n=8 if split in ('ood_size','ood_topology') else 6
            s,e,ids=trajectories(r,split,n,seed,ood=split=='ood_energy',topology=topology,steps=steps)
            filename=data_dir/f'{r}_{split}.npz'
            np.savez_compressed(filename, states=s,edges=e, ids=ids, dt=np.float32(10/(steps-1)))
            entries[split]={'count':len(ids),'nodes':n,'topology':topology,
                           'state_sha256':hashlib.sha256(s.tobytes()).hexdigest(), 'ids_sha256':hashlib.sha256(ids.tobytes()).hexdigest()}
        manifests[r]=entries
    (data_dir/'manifest.json').write_text(json.dumps({'seed':seed,'steps':steps,'regimes':manifests},indent=2))
    (oracle_dir/'ground_truth.json').write_text(json.dumps(REGIMES,indent=2))
    return manifests

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',default='.')
    p.add_argument('--seed',type=int,default=651);p.add_argument('--steps',type=int,default=201)
    a=p.parse_args();generate(a.root,a.seed,a.steps)
