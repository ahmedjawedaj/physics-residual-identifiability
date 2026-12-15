"""Oracle-only projection diagnostic, never fed to model fitting.

For Duffing xddot=u-k*x-c*v-beta*x^3, fitting the spring-only force
under sampling distribution P picks k_eff = k+c E[xv]/E[x^2]
                                    +beta E[x^4]/E[x^2].
This is an existing least-squares identity, not a new theoretical discovery.
"""
from __future__ import annotations
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from .duffing import Settings

def project(root:Path,split:str,s:Settings=Settings()):
    with np.load(Path(root)/f'{split}.npz',allow_pickle=False) as z:
        ref=z['reference'].astype('float64')
    x=ref[:,:,0];v=ref[:,:,1];second=(x*x).mean()
    if second<1e-12:raise ValueError('not excited sufficiently')
    k,c,beta=s.k,s.c,s.beta
    if split=='ood_parameters':k*=1.35;c*=1.7;beta*=1.4
    damping_part=c*np.mean(x*v)/second
    cubic_part=beta*np.mean(x**4)/second
    return {'split':split,'k_true':k,'projection_k':float(k+damping_part+cubic_part),
            'damping_bias':float(damping_part),'cubic_bias':float(cubic_part),
            'sample_E_x2':float(second)}

def run(base:Path,out:Path):
    base=Path(base);out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in (1301,1302,1303,1304,1305):
        parent=('thesis_duffing_v1' if seed<=1302 else 'thesis_duffing_confirm')
        root=base/'external_bench'/parent/'datasets'/str(seed)
        for split in ('test','ood_excitation','ood_parameters'):
            rows.append(dict(dataset_seed=seed,**project(root,split)))
    out.write_text(json.dumps(rows,indent=2))
    return rows

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--base',default='.');p.add_argument('--out',required=True)
    a=p.parse_args();run(Path(a.base),Path(a.out))
