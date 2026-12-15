"""Train scalar I/O benchmark models with *multi-window* validation only.

Use this on the genuine Stuttgart ZIP only after checksum-verified import.
A --allow-fixture flag exists solely for importer/evaluator tests. No model
access to true hidden states, clean y or test/OOD while fitting.
"""
from __future__ import annotations
import argparse,copy,json,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .stage7_data_integrity import verify_prepared_data
from .stage8_provenance import dataset_binding, sha256_file, SCHEMA
from .stuttgart_scalar import ScalarDynamics,rollout,_load,sample_batch,HISTORY


def multival(model,data,dt,steps=12,windows=8):
    y,u=data['y'],data['u'];T=y.shape[1]
    starts=np.unique(np.linspace(HISTORY+2,T-steps,windows,dtype=int))
    with torch.no_grad():
        return float(np.mean([
            ((rollout(model,y[:,s-HISTORY:s],u[:,s-HISTORY:s],u[:,s:s+steps],dt,steps)-
               y[:,s:s+steps])**2).mean().item() for s in starts
        ]))


def train(data_root,out,seed=0,iters=500,width=32,lr=.004,allow_fixture=False,source_zip=None):
    data_root=Path(data_root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    provenance=verify_prepared_data(data_root,allow_fixture=allow_fixture,source_zip=source_zip)
    if not provenance.get('official_archive_verified',False) and not allow_fixture:
        raise ValueError('Cannot present unverified fixture data as official Stuttgart training')
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    rng=np.random.default_rng(seed)
    train,dt=_load(data_root,'train');validation,_=_load(data_root,'val')
    binding=dataset_binding(provenance)
    summary=[]
    for variant in ('physics','neural','hybrid'):
        model=ScalarDynamics(variant,width)
        opt=torch.optim.Adam(model.parameters(),lr=lr)
        best=float('inf');best_state=None;best_step=None
        for step in range(iters):
            yh,uh,uf,target=sample_batch(train,rng,24,8)
            prediction=rollout(model,yh,uh,uf,dt,8)
            loss=((prediction-target)**2).mean()
            if not torch.isfinite(loss):raise FloatingPointError(f'{variant}: nonfinite loss')
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            if step%20==0 or step==iters-1:
                score=multival(model,validation,dt,steps=12,windows=8)
                if score<best:
                    best=score;best_step=step;best_state=copy.deepcopy(model.state_dict())
        if best_state is None:raise RuntimeError('No validation checkpoint')
        ck={'variant':variant,'width':width,'weights':best_state,'dt':dt,
            'train_source':str(data_root),'seed':seed,'best_iteration':best_step,
            'dataset_binding':binding,
            'selection':'8 fixed validation windows across entire trajectory, never test/OOD'}
        torch.save(ck,out/f'{variant}.pt')
        summary.append({'variant':variant,'seed':seed,'best_val_mse':best,
                        'best_iteration':best_step,'official_archive_verified':provenance['official_archive_verified'],
                        'checkpoint_sha256':sha256_file(out/f'{variant}.pt')})
    (out/'training_only.json').write_text(json.dumps({
        'schema':SCHEMA,'seed':seed,'dataset_binding':binding,'models':summary,
        'note':'Dataset content hashes bind model weights to the reviewed imported-data revision; not an authorship signature.'
    },indent=2))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--iters',type=int,default=500)
    p.add_argument('--allow-fixture',action='store_true')
    p.add_argument('--source-zip',help='Original verified Stuttgart ZIP; overrides recorded local path')
    a=p.parse_args();print(json.dumps(train(a.data,a.out,a.seed,a.iters,allow_fixture=a.allow_fixture,source_zip=a.source_zip),indent=2))
