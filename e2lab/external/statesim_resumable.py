"""Safe, resumable Stage 5 trainer. Only local training and validation data are opened.

Optimizer/RNG/checkpoint selections survive tool timeouts. The output's
completed checkpoint is written atomically only after target iterations.
"""
from __future__ import annotations
import copy, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .statesim_mechanistic_hybrid import FourMassDynamics,load_split


def train_chunk(data_root, out, variant, seed=11, total_steps=100,
                chunk_size=20, horizon=64, batch=8, lr=.004, substeps=2):
    if variant not in ('structured','hybrid'):raise ValueError(variant)
    torch.set_num_threads(1)
    path=Path(out);path.mkdir(parents=True,exist_ok=True)
    progress=path/f'{variant}_seed{seed}.resume.pt'
    final=path/f'{variant}_seed{seed}.pt'
    expected={'variant':variant,'seed':seed,'total_steps':total_steps,'horizon':horizon,
              'batch':batch,'lr':lr,'substeps':substeps,'data_root':str(data_root)}
    if final.exists():
        c=torch.load(final,weights_only=True,map_location='cpu')
        if c.get('training_settings') != expected:
            raise ValueError('Existing final checkpoint has different training settings')
        return {'status':'complete','completed_steps':total_steps,'final':str(final)}
    train=load_split(data_root,'train');val=load_split(data_root,'val')
    model=FourMassDynamics(variant)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    rng=np.random.default_rng(seed)
    history=[];best=float('inf');best_step=None;best_state=None;start=0
    if progress.exists():
        state=torch.load(progress,weights_only=True,map_location='cpu')
        if state['settings']!=expected:
            raise ValueError('Refusing to resume with modified experiment settings')
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        rng.bit_generator.state=json.loads(state['rng_state_json'])
        history=state['history'];best=state['best'];best_step=state['best_step'];best_state=state['best_state']
        start=state['completed_steps']
    else:
        torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
        # Model already initialized before manual_seed; re-initialize here to
        # make initial weights deterministic for both interrupted/uninterrupted paths.
        model=FourMassDynamics(variant)
        opt=torch.optim.Adam(model.parameters(),lr=lr)
    if start >= total_steps:raise RuntimeError('Progress file indicates completion without final checkpoint')
    end=min(start+chunk_size,total_steps)
    for it in range(start,end):
        ids=torch.as_tensor(rng.integers(0,len(train['u']),batch),dtype=torch.long)
        pred=model.integrate(train['u'][ids],train['dt'],substeps,horizon)
        loss=F.mse_loss(pred,train['y'][ids,:horizon])
        if variant=='hybrid':
            loss=loss+1e-5*sum((p*p).mean() for p in model.residual.parameters())
        if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite train loss {it}')
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if it%10==0 or it==total_steps-1:
            with torch.no_grad():
                vl=float(F.mse_loss(model.integrate(val['u'],val['dt'],substeps,horizon),val['y'][:,:horizon]))
                history.append({'step':it,'val_mse':vl,'train_objective':float(loss)})
                if vl<best:
                    best=vl;best_step=it;best_state=copy.deepcopy(model.state_dict())
    state={'settings':expected,'model':model.state_dict(),'optimizer':opt.state_dict(),
           'rng_state_json':json.dumps(rng.bit_generator.state), 'history':history,
           'completed_steps':end,'best':best,'best_step':best_step,'best_state':best_state}
    tmp=progress.with_suffix('.part')
    torch.save(state,tmp);tmp.replace(progress)
    if end==total_steps:
        model.load_state_dict(best_state);model.eval()
        record={'variant':variant,'seed':seed,'best_validation_mse':best,'best_step':best_step,
                'k_scale':float(model.scales()[0].detach()),
                'c_scale':float(model.scales()[1].detach()),
                'source':'locally_generated_from_published_equations_NOT_official_Stuttgart_data'}
        ck={'config':record,'weights':best_state,'training_settings':expected}
        tmp=final.with_suffix('.part')
        torch.save(ck,tmp);tmp.replace(final)
        (path/f'{variant}_seed{seed}_training.json').write_text(json.dumps({'config':record,'history':history},indent=2))
        return {'status':'complete','completed_steps':end,'record':record}
    return {'status':'partial','completed_steps':end,'remaining':total_steps-end,'best_val_mse':best}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--variant',required=True,choices=['structured','hybrid'])
    p.add_argument('--seed',type=int,default=11);p.add_argument('--total',type=int,default=100)
    p.add_argument('--chunk',type=int,default=20);p.add_argument('--lr',type=float,default=.004)
    p.add_argument('--horizon',type=int,default=64);args=p.parse_args()
    print(json.dumps(train_chunk(args.data,args.out,args.variant,args.seed,args.total,args.chunk,args.horizon,8,args.lr,2),indent=2))
