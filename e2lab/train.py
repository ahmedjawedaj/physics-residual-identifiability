"""Trajectory-only learning with differentiable RK4 and validation-only checkpoint selection."""
from pathlib import Path
import json, copy, argparse, time
import numpy as np
import torch
from .models import GraphDynamics,rollout

def read_split(root,regime,split):
    with np.load(Path(root)/'data'/f'{regime}_{split}.npz') as f:
        return torch.from_numpy(f['states']),torch.from_numpy(f['edges'].copy()),float(f['dt'])

def sample_windows(states,horizon,batch_size,rng):
    n,t,_,_=states.shape
    i=torch.from_numpy(rng.integers(0,n,size=batch_size,dtype=np.int64))
    j=torch.from_numpy(rng.integers(0,t-horizon,size=batch_size,dtype=np.int64))
    indices=j[:,None]+torch.arange(horizon+1)[None,:]
    return states[i[:,None],indices]

def fit(root,regime,variant,seed=11,iterations=120,horizon=5,batch=40,
        lambda_pen=.01,hidden=16,out=None,fixed_k=None):
    torch.set_num_threads(1); torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    train,edges,dt=read_split(root,regime,'train')
    val,ve,vd=read_split(root,regime,'val')
    assert torch.equal(edges,ve) and abs(dt-vd)<1e-7
    model=GraphDynamics(variant,hidden=hidden)
    if fixed_k is not None:
        if model.k is None: raise ValueError('fixed k requires physics term')
        with torch.no_grad():
            model.log_k.copy_(torch.log(torch.expm1(torch.tensor(float(fixed_k)))))
        model.log_k.requires_grad_(False)
    opt=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=.012)
    best_val=np.inf;best=None;best_epoch=None
    losses=[]
    start=time.time()
    for it in range(1,iterations+1):
        model.train()
        target=sample_windows(train,horizon,batch,rng)
        forecast=rollout(model,target[:,0],edges,dt,horizon)
        obs_loss=(forecast[:,1:]-target[:,1:]).square().mean()
        reg=model.penalty(target,edges)
        loss=obs_loss/(dt*horizon)**2 + lambda_pen*reg
        if not torch.isfinite(loss).item(): raise FloatingPointError(f'nonfinite train loss at {it}')
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        if it==1 or it%max(1,iterations//8)==0 or it==iterations:
            model.eval()
            with torch.no_grad():
                target_v=sample_windows(val,horizon,min(len(val),40),np.random.default_rng(7000))
                val_error=(rollout(model,target_v[:,0],edges,dt,horizon)[:,1:]-target_v[:,1:]).square().mean().item()
            losses.append({'iteration':it,'train_mse':float(obs_loss.detach()),'val_mse':val_error,'penalty':float(reg.detach())})
            if val_error<best_val:
                best_val=val_error;best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};best_epoch=it
    model.load_state_dict(best)
    info={'regime':regime,'variant':variant,'seed':seed,'iterations':iterations,'horizon':horizon,'batch':batch,
          'lambda_pen':lambda_pen,'best_iter':best_epoch,'best_val_mse':best_val,
          'fitted_k':float(model.k.detach()) if model.k is not None else None,
          'elapsed_sec':round(time.time()-start,2),'history':losses,'fixed_k':fixed_k}
    if out:
        dest=Path(out)/regime/variant/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
        torch.save({'weights':best,'variant':variant,'hidden':hidden},dest/'model.pt')
        (dest/'train_summary.json').write_text(json.dumps(info,indent=2))
    return model,info

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='.')
    p.add_argument('--regime',choices=['R0','R1','R2','R3'],default='R2')
    p.add_argument('--variant',choices=['M0','M1','M2','M3','M4'],default='M4')
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--iterations',type=int,default=120)
    p.add_argument('--lambda-pen',type=float,default=.01)
    a=p.parse_args();_,info=fit(a.root,a.regime,a.variant,a.seed,iterations=a.iterations,lambda_pen=a.lambda_pen,out=Path(a.root)/'results')
    print(json.dumps({k:v for k,v in info.items() if k!='history'},indent=2))
