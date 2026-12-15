"""Trainable scalar input-output second-order dynamics baseline and hybrid.

A Stuttgart-compatible *interface*, not an evaluation on the Stuttgart release.
Supports a partially observed coupled physical system with measured y and u.
No private latent states, true coefficients, or reference forces are used for fitting.
"""
from __future__ import annotations
import copy,random,json
from pathlib import Path
import numpy as np
import torch
from torch import nn

HISTORY=4

class ScalarDynamics(nn.Module):
    def __init__(self, variant='hybrid',width=32):
        super().__init__()
        assert variant in ('physics','neural','hybrid')
        self.variant=variant
        if variant!='neural':
            self.raw_k=nn.Parameter(torch.tensor(.1))
            self.raw_b=nn.Parameter(torch.tensor(.0))
        if variant!='physics':
            self.net=nn.Sequential(nn.Linear(HISTORY*2,width),nn.Tanh(),
                                   nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
            nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self, yh, uh, dt):
        cur=yh[:,-1];prev=yh[:,-2]
        k=torch.nn.functional.softplus(self.raw_k) if self.variant!='neural' else 0
        # Baseline has a learnable effective input coefficient; delayed forcing
        # may not be representable in the mechanistic part.
        b=self.raw_b if self.variant!='neural' else 0
        accel= -k*cur+b*uh[:,-1]
        if self.variant!='physics':
            features=torch.cat([yh,uh],dim=-1)
            accel=accel+self.net(features).squeeze(-1)
        return 2*cur-prev+dt*dt*accel


def rollout(model,y_history,u_history,u_future,dt,steps):
    # histories: (B,HISTORY), future input: (B,steps)
    yh=y_history
    uh=u_history
    preds=[]
    for i in range(steps):
        nexty=model(yh,uh,dt)
        preds.append(nexty)
        yh=torch.cat((yh[:,1:],nexty[:,None]),dim=1)
        uh=torch.cat((uh[:,1:],u_future[:,i:i+1]),dim=1)
    return torch.stack(preds,dim=1)


def _load(root,split):
    with np.load(Path(root)/f'{split}.npz',allow_pickle=False) as data:
        out={k:torch.from_numpy(data[k].astype(np.float32)) for k in ('u','y')}
        # Original published observations do NOT provide an unnoised target.
        # Never manufacture a clean reference by copying observed outputs.
        if 'y_clean' in data.files:
            out['y_clean']=torch.from_numpy(data['y_clean'].astype(np.float32))
        return out,float(data['dt'])


def sample_batch(data,rng,batch,steps):
    u,y=data['u'],data['y'];N,T=y.shape
    n=rng.integers(0,N,size=batch)
    start=rng.integers(HISTORY+1,T-steps,size=batch)
    n=torch.as_tensor(n,dtype=torch.long)
    start=torch.as_tensor(start,dtype=torch.long)
    hidx=start[:,None]-HISTORY+torch.arange(HISTORY)
    findex=start[:,None]+torch.arange(steps)
    return y[n[:,None],hidx],u[n[:,None],hidx],u[n[:,None],findex],y[n[:,None],findex]


def fixed_val(model,data,dt,steps=12):
    # Validation only. Fixed starts evaluated on entire val set.
    y,u=data['y'],data['u'];start=16
    yh=y[:,start-HISTORY:start];uh=u[:,start-HISTORY:start]
    with torch.no_grad():pred=rollout(model,yh,uh,u[:,start:start+steps],dt,steps)
    return float(((pred-y[:,start:start+steps])**2).mean())


def test_result(model,data,dt,steps=20):
    # Return both observation RMSE and clean-truth RMSE; only y,u are fed in.
    y,u=data['y'],data['u'];clean=data.get('y_clean');start=16
    with torch.no_grad():pred=rollout(model,y[:,start-HISTORY:start],u[:,start-HISTORY:start],u[:,start:start+steps],dt,steps)
    p=pred.numpy();t=y[:,start:start+steps].numpy()
    clean_target=clean[:,start:start+steps].numpy() if clean is not None else None
    r={'rmse_clean':float(np.sqrt(np.mean((p-clean_target)**2))) if clean_target is not None else None,
       'rmse_step20_clean':float(np.sqrt(np.mean((p[:,-1]-clean_target[:,-1])**2))) if clean_target is not None else None,
       'rmse_observed':float(np.sqrt(np.mean((p-t)**2))),
       'predictions':p,'truth':t}
    return r


def train(root,out,seed=0,iters=500,width=32,lr=.004):
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    rng=np.random.default_rng(seed)
    train_data,dt=_load(root,'train');val_data,_=_load(root,'val')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    summary=[]
    for variant in ('physics','neural','hybrid'):
        model=ScalarDynamics(variant,width)
        optim=torch.optim.Adam(model.parameters(),lr=lr)
        best=float('inf');best_state=None;best_iter=None
        for it in range(iters):
            yh,uh,uf,ytrue=sample_batch(train_data,rng,24,8)
            pred=rollout(model,yh,uh,uf,dt,8)
            loss=((pred-ytrue)**2).mean()
            if not torch.isfinite(loss):raise FloatingPointError(f'{variant} nonfinite train loss {it}')
            optim.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);optim.step()
            if it%20==0 or it==iters-1:
                vl=fixed_val(model,val_data,dt)
                if vl<best:best=vl;best_state=copy.deepcopy(model.state_dict());best_iter=it
        model.load_state_dict(best_state);model.eval()
        ck={'variant':variant,'width':width,'weights':best_state,'dt':dt,'train_source':str(root),
            'seed':seed,'best_iteration':best_iter}
        torch.save(ck,out/f'{variant}.pt')
        record={'variant':variant,'seed':seed,'best_iteration':best_iter,'best_val_mse':best,
                'k':float(torch.nn.functional.softplus(model.raw_k).detach()) if variant!='neural' else None,
                'b':float(model.raw_b.detach()) if variant!='neural' else None}
        # Critically: held-out data are only loaded after all model/variant
        # training and checkpoint selection are finished.
        summary.append(record)
        print(json.dumps(record),flush=True)
    (out/'training_only.json').write_text(json.dumps(summary,indent=2))
    return summary


def evaluate(root,run,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    metrics=[]
    for split in ('test','ood'):
        data,dt=_load(root,split)
        for variant in ('physics','neural','hybrid'):
            checkpoint=torch.load(Path(run)/f'{variant}.pt',map_location='cpu',weights_only=True)
            m=ScalarDynamics(variant,int(checkpoint['width']))
            m.load_state_dict(checkpoint['weights']);m.eval()
            r=test_result(m,data,dt)
            name=f'{split}_{variant}'
            np.savez_compressed(out/f'{name}.npz',predictions=r.pop('predictions'),truth=r.pop('truth'),dt=np.float32(dt))
            metrics.append({'split':split,'variant':variant,**r})
    (out/'results.json').write_text(json.dumps(metrics,indent=2))
    return metrics

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--data',required=True)
    p.add_argument('--run',required=True);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--iterations',type=int,default=500)
    a=p.parse_args()
    train(a.data,a.run,seed=a.seed,iters=a.iterations)
    print(json.dumps(evaluate(a.data,a.run,Path(a.run)/'heldout'),indent=2))
