"""Partially-observed gray-box four-mass dynamics on the Stage 4 *local* data.

The equations/relative coefficients are based on Dany-L/statesim. Only u(t)
and noisy y(t)=position(last mass) enter fitting. All models share the
experimental initial-state assumption z(0)=0; this is NOT a valid assumption
for the official Stuttgart archive unless explicitly confirmed. Ground truth
coefficient values are used for the synthetic oracle only and for evaluation.

The structural parameter models assume the correct mass coefficients, relative
spring/damping coefficients and nonlinear Gamma law; they are privileged
mechanistic baselines, NOT a fair black-box competition with the scalar models.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

K_REF = torch.tensor([1.,.83333,.6666666,.5],dtype=torch.float32)
C_REF = torch.tensor([.25,.33333,.4166667,.5],dtype=torch.float32)
M_REF = torch.tensor([.25,.33333,.4166667,.5],dtype=torch.float32)


def gamma(z):
    return torch.where(z <= -1,z+.75,torch.where(z<1,.25*z,z-.75))


class FourMassDynamics(nn.Module):
    def __init__(self,variant='hybrid',width=16):
        super().__init__()
        if variant not in ('oracle','wrong','structured','hybrid'):
            raise ValueError(variant)
        self.variant=variant
        self.register_buffer('k_relative',K_REF.clone())
        self.register_buffer('c_relative',C_REF.clone())
        self.register_buffer('mass',M_REF.clone())
        if variant in ('structured','hybrid'):
            self.log_k=nn.Parameter(torch.log(torch.tensor(.8)))
        if variant == 'structured':
            self.log_c=nn.Parameter(torch.log(torch.tensor(.5)))
        if variant == 'hybrid':
            self.residual=nn.Sequential(nn.Linear(2,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)

    def scales(self):
        k=torch.exp(self.log_k) if hasattr(self,'log_k') else self.k_relative.new_tensor(1.)
        c=torch.exp(self.log_c) if hasattr(self,'log_c') else self.c_relative.new_tensor(.5 if self.variant in ('wrong','hybrid') else 1.)
        return k,c

    def force(self,z,u):
        # z=(B,8): positions then velocities; u=(B,) on first mass
        x,v=z[:,:4],z[:,4:]
        dx=torch.cat((-x[:,0:1], x[:,1:]-x[:,:-1]),dim=1)
        dv=torch.cat((-v[:,0:1], v[:,1:]-v[:,:-1]),dim=1)
        k_scale,c_scale=self.scales()
        joint=k_scale*self.k_relative[None,:]*gamma(dx)+c_scale*self.c_relative[None,:]*dv
        if self.variant=='hybrid':
            g=self.residual(torch.stack((dx,dv),-1)).squeeze(-1)
            joint=joint+g
        # joint 0 is wall->mass0; joint i is mass(i-1)->mass(i).
        # correct Newton assembly: mass0=joint0+joint1, interior=-joint_i + joint_{i+1}, last=-joint3.
        forces=torch.cat((joint[:,0:1]+joint[:,1:2], -joint[:,1:2]+joint[:,2:3],
                          -joint[:,2:3]+joint[:,3:4], -joint[:,3:4]),dim=1)
        forces[:,0]=forces[:,0]+u
        return forces/self.mass[None,:]

    def derivative(self,z,u):
        return torch.cat((z[:,4:],self.force(z,u)),dim=1)

    def integrate(self,u,dt=.2,substeps=2,limit=None,z0=None):
        # u (B,T), x0=zero documented in local Stage4 generator.
        B,T=u.shape
        if limit is not None:T=min(T,limit)
        z=u.new_zeros(B,8) if z0 is None else z0
        if z.shape != (B,8):
            raise ValueError(f"initial state must have shape {(B,8)}; got {tuple(z.shape)}")
        h=dt/substeps
        y=[]
        for t in range(T):
            y.append(z[:,3])
            if t==T-1:break
            for _ in range(substeps):
                uk=u[:,t]
                a=self.derivative(z,uk)
                b=self.derivative(z+.5*h*a,uk)
                c=self.derivative(z+.5*h*b,uk)
                d=self.derivative(z+h*c,uk)
                z=z+(h/6)*(a+2*b+2*c+d)
        return torch.stack(y,dim=1)


def load_split(root,name):
    with np.load(Path(root)/f'{name}.npz',allow_pickle=False) as d:
        u=torch.from_numpy(d['u'].astype(np.float32))
        y=torch.from_numpy(d['y'].astype(np.float32))
        yc=torch.from_numpy(d['y_clean'].astype(np.float32)) if 'y_clean' in d.files else None
        dt=float(d['dt'])
    return {'u':u,'y':y,'y_clean':yc,'dt':dt}


def run_training(root,out,variant,seed=11,iters=120,horizon=72,batch=12,lr=.025,substeps=2):
    if variant not in ('hybrid','structured'):raise ValueError('Trainable variants: hybrid,structured')
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    train=load_split(root,'train'); val=load_split(root,'val')
    model=FourMassDynamics(variant)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    rng=np.random.default_rng(seed)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    history=[];best=np.inf;weights=None;best_iter=None
    for it in range(iters):
        ids=torch.as_tensor(rng.integers(0,len(train['u']),batch),dtype=torch.long)
        pred=model.integrate(train['u'][ids],train['dt'],substeps,horizon)
        target=train['y'][ids,:horizon]
        loss=F.mse_loss(pred,target)
        if variant=='hybrid':
            # Mild weight penalty, hyperparameter fixed before reading any test data.
            loss=loss+1e-5*sum((p*p).mean() for p in model.residual.parameters())
        if not torch.isfinite(loss):raise FloatingPointError(f'nonfinite loss at iteration {it}')
        optimizer.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()
        if it%10==0 or it==iters-1:
            with torch.no_grad():
                # complete validation set, fixed horizon, no test leakage
                valpred=model.integrate(val['u'],val['dt'],substeps,horizon)
                vl=float(F.mse_loss(valpred,val['y'][:,:horizon]))
                history.append({'step':it,'train_mse':float(loss),'val_mse':vl})
                if vl<best:
                    best=vl;best_iter=it;weights=copy.deepcopy(model.state_dict())
    model.load_state_dict(weights);model.eval()
    record={'variant':variant,'seed':seed,'best_validation_mse':best,'best_step':best_iter,
            'k_scale':float(model.scales()[0].detach()),'c_scale':float(model.scales()[1].detach()),
            'data_root':str(root),'horizon':horizon,'substeps':substeps,'iters':iters,
            'source':'locally_generated_from_published_equations_NOT_official_Stuttgart_data'}
    torch.save({'config':record,'weights':weights},out/f'{variant}_seed{seed}.pt')
    (out/f'{variant}_seed{seed}_training.json').write_text(json.dumps({'config':record,'history':history},indent=2))
    return record


def evaluate(root,checkpoint_dir,out,seed=11,horizon=72,substeps=4):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    models={}
    for name in ('oracle','wrong'):
        models[name]=FourMassDynamics(name).eval()
    for name in ('structured','hybrid'):
        ck=torch.load(Path(checkpoint_dir)/f'{name}_seed{seed}.pt',weights_only=True,map_location='cpu')
        model=FourMassDynamics(name);model.load_state_dict(ck['weights']);models[name]=model.eval()
    rows=[]
    torch.set_num_threads(1)
    for split in ('test','ood'):
        data=load_split(root,split)
        for name,model in models.items():
            with torch.no_grad():pred=model.integrate(data['u'],data['dt'],substeps,horizon).numpy()
            # reference trajectories are generated independently, and only used for evaluation
            target=(data['y_clean'] if data['y_clean'] is not None else data['y'])[:,:horizon].numpy()
            observed=data['y'][:,:horizon].numpy()
            row={'split':split,'variant':name,'seed':seed,'horizon':horizon,
                 'rmse_clean':float(np.sqrt(np.mean((pred-target)**2))),
                 'rmse_observed':float(np.sqrt(np.mean((pred-observed)**2))),
                 'rmse_clean_last20':float(np.sqrt(np.mean((pred[:,-20:]-target[:,-20:])**2)))}
            rows.append(row)
            np.savez_compressed(out/f'{split}_{name}_seed{seed}.npz',predictions=pred,target=target,observed=observed)
    (out/f'evaluation_seed{seed}.json').write_text(json.dumps(rows,indent=2))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=11);p.add_argument('--iters',type=int,default=120)
    p.add_argument('--horizon',type=int,default=72);args=p.parse_args()
    for v in ('structured','hybrid'):
        print(json.dumps(run_training(args.data,args.out,v,args.seed,args.iters,args.horizon)),flush=True)
    print(json.dumps(evaluate(args.data,args.out,Path(args.out)/'heldout',args.seed,args.horizon),indent=2))
