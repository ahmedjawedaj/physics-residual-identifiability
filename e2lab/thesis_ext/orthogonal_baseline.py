"""Phase 13: training-distribution orthogonal residual baseline for Duffing E2.

This adapts the *principle* of projection-based physical/learned decomposition.
It is NOT a reproduction of a particular published method or its results.
All projection anchors are obtained exclusively from TRAIN observed states.
The reference physical parameters are used ONLY for evaluation diagnostics.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .duffing import DuffingModel, sha, read, generate, Settings


class ProjectedHybrid(nn.Module):
    """Learned force orthogonal to x on a frozen empirical TRAIN anchor set.

    F_theta(x,v,u)=u - k*x + h_theta(x,v) - alpha_theta*x
    alpha_theta= <x,h_theta(x,v)>_P / <x,x>_P.

    This FIXES a decomposition convention; it does NOT ensure true k recovery
    when missing physics projects onto the x direction.
    """
    def __init__(self, anchors: torch.Tensor, width: int=24):
        super().__init__()
        if anchors.ndim!=2 or anchors.shape[1]!=2 or len(anchors)<8:
            raise ValueError('anchors must be [N,2], with N>=8')
        if not torch.isfinite(anchors).all() or anchors[:,0].square().sum()<=1e-8:
            raise ValueError('invalid/non-exciting anchors')
        self.width=width
        self.logk=nn.Parameter(torch.tensor(float(np.log(.75))))
        self.network=nn.Sequential(nn.Linear(2,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.register_buffer('anchors',anchors.clone().detach().float())

    def projection_coefficient(self):
        x=self.anchors[:,0]
        h=self.network(self.anchors).squeeze(-1)
        return (x*h).sum()/x.square().sum()

    def residual(self,z,alpha=None):
        alpha=self.projection_coefficient() if alpha is None else alpha
        return self.network(z).squeeze(-1)-alpha*z[:,0]

    def accel(self,z,u,alpha=None):
        return u-torch.exp(self.logk)*z[:,0]+self.residual(z,alpha)

    def derivative(self,z,u,alpha):
        return torch.stack((z[:,1],self.accel(z,u,alpha)),dim=-1)

    def simulate(self,z0,u,dt=.06,substeps=2):
        if z0.ndim!=2 or z0.shape[1]!=2 or u.ndim!=2 or len(z0)!=len(u):
            raise ValueError('shape mismatch')
        alpha=self.projection_coefficient()
        h=dt/substeps; z=z0; history=[]
        for t in range(u.shape[1]):
            history.append(z)
            if t==u.shape[1]-1:break
            for _ in range(substeps):
                ut=u[:,t]
                a=self.derivative(z,ut,alpha)
                b=self.derivative(z+0.5*h*a,ut,alpha)
                c=self.derivative(z+0.5*h*b,ut,alpha)
                d=self.derivative(z+h*c,ut,alpha)
                z=z+(h/6.0)*(a+2*b+2*c+d)
        return torch.stack(history,dim=1)


def create_anchors(train_observed: np.ndarray, train_seed: int, n_anchor:int=512):
    """Draw anchors only from measured TRAIN states; deterministic, no oracle fields."""
    arr=np.asarray(train_observed,dtype=np.float32).reshape(-1,2)
    if not np.isfinite(arr).all():raise ValueError('nonfinite measured states')
    n=min(len(arr),int(n_anchor))
    if n<8:raise ValueError('insufficient anchors')
    selected=np.random.default_rng(train_seed+1447).choice(len(arr),n,replace=False)
    return torch.from_numpy(arr[selected].copy())


def train_projected(data_dir, ck_dir, seed, updates=160, window=10, batch=32, n_anchor=512):
    """Match prior Duffing optimizers, validation windows, and rollout objective."""
    data_dir=Path(data_dir); ck_dir=Path(ck_dir); ck_dir.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((data_dir/'manifest.json').read_text())
    for split in ('train','val'):
        if sha(data_dir/f'{split}.npz') != manifest['files'][f'{split}.npz']:
            raise ValueError(f'{split} changed or corrupted')
    config={'kind':'hybrid_orth','seed':int(seed),'updates':int(updates),'win':int(window),
        'batch':int(batch),'n_anchor':int(n_anchor),
        'train_sha':manifest['files']['train.npz'],'val_sha':manifest['files']['val.npz']}
    dest=ck_dir/f'hybrid_orth_seed{seed}.pt';metap=ck_dir/f'hybrid_orth_seed{seed}.json'
    if dest.exists() and metap.exists():
        meta=json.loads(metap.read_text())
        if meta['config']!=config or meta['sha256']!=sha(dest):
            raise ValueError('checkpoint changed or training protocol mismatch')
        return meta
    y,u,dt,_=read(data_dir,'train',include_reference=False)
    v,vu,_,_=read(data_dir,'val',include_reference=False)
    anchors=create_anchors(y,seed,n_anchor)
    y=torch.from_numpy(y);u=torch.from_numpy(u);v=torch.from_numpy(v);vu=torch.from_numpy(vu)
    torch.set_num_threads(1);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    model=ProjectedHybrid(anchors)
    opt=torch.optim.Adam(model.parameters(),lr=.008)
    best=float('inf');chosen=None;best_step=None;history=[]
    for step in range(updates):
        ix=torch.as_tensor(rng.integers(0,len(y),batch))
        start=torch.as_tensor(rng.integers(0,y.shape[1]-window,batch))
        indices=start[:,None]+torch.arange(window)[None,:]
        target=y[ix[:,None],indices]
        pred=model.simulate(target[:,0],u[ix[:,None],indices],dt,substeps=2)
        loss=(pred-target).square().mean()+1e-6*sum(p.square().mean() for p in model.network.parameters())
        if not torch.isfinite(loss):raise FloatingPointError('training diverged')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if step%20==0 or step==updates-1:
            with torch.no_grad():
                losses=[]
                for st in (3,19,37,55):
                    if st+window>v.shape[1]:continue
                    vp=model.simulate(v[:,st],vu[:,st:st+window],dt,substeps=2)
                    losses.append(float((vp-v[:,st:st+window]).square().mean()))
                vl=float(np.mean(losses))
                history.append({'step':step,'training_loss':float(loss.detach()),'validation_loss':vl})
                if vl<best:best=vl;chosen=copy.deepcopy(model.state_dict());best_step=step
    model.load_state_dict(chosen)
    temp=dest.with_suffix('.pending.pt')
    torch.save({'kind':'hybrid_orth','width':model.width,'weights':chosen,'config':config,'best_step':best_step},temp)
    os.replace(temp,dest)
    result={'config':config,'sha256':sha(dest),'best_validation_mse':best,'best_step':best_step,'history':history}
    tmpmeta=metap.with_suffix('.pending.json');tmpmeta.write_text(json.dumps(result,indent=2));os.replace(tmpmeta,metap)
    return result


def load_projected(data_dir,ck_dir,seed):
    p=Path(ck_dir)/f'hybrid_orth_seed{seed}.pt'; meta=json.loads(p.with_suffix('.json').read_text())
    dman=json.loads((Path(data_dir)/'manifest.json').read_text())
    if sha(p)!=meta['sha256']:raise ValueError('tampered checkpoint')
    for split in ('train','val'):
        if meta['config'][f'{split}_sha']!=dman['files'][f'{split}.npz']:
            raise ValueError('checkpoint/dataset mismatch')
        if sha(Path(data_dir)/f'{split}.npz')!=dman['files'][f'{split}.npz']:
            raise ValueError('actual dataset bytes do not match manifest')
    ck=torch.load(p,map_location='cpu',weights_only=True)
    model=ProjectedHybrid(ck['weights']['anchors'],ck['width']).eval()
    model.load_state_dict(ck['weights'])
    return model


def evaluate_projected(data_dir,ck_dir,seed,out,forecast=35):
    data_dir=Path(data_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    model=load_projected(data_dir,ck_dir,seed)
    dman=json.loads((data_dir/'manifest.json').read_text())
    rows=[]
    for split in ('test','ood_excitation','ood_parameters'):
        if sha(data_dir/f'{split}.npz')!=dman['files'][f'{split}.npz']:
            raise ValueError('test dataset hash mismatch')
        observed,controls,dt,reference=read(data_dir,split)
        with torch.no_grad():
            preds=model.simulate(torch.from_numpy(observed[:,0]),torch.from_numpy(controls[:,:forecast]),dt,substeps=3).numpy()
            k=float(torch.exp(model.logk));alpha=float(model.projection_coefficient())
        target=reference[:,:forecast]
        rows.append({'kind':'hybrid_orth','split':split,'optimizer_seed':seed,
            'initialization':'observed','rmse':float(np.sqrt(np.mean((preds-target)**2))),
            'rmse_position':float(np.sqrt(np.mean((preds[:,:,0]-target[:,:,0])**2))),
            'rmse_velocity':float(np.sqrt(np.mean((preds[:,:,1]-target[:,:,1])**2))),
            'k_estimated':k,'projection_alpha':alpha,
            'per_trajectory_rmse':np.sqrt(np.mean((preds-target)**2,axis=(1,2))).tolist()})
    (out/f'metrics_seed{seed}.json').write_text(json.dumps(rows,indent=2))
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--project-root',default='.');p.add_argument('--updates',type=int,default=160)
    p.add_argument('--draws',nargs='+',type=int,default=[1301,1302,1303,1304,1305]);p.add_argument('--seeds',nargs='+',type=int,default=[11,23]);a=p.parse_args()
    base=Path(a.project_root)/'external_bench';allrows=[]
    for draw in a.draws:
        data=base/'thesis_duffing_v1'/'datasets'/str(draw)
        if not (data/'manifest.json').exists():generate(data,draw,Settings())
        ck=base/'thesis_orth_v1'/'checkpoints'/str(draw)
        for seed in a.seeds:
            train_projected(data,ck,seed,updates=a.updates)
            for row in evaluate_projected(data,ck,seed,base/'thesis_orth_v1'/'evaluations'/str(draw)/str(seed)):
                allrows.append(dict(row,dataset_seed=draw))
            print(f'orth baseline {draw}/{seed} completed',flush=True)
    (base/'thesis_orth_v1'/'ALL_RESULTS.json').write_text(json.dumps(allrows,indent=2))
if __name__=='__main__':main()
