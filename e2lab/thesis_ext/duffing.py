"""Prospective controlled E2 benchmark on forced, damped Duffing oscillators.

This is a LOCAL synthetic benchmark, not a published or experimental dataset.
Model optimization sees only noisy states and controls in train/validation.
Truth is used for held-out evaluation and scientific checks only.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import torch
from torch import nn

@dataclass(frozen=True)
class Settings:
    dt: float = 0.06
    steps: int = 90
    k: float = 1.1
    c: float = 0.22
    beta: float = 0.45
    noise_std: float = 0.012
    train_n: int = 90
    val_n: int = 24
    test_n: int = 32
    ood_n: int = 32
    train_amplitude: float = 0.8
    ood_amplitude: float = 2.0
    train_init: float = 0.5
    ood_init: float = 1.15

def sha(path:Path)->str:
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for p in iter(lambda:f.read(1<<20),b''):h.update(p)
    return h.hexdigest()

def derivative_numpy(z,u,k,c,beta):
    x,v=z[...,0],z[...,1]
    return np.stack((v,u-k*x-c*v-beta*x*x*x),-1)

def numerical_reference(z0,u,s:Settings,k=None,c=None,beta=None):
    """Independent NumPy RK4 reference, takes piecewise-constant external force."""
    k=s.k if k is None else k;c=s.c if c is None else c;beta=s.beta if beta is None else beta
    z0=np.asarray(z0,dtype=np.float64);u=np.asarray(u,dtype=np.float64)
    if u.ndim!=2 or z0.shape!=(u.shape[0],2):raise ValueError('shape mismatch')
    n,t=u.shape;out=np.empty((n,t,2),dtype=np.float64)
    z=z0.copy();h=s.dt/8
    for j in range(t):
        out[:,j]=z
        if j==t-1:break
        for _ in range(8):
            a=derivative_numpy(z,u[:,j],k,c,beta)
            b=derivative_numpy(z+.5*h*a,u[:,j],k,c,beta)
            cc=derivative_numpy(z+.5*h*b,u[:,j],k,c,beta)
            d=derivative_numpy(z+h*cc,u[:,j],k,c,beta)
            z=z+(h/6)*(a+2*b+2*cc+d)
    return out

def controls(rng,n,steps,amp):
    u=np.empty((n,steps),dtype=np.float64)
    for i in range(n):
        j=0
        while j<steps:
            duration=int(rng.integers(6,19))
            u[i,j:j+duration]=rng.uniform(-amp,amp)
            j+=duration
    return u

def generate(root:Path,seed:int,s:Settings=Settings()):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    manifest=root/'manifest.json'
    spec={'seed':int(seed),'settings':asdict(s),'source':'locally_generated_Duffing; NOT published benchmark data'}
    if manifest.exists():
        old=json.loads(manifest.read_text())
        if old['config']!=spec:raise ValueError('dataset config mismatch')
        if any(not (root/n).exists() or sha(root/n)!=old['files'][n] for n in old['files']):
            raise ValueError('dataset tampered or missing')
        return old
    rng=np.random.default_rng(seed)
    files={}
    for split,n in [('train',s.train_n),('val',s.val_n),('test',s.test_n),('ood_excitation',s.ood_n),('ood_parameters',s.ood_n)]:
        ood=split.startswith('ood')
        amp=s.ood_amplitude if ood else s.train_amplitude
        init=s.ood_init if ood else s.train_init
        u=controls(rng,n,s.steps,amp)
        z0=rng.uniform(-init,init,size=(n,2))
        coeff=(s.k*1.35,s.c*1.7,s.beta*1.4) if split=='ood_parameters' else (s.k,s.c,s.beta)
        state=numerical_reference(z0,u,s,*coeff)
        measured=state+rng.normal(0,s.noise_std,size=state.shape)
        if not np.isfinite(state).all():raise FloatingPointError('invalid trajectory')
        p=root/f'{split}.npz'
        np.savez_compressed(p,u=u.astype('float32'),observed=measured.astype('float32'),
                            reference=state.astype('float32'),dt=np.float32(s.dt))
        files[p.name]=sha(p)
    record={'config':spec,'files':files}
    manifest.write_text(json.dumps(record,indent=2,sort_keys=True))
    return record

class DuffingModel(nn.Module):
    def __init__(self,kind:str,width:int=24):
        super().__init__()
        if kind not in {'physics','neural','hybrid','correct_form'}:raise ValueError(kind)
        self.kind=kind;self.width=width
        if kind!='neural':self.logk=nn.Parameter(torch.tensor(float(np.log(.75))))
        if kind=='correct_form':
            self.logc=nn.Parameter(torch.tensor(float(np.log(.12))))
            self.logbeta=nn.Parameter(torch.tensor(float(np.log(.15))))
        if kind in {'neural','hybrid'}:
            self.network=nn.Sequential(nn.Linear(3 if kind=='neural' else 2,width),nn.Tanh(),
                             nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
            if kind=='hybrid':
                nn.init.zeros_(self.network[-1].weight);nn.init.zeros_(self.network[-1].bias)

    def accel(self,z,u):
        x,v=z[:,0],z[:,1]
        if self.kind=='neural':return self.network(torch.stack((x,v,u),-1)).squeeze(-1)
        acceleration=u-torch.exp(self.logk)*x
        if self.kind=='correct_form':
            acceleration=acceleration-torch.exp(self.logc)*v-torch.exp(self.logbeta)*x**3
        if self.kind=='hybrid':
            acceleration=acceleration+self.network(torch.stack((x,v),-1)).squeeze(-1)
        return acceleration

    def derivative(self,z,u):return torch.stack((z[:,1],self.accel(z,u)),-1)

    def simulate(self,z0,u,dt=.06,substeps=2):
        """Fully differentiable rollouts; x(t=0) is included."""
        if z0.ndim!=2 or z0.shape[-1]!=2 or u.ndim!=2 or len(z0)!=len(u):raise ValueError('shape mismatch')
        h=dt/substeps;z=z0;history=[]
        for t in range(u.shape[1]):
            history.append(z)
            if t==u.shape[1]-1:break
            for _ in range(substeps):
                ut=u[:,t]
                a=self.derivative(z,ut);b=self.derivative(z+.5*h*a,ut)
                c=self.derivative(z+.5*h*b,ut);d=self.derivative(z+h*c,ut)
                z=z+h*(a+2*b+2*c+d)/6
        return torch.stack(history,dim=1)

def read(root,split,include_reference=True):
    with np.load(Path(root)/f'{split}.npz',allow_pickle=False) as z:
        obs=z['observed'].astype('float32');u=z['u'].astype('float32');dt=float(z['dt'])
        ref=z['reference'].astype('float32') if include_reference else None
    return obs,u,dt,ref

def train(data_root,model_dir,kind,seed,updates=160,win=10,batch=32):
    data_root=Path(data_root);model_dir=Path(model_dir);model_dir.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((data_root/'manifest.json').read_text())
    config={'kind':kind,'seed':seed,'updates':updates,'win':win,'batch':batch,
            'train_sha':manifest['files']['train.npz'],'val_sha':manifest['files']['val.npz']}
    dest=model_dir/f'{kind}_seed{seed}.pt';meta=model_dir/f'{kind}_seed{seed}.json'
    if dest.exists() and meta.exists():
        saved=json.loads(meta.read_text())
        if saved['config']!=config or saved['sha256']!=sha(dest):raise ValueError('checkpoint/protocol mismatch')
        return saved
    torch.set_num_threads(1);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    # Both model selection and training access TRAIN/VAL ONLY, never reference labels.
    y,u,dt,_=read(data_root,'train',include_reference=False)
    v,vu,_,_=read(data_root,'val',include_reference=False)
    # use observed states ONLY
    y=torch.from_numpy(y);u=torch.from_numpy(u);v=torch.from_numpy(v);vu=torch.from_numpy(vu)
    model=DuffingModel(kind);opt=torch.optim.Adam(model.parameters(),lr=.008)
    best=float('inf');chosen=None;best_step=None;history=[]
    for j in range(updates):
        ix=torch.as_tensor(rng.integers(0,len(y),batch))
        start=torch.as_tensor(rng.integers(0,y.shape[1]-win,batch))
        indices=start[:,None]+torch.arange(win)[None,:]
        target=y[ix[:,None],indices]
        pred=model.simulate(target[:,0],u[ix[:,None],indices],dt,substeps=2)
        loss=((pred-target)**2).mean()
        if kind=='hybrid':loss=loss+1e-6*sum((p**2).mean() for p in model.network.parameters())
        if not torch.isfinite(loss):raise FloatingPointError('loss diverged')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if j%20==0 or j==updates-1:
            with torch.no_grad():
                # fixed, held-out-in-training VAL windows; no test OOD inspection
                starts=(3,19,37,55)
                losses=[]
                for start in starts:
                    if start+win>v.shape[1]:continue
                    vp=model.simulate(v[:,start],vu[:,start:start+win],dt,substeps=2)
                    losses.append(float(((vp-v[:,start:start+win])**2).mean()))
                vl=float(np.mean(losses))
                history.append({'step':j,'training_loss':float(loss.detach()),'validation_loss':vl})
                if vl<best:best=vl;chosen=copy.deepcopy(model.state_dict());best_step=j
    model.load_state_dict(chosen)
    ck={'kind':kind,'width':model.width,'weights':chosen,'config':config,'best_step':best_step}
    temporary=dest.with_suffix('.pending.pt')
    torch.save(ck,temporary)
    os.replace(temporary,dest)
    record={'config':config,'best_validation_mse':best,'best_step':best_step,
            'sha256':sha(dest),'history':history}
    tmpmeta=meta.with_suffix('.pending.json')
    tmpmeta.write_text(json.dumps(record,indent=2))
    os.replace(tmpmeta,meta)
    return record

def evaluate(data_root,model_dir,out,seed,forecast=35,initialization="observed"):
    if initialization not in ("observed", "oracle_clean"):
        raise ValueError("initialization must be observed or oracle_clean")
    data_root=Path(data_root);model_dir=Path(model_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((data_root/'manifest.json').read_text()); rows=[]
    for kind in ('physics','neural','hybrid','correct_form'):
        ckfile=model_dir/f'{kind}_seed{seed}.pt';record=json.loads((model_dir/f'{kind}_seed{seed}.json').read_text())
        if sha(ckfile)!=record['sha256']:raise ValueError('checkpoint sha mismatch')
        if record['config']['train_sha']!=manifest['files']['train.npz'] or record['config']['val_sha']!=manifest['files']['val.npz']:
            raise ValueError('dataset revision mismatch')
        ck=torch.load(ckfile,map_location='cpu',weights_only=True)
        model=DuffingModel(kind,ck['width']).eval();model.load_state_dict(ck['weights'])
        for split in ('test','ood_excitation','ood_parameters'):
            if sha(data_root/f'{split}.npz')!=manifest['files'][f'{split}.npz']:raise ValueError('test data changed')
            obs,u,dt,ref=read(data_root,split)
            # Operational mode uses the measured initial state. Clean-state
            # initialization is a separately labeled privileged diagnostic.
            z0=obs[:,0] if initialization=="observed" else ref[:,0]
            with torch.no_grad():
                preds=model.simulate(torch.from_numpy(z0),torch.from_numpy(u[:,:forecast]),dt,substeps=3).numpy()
            target=ref[:,:forecast]
            if not np.isfinite(preds).all():raise FloatingPointError('nonfinite forecasts')
            per_trajectory=np.sqrt(np.mean((preds-target)**2,axis=(1,2)))
            row={'model':kind,'split':split,'optimizer_seed':seed,'initialization':initialization,
                'rmse':float(np.sqrt(np.mean((preds-target)**2))),
                'rmse_position':float(np.sqrt(np.mean((preds[:,:,0]-target[:,:,0])**2))),
                'rmse_velocity':float(np.sqrt(np.mean((preds[:,:,1]-target[:,:,1])**2))),
                'final10_rmse':float(np.sqrt(np.mean((preds[:,-10:]-target[:,-10:])**2))),
                'per_trajectory_rmse':per_trajectory.tolist(),
                'k_estimated':float(torch.exp(model.logk).detach()) if kind!='neural' else None}
            rows.append(row)
            np.savez_compressed(out/f'{split}_{kind}_seed{seed}.npz',prediction=preds,reference=target,initial_observed=obs[:,0])
    (out/f'metrics_seed{seed}.json').write_text(json.dumps(rows,indent=2))
    return rows

def run(out,draws=(1301,1302),optimizer_seeds=(11,23),updates=160):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);allrows=[]
    protocol={'draws':list(draws),'optimizer_seeds':list(optimizer_seeds),'updates':updates,
              'scientific_label':'NEW LOCAL SYNTHETIC DUFFING FAMILY; not external experimental data'}
    p=out/'FROZEN_PROTOCOL.json'
    if p.exists() and json.loads(p.read_text())!=protocol:raise ValueError('frozen protocol changed')
    p.write_text(json.dumps(protocol,indent=2))
    for draw in draws:
        data=out/'datasets'/str(draw);generate(data,draw)
        for seed in optimizer_seeds:
            ck=out/'checkpoints'/str(draw)
            for kind in ('physics','neural','hybrid','correct_form'):
                train(data,ck,kind,seed,updates=updates)
                print(f'trained {draw} {seed} {kind}',flush=True)
            rows=evaluate(data,ck,out/'evaluations'/str(draw)/str(seed),seed)
            allrows.extend([dict(row,dataset_seed=draw) for row in rows])
    (out/'ALL_RESULTS.json').write_text(json.dumps(allrows,indent=2))
    return allrows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--updates',type=int,default=160)
    a=p.parse_args();run(a.out,updates=a.updates)
