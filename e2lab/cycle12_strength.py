"""Pilot neural R1/R2 missing-force-strength ablation; resumable and gate-protected."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np,torch
from .upgrade_experiments import make_set
from .train_fair import fit_fair
from .train_published_projection import fit as fit_p25
from .models import GraphDynamics,rollout
from .rigorous import channel_metrics

SPEC={'R1':('c',(0.05,0.3)),'R2':('beta',(0.1,0.4))}
METHODS=('M2','M4','P25')
BASE=Path('runs/cycle12_projection/strength')

def make(root):
    for r,(parameter,values) in SPEC.items():
        for value in values:
            folder=root/BASE/f'{r}_{parameter}_{value}'
            data=folder/'data';data.mkdir(parents=True,exist_ok=True)
            for split, count in (('train',24),('val',8)):
                path=data/f'{r}_{split}.npz'
                if path.exists():continue
                s,e,dt=make_set(r,split,1401,count,**{parameter:value})
                np.savez_compressed(path,states=s,edges=e,dt=np.float32(dt))
                (path.with_suffix('.sha256')).write_text(hashlib.sha256(path.read_bytes()).hexdigest())
    return True

def fit_all(root):
    beta=json.loads((root/'runs/cycle12_projection/SELECTED_BETA.json').read_text())
    rows=[]
    for r,(param,values) in SPEC.items():
        for value in values:
            data=root/BASE/f'{r}_{param}_{value}'
            for method in METHODS:
                path=data/'fit'/method
                if (path/'run.json').exists(): info=json.loads((path/'run.json').read_text())
                elif method=='P25': _,info=fit_p25(data,r,seed=11,beta=beta[r],out=path)
                else: _,info=fit_fair(data,r,method,seed=11,lambda_pen=.01 if method=='M4' else 0.,out=path)
                rows.append({'regime':r,'force_parameter':param,'force_strength':value,'method':method,
                             'fitted_k':info['fitted_k'],'best_validation':info['best_validation']})
                (root/BASE/'fit_partial.json').write_text(json.dumps(rows,indent=2))
                print('STRENGTH FIT',r,param,value,method,flush=True)
    (root/BASE/'fit_complete.json').write_text(json.dumps(rows,indent=2))
    return len(rows)

def population_node_projection(states,edges,r,force_strength):
    n=states.shape[-1]
    i,j=edges[:,0],edges[:,1]
    d=states[:,:,0,j]-states[:,:,0,i]
    w=states[:,:,1,j]-states[:,:,1,i]
    B=np.zeros((n,len(edges)))
    for edge,(a,b) in enumerate(edges):B[a,edge]=1.;B[b,edge]=-1.
    phi=(d@B.T).reshape(-1)
    g=((force_strength*w if r=='R1' else force_strength*d**3)@B.T).reshape(-1)
    return float(1.+(phi@g)/(phi@phi))

def evaluate(root):
    missing=[]
    for r,(param,values) in SPEC.items():
        for value in values:
            for method in METHODS:
                path=root/BASE/f'{r}_{param}_{value}'/'fit'/method/'model.pt'
                if not path.exists(): missing.append(str(path))
    if missing:raise RuntimeError(f'{len(missing)} checkpoints missing: test not opened')
    rows=[];torch.set_num_threads(1)
    for r,(param,values) in SPEC.items():
        for value in values:
            folder=root/BASE/f'{r}_{param}_{value}'
            truth,e,dt=make_set(r,'test',1541,12,**{param:value})
            with np.load(folder/'data'/f'{r}_train.npz') as f: train=f['states'];edges=f['edges']
            project=population_node_projection(train[:24,::10],edges,r,value)
            for method in METHODS:
                ck=torch.load(folder/'fit'/method/'model.pt',map_location='cpu',weights_only=True)
                model=GraphDynamics(ck['variant'],hidden=ck['hidden']);model.load_state_dict(ck['weights']);model.eval()
                with torch.no_grad():pred=rollout(model,torch.from_numpy(truth[:,0]),torch.from_numpy(e.copy()),dt,200).numpy()
                rows.append({'regime':r,'force_parameter':param,'force_strength':value,'method':method,
                             'fitted_k':float(model.k.detach()),'oracle_node_projection':project,
                             **channel_metrics(pred,truth,(50,200))})
            print('STRENGTH TEST',r,param,value,flush=True)
    (root/BASE/'holdout_rows.json').write_text(json.dumps(rows,indent=2))
    return len(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--stage',choices=['prepare','fit','evaluate','all'],default='all')
    a=p.parse_args();root=Path(a.root)
    if a.stage in ('prepare','all'):print('prepared',make(root))
    if a.stage in ('fit','all'):print('fit count',fit_all(root))
    if a.stage in ('evaluate','all'):print('evaluation count',evaluate(root))
