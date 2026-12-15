"""Resumable locked neural noise stress using observed trajectories only."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np,torch
from .upgrade_experiments import add_noise,make_set
from .train_fair import fit_fair
from .train_published_projection import fit as fit_p25
from .models import GraphDynamics,rollout
from .rigorous import channel_metrics

REGIMES=('R1','R2'); DATA_SEEDS=(1202,1203); NOISE=(.005,.02);METHODS=('M2','M4','P25')
BASE=Path('runs/cycle12_projection/noise')

def prepare(root):
    for d in DATA_SEEDS:
        for noise in NOISE:
            folder=root/BASE/f'data_{d}'/f'noise_{noise}'/'data';folder.mkdir(parents=True,exist_ok=True)
            for reg in REGIMES:
                for split in ('train','val'):
                    src=root/'runs/cycle10_multidata/data_seeds'/f'data_{d}'/'data'/f'{reg}_{split}.npz'
                    dest=folder/f'{reg}_{split}.npz'
                    if dest.exists():continue
                    with np.load(src) as f: s=f['states'];e=f['edges'];dt=float(f['dt'])
                    # A distinct deterministic noise draw per split/regime/data-seed, and
                    # both q and v observable channels are corrupted.
                    splitkey=123 if split=='train' else 456
                    rngseed=d+round(noise*1e6)*7+int(reg[-1])*11+splitkey
                    observed=add_noise(s,noise,rngseed)
                    np.savez_compressed(dest,states=observed,edges=e,dt=np.float32(dt))
                    (dest.with_suffix('.sha256')).write_text(hashlib.sha256(dest.read_bytes()).hexdigest())
    return True

def train(root):
    selected=json.loads((root/'runs/cycle12_projection/SELECTED_BETA.json').read_text())
    output=[]
    for d in DATA_SEEDS:
        for noise in NOISE:
            dataroot=root/BASE/f'data_{d}'/f'noise_{noise}'
            for reg in REGIMES:
                for method in METHODS:
                    dest=root/BASE/'fit'/f'data_{d}'/f'noise_{noise}'/reg/method
                    if (dest/'run.json').exists():info=json.loads((dest/'run.json').read_text())
                    elif method=='P25':_,info=fit_p25(dataroot,reg,seed=11,beta=selected[reg],iterations=180,out=dest)
                    else:_,info=fit_fair(dataroot,reg,method,seed=11,iterations=180,
                                         lambda_pen=.01 if method=='M4' else 0.,out=dest)
                    output.append({'data_seed':d,'noise':noise,'regime':reg,'method':method,
                                   'k':info['fitted_k'],'validation':info['best_validation']})
                    (root/BASE/'fit_partial.json').write_text(json.dumps(output,indent=2))
                    print('NOISE FIT',d,noise,reg,method,round(info['best_validation'],8),flush=True)
    (root/BASE/'fit_complete.json').write_text(json.dumps(output,indent=2))
    return len(output)

def evaluate(root):
    missing=[]
    for d in DATA_SEEDS:
        for n in NOISE:
            for r in REGIMES:
                for m in METHODS:
                    ck=root/BASE/'fit'/f'data_{d}'/f'noise_{n}'/r/m/'model.pt'
                    if not ck.exists(): missing.append(str(ck))
    if missing:raise RuntimeError(f'Refusing to read holdouts; missing {len(missing)} trained checkpoints')
    torch.set_num_threads(1);rows=[]
    for d in DATA_SEEDS:
        for r in REGIMES:
            truth,edges,dt=make_set(r,'test',9500+d-1200,12)
            for n in NOISE:
                for method in METHODS:
                    ck=torch.load(root/BASE/'fit'/f'data_{d}'/f'noise_{n}'/r/method/'model.pt',
                                  map_location='cpu',weights_only=True)
                    model=GraphDynamics(ck['variant'],hidden=ck['hidden']);model.load_state_dict(ck['weights']);model.eval()
                    with torch.no_grad(): pred=rollout(model,torch.from_numpy(truth[:,0]),torch.from_numpy(edges.copy()),dt,200).numpy()
                    rows.append({'data_seed':d,'noise':n,'regime':r,'method':method,'k':float(model.k.detach()),
                                 **channel_metrics(pred,truth,(50,200))})
            print('NOISE TEST',d,r,flush=True)
    (root/BASE/'holdout_rows.json').write_text(json.dumps(rows,indent=2))
    return len(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--stage',choices=['prepare','fit','evaluate','all'],default='all')
    a=p.parse_args();root=Path(a.root)
    if a.stage in ('prepare','all'):print('prepared',prepare(root),flush=True)
    if a.stage in ('fit','all'):print('fits',train(root),flush=True)
    if a.stage in ('evaluate','all'):print('evals',evaluate(root),flush=True)
