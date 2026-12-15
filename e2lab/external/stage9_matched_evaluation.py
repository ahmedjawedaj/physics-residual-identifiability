"""Stage 9: identical-draw observed-output benchmarking with explicit prior asymmetry.

Uses Stage 5 local *synthetic* datasets, never the official Stuttgart release.
Every model fits ONLY measured u/y; Stage 5 mechanistic checkpoints additionally
assume the correct hidden four-mass structure and the known zero initial state.
The scalar models use four noisy observation-history samples as initial conditions.
This is a matched DATA + METRIC comparison, NOT a matched-information baseline.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .stuttgart_scalar import ScalarDynamics, rollout, sample_batch, HISTORY
from .statesim_mechanistic_hybrid import FourMassDynamics

MODELS=('persistence','linear','scalar_physics','scalar_neural','scalar_hybrid',
        'structured_fit','mechanistic_hybrid','mechanistic_wrong','mechanistic_oracle')

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def read_obs(root,split):
    """Never returns y_clean, x0, or true coefficients to the training caller."""
    with np.load(Path(root)/f'{split}.npz',allow_pickle=False) as d:
        u=d['u'].copy();y=d['y'].copy();dt=float(d['dt'])
    if u.shape!=y.shape or u.ndim!=2 or dt<=0 or not np.all(np.isfinite(y)):
        raise ValueError('invalid observed trajectories')
    return {'u':torch.tensor(u),'y':torch.tensor(y)},dt

def selected_windows(T,horizon,count=4):
    if T<=HISTORY+2+horizon:raise ValueError('too short')
    return [int(s) for s in np.unique(np.linspace(HISTORY+12,T-horizon-1,count,dtype=int))]

def train_scalar_models(data_root,out,seed=11,iterations=260,batch=24,lr=0.004,
                        horizon_train=8,horizon_validation=12):
    """Shared predetermined minibatches and validation windows; checkpoint selection only on val."""
    data_root=Path(data_root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    train,dt=read_obs(data_root,'train');val,vdt=read_obs(data_root,'val')
    if abs(vdt-dt)>1e-6:raise ValueError('dt mismatch')
    binding={n:sha256(data_root/f'{n}.npz') for n in ('train','val')}
    rng=np.random.default_rng(seed)
    # A single shared, frozen minibatch schedule for all model families.
    schedule=[sample_batch(train,rng,batch,horizon_train) for _ in range(iterations)]
    starts=selected_windows(val['u'].shape[1],horizon_validation,4)
    result=[]
    for idx,variant in enumerate(('physics','neural','hybrid')):
        torch.manual_seed(seed+idx*1000);random.seed(seed+idx*1000)
        m=ScalarDynamics(variant,32)
        opt=torch.optim.Adam(m.parameters(),lr=lr)
        best=float('inf');best_state=None;best_it=None
        begin=time.monotonic()
        for it,(yh,uh,uf,ytrue) in enumerate(schedule):
            pred=rollout(m,yh,uh,uf,dt,horizon_train)
            loss=torch.mean((pred-ytrue)**2)
            if not torch.isfinite(loss):raise FloatingPointError(f'{variant} nonfinite at {it}')
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            if it%20==0 or it==iterations-1:
                with torch.no_grad():
                    scores=[]
                    for s in starts:
                        yp=rollout(m,val['y'][:,s-HISTORY:s],val['u'][:,s-HISTORY:s],
                                   val['u'][:,s:s+horizon_validation],dt,horizon_validation)
                        scores.append(float(torch.mean((yp-val['y'][:,s:s+horizon_validation])**2)))
                    vl=float(np.mean(scores))
                    if vl<best:
                        best=vl;best_it=it;best_state=copy.deepcopy(m.state_dict())
        if best_state is None:raise RuntimeError('missing best validation state')
        ck={'variant':variant,'width':32,'state_dict':best_state,'seed':seed,
            'dataset_binding':binding,'best_validation_mse':best,'selected_step':best_it,
            'training_steps':iterations,'training_source':'local_synthetic_NOT_official_Stuttgart'}
        p=out/f'scalar_{variant}_seed{seed}.pt'; torch.save(ck,p)
        result.append({'model':'scalar_'+variant,'validation_mse':best,'selected_step':best_it,
                       'training_seconds':round(time.monotonic()-begin,3),'sha256':sha256(p)})
    report={'source':'LOCAL_SOURCE_EQUATIONS_NOT_OFFICIAL_STUTTGART','dataset_binding':binding,
            'seed':seed,'steps':iterations,'validation_starts':starts,
            'training_uses':['u','y'],'training_does_not_use':['y_clean','hidden_x','test','ood'],
            'results':result}
    (out/'training_manifest.json').write_text(json.dumps(report,indent=2))
    return report

def load_models(scalar_dir,stage5_dir,seed):
    ms={}
    for variant in ('physics','neural','hybrid'):
        p=Path(scalar_dir)/f'scalar_{variant}_seed{seed}.pt'
        ck=torch.load(p,weights_only=True,map_location='cpu')
        m=ScalarDynamics(variant,int(ck['width']));m.load_state_dict(ck['state_dict']);m.eval()
        ms['scalar_'+variant]=m
    for n,v in [('structured_fit','structured'),('mechanistic_hybrid','hybrid')]:
        ck=torch.load(Path(stage5_dir)/f'{v}_seed11.pt',weights_only=True,map_location='cpu')
        m=FourMassDynamics(v);m.load_state_dict(ck['weights']);m.eval();ms[n]=m
    ms['mechanistic_wrong']=FourMassDynamics('wrong').eval()
    ms['mechanistic_oracle']=FourMassDynamics('oracle').eval()
    return ms

def evaluate(data_root,scalar_dir,stage5_dir,out,seed=11,horizon=20,window_count=4):
    """Frozen evaluation of the same trajectories/horizons; oracle clean labels only for scoring."""
    data_root=Path(data_root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    training=json.loads((Path(scalar_dir)/'training_manifest.json').read_text())
    for split in ('train','val'):
        if training['dataset_binding'][split]!=sha256(data_root/f'{split}.npz'):
            raise ValueError(f'data changed since training: {split}')
    if training['seed']!=seed:raise ValueError('seed disagreement')
    # Check that every selected scalar checkpoint is the one in the frozen training manifest.
    manifest_models={r['model']:r for r in training['results']}
    for variant in ('physics','neural','hybrid'):
        name='scalar_'+variant
        ck_path=Path(scalar_dir)/f'scalar_{variant}_seed{seed}.pt'
        if sha256(ck_path)!=manifest_models[name]['sha256']:
            raise ValueError(f'checkpoint hash changed: {name}')
        ck=torch.load(ck_path,weights_only=True,map_location='cpu')
        if ck['dataset_binding']!=training['dataset_binding']:
            raise ValueError(f'checkpoint dataset binding differs: {name}')
    models=load_models(scalar_dir,stage5_dir,seed)
    torch.set_num_threads(1)
    records=[];files=[]
    for split in ('test','ood'):
        with np.load(data_root/f'{split}.npz',allow_pickle=False) as d:
            u=torch.from_numpy(d['u'].copy());y=torch.from_numpy(d['y'].copy());
            y_clean=d['y_clean'].copy() if 'y_clean' in d.files else None
            dt=float(d['dt'])
        if y_clean is None:raise ValueError('This research fixture must have clean diagnostic targets')
        starts=selected_windows(y.shape[1],horizon,window_count)
        # Only now load clean targets to score; it never appears in training.
        with torch.no_grad():
            # Vectorize mechanistic trajectories across all selected starts.
            mech_cache={n:m.integrate(u,dt=dt,substeps=4,limit=max(starts)+horizon).numpy()
                        for n,m in models.items() if n.startswith('mech') or n=='structured_fit'}
            for start in starts:
                truth=y_clean[:,start:start+horizon]
                obs=y[:,start:start+horizon].numpy()
                h=y[:,start-HISTORY:start];uh=u[:,start-HISTORY:start]
                for name in MODELS:
                    if name=='persistence':pred=np.broadcast_to(h[:,-1:].numpy(),truth.shape).copy()
                    elif name=='linear':
                        last=h[:,-1:].numpy();d=(h[:,-1:]-h[:,-2:-1]).numpy()
                        pred=last+np.arange(1,horizon+1)[None,:]*d
                    elif name.startswith('scalar_'):
                        pred=rollout(models[name],h,uh,u[:,start:start+horizon],dt,horizon).numpy()
                    else:pred=mech_cache[name][:,start:start+horizon]
                    if pred.shape!=truth.shape:raise ValueError('shape mismatch')
                    for i in range(len(truth)):
                        err=pred[i]-truth[i];err_obs=pred[i]-obs[i]
                        records.append({'dataset':str(data_root.parent.name),'split':split,'start':start,
                                        'trajectory':int(i),'model':name,'horizon':horizon,
                                        'mse_clean':float(np.mean(err**2)),
                                        'mse_observed':float(np.mean(err_obs**2)),
                                        'mse_clean_final5':float(np.mean(err[-5:]**2))})
                    files.append({'split':split,'start':start,'model':name,
                                  'prediction_hash':hashlib.sha256(pred.tobytes()).hexdigest()})
    # Summarize correctly by trajectories and horizon windows, not treating each step as a new sample.
    summary=[]
    for split in ('test','ood'):
        for model in MODELS:
            rows=[r for r in records if r['split']==split and r['model']==model]
            summary.append({'dataset':data_root.parent.name,'split':split,'model':model,
                            'rmse_clean':float(np.sqrt(np.mean([r['mse_clean'] for r in rows]))),
                            'rmse_observed':float(np.sqrt(np.mean([r['mse_observed'] for r in rows]))),
                            'rmse_clean_final5':float(np.sqrt(np.mean([r['mse_clean_final5'] for r in rows]))),
                            'n_trajectories':int(len(set(r['trajectory'] for r in rows))),
                            'n_windows':window_count})
    report={'source':'LOCAL_SOURCE_EQUATIONS_NOT_OFFICIAL_STUTTGART',
            'comparison_type':'same_dataset_and_forecast_targets_NOT_equal_information',
            'conditioning_asymmetry':{
                'scalar':'four observed noisy outputs plus force history',
                'structured':'correct relative four-mass physics and known zero initial hidden state; integrates force from time zero'},
            'dataset_sha256':{k:sha256(data_root/f'{k}.npz') for k in ('train','val','test','ood')},
            'stage5_checkpoint_sha256':{v:sha256(Path(stage5_dir)/f'{v}_seed11.pt') for v in ('structured','hybrid')},
            'n_records':len(records),'summary':summary,'prediction_hashes':files,
            'notes':['Previously trained mechanistic controls reused without tuning on these test windows',
                     'Scalar controls trained only on matching train/val splits',
                     'Only two physical dataset draws; not formal cross-domain inference']}
    (out/'stage9_summary.json').write_text(json.dumps(report,indent=2))
    (out/'stage9_per_trajectory.json').write_text(json.dumps(records))
    return report


def cli():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--scalar-runs',required=True)
    ap.add_argument('--stage5-runs',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--seed',type=int,default=11);ap.add_argument('--steps',type=int,default=260)
    args=ap.parse_args();tr=train_scalar_models(args.data,args.scalar_runs,seed=args.seed,iterations=args.steps)
    print(json.dumps({'training':tr['results']}),flush=True)
    ev=evaluate(args.data,args.scalar_runs,args.stage5_runs,args.out,seed=args.seed)
    print(json.dumps({'evaluation':ev['summary']}),flush=True)
if __name__=='__main__':cli()
