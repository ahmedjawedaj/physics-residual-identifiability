"""Stage 10: prospective, PREFIX-ONLY latent initial-state estimation.

This deliberately DOES NOT update model weights or identify true physics. The
frozen Stage 9 structured/hybrid checkpoints are evaluated on fresh synthetic
nonzero-hidden-state trajectories from the publicly described four-cart law.
Only noisy y and applied input u enter inference. Oracle x0 and y_clean are
segregated and opened AFTER prediction files are written.
This is NOT the official Stuttgart dataset.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from .statesim_mechanistic_hybrid import FourMassDynamics
from .statesim_msd_source_model import generate_input, integrate_batch
from .stuttgart_scalar import ScalarDynamics, rollout, HISTORY

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CK = ROOT/'external_bench/stage9_matched/20261117'


def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()


def checkpoint_paths(base=DEFAULT_CK):
    base=Path(base)
    return {
      'structured':base/'mechanistic_runs/structured_seed11.pt',
      'hybrid':base/'mechanistic_runs/hybrid_seed11.pt',
      'scalar_neural':base/'scalar_runs_extended/scalar_neural_seed11.pt',
      'scalar_hybrid':base/'scalar_runs_extended/scalar_hybrid_seed11.pt',
    }


def load_frozen_models(checkpoints, expected_hashes=None):
    models={}
    for key,path in checkpoints.items():
        if expected_hashes and digest(path)!=expected_hashes[key]:
            raise ValueError('checkpoint modified: '+key)
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if key in ('structured','hybrid'):
            model=FourMassDynamics(key)
            model.load_state_dict(ck['weights'])
        else:
            var=key.split('_',1)[1]
            model=ScalarDynamics(var,int(ck['width']))
            model.load_state_dict(ck['state_dict'])
        model.eval()
        for p in model.parameters():p.requires_grad_(False)
        models[key]=model
    models['oracle_coefficients']=FourMassDynamics('oracle').eval()
    return models


def generate_sealed_split(root, split, seed, n=12, steps=82, dt=.2, noise=.03,
                          amp=1.5, hold=(12,30)):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    a=root/f'{split}.npz';b=root/f'{split}_oracle_sealed.npz'
    manifest=root/f'{split}.meta.json'
    spec={'seed':seed,'n':n,'steps':steps,'dt':dt,'noise_std':noise,'amplitude':amp,'hold_steps':list(hold)}
    if a.exists() or b.exists():
        if not (a.exists() and b.exists()):raise ValueError('partial existing dataset, refusing overwrite')
        if manifest.exists():
            saved=json.loads(manifest.read_text())
            if saved['config']!=spec:raise ValueError('dataset regeneration configuration mismatch')
            if saved['observed_sha']!=digest(a) or saved['sealed_sha']!=digest(b):
                raise ValueError('dataset changed since creation')
        else:
            # Backfill manifests for previously generated Stage10 data only after
            # a deterministic re-simulation verifies both observed and sealed arrays.
            r=np.random.default_rng(seed);uu=generate_input(r,n,steps,amp,hold[0],hold[1]);zz=r.uniform(-.25,.25,(n,8))
            tt=integrate_batch(uu,x0=zz,dt=dt,substeps=8)[:,:,3]
            yy=tt+r.normal(0,noise,size=tt.shape)
            with np.load(a,allow_pickle=False) as d, np.load(b,allow_pickle=False) as o:
                if not (np.array_equal(d['u'],uu.astype('float32')) and
                        np.array_equal(d['y'],yy.astype('float32')) and
                        np.array_equal(o['x0'],zz.astype('float32')) and
                        np.array_equal(o['y_clean'],tt.astype('float32'))):
                    raise ValueError('existing data do not match deterministic generator')
            manifest.write_text(json.dumps({'config':spec,'observed_sha':digest(a),'sealed_sha':digest(b)},indent=2))
        return {'observed_sha':digest(a),'sealed_sha':digest(b)}
    rng=np.random.default_rng(seed)
    u=generate_input(rng,n,steps,amp,hold[0],hold[1]); x0=rng.uniform(-.25,.25,(n,8))
    states=integrate_batch(u,x0=x0,dt=dt,substeps=8)
    truth=states[:,:,3];y=truth+rng.normal(0,noise,size=truth.shape)
    if not np.isfinite(states).all():raise FloatingPointError('reference simulation invalid')
    # The observed data contain neither true hidden initial states nor clean truth.
    np.savez_compressed(a,u=u.astype('float32'),y=y.astype('float32'),dt=np.float32(dt))
    np.savez_compressed(b,x0=x0.astype('float32'),y_clean=truth.astype('float32'))
    manifest.write_text(json.dumps({'config':spec,'observed_sha':digest(a),'sealed_sha':digest(b)},indent=2))
    return {'observed_sha':digest(a),'sealed_sha':digest(b),
            'seed':seed,'n':n,'noise_std':noise,'amplitude':amp,'hold_steps':list(hold)}


def read_observed(root,split,sha=None):
    f=Path(root)/f'{split}.npz'
    if sha and sha!=digest(f):raise ValueError('observed dataset SHA mismatch')
    with np.load(f,allow_pickle=False) as d:
        if set(d.files)!={'u','y','dt'}:raise ValueError('unexpected observed data fields')
        u=d['u'].astype('float32');y=d['y'].astype('float32');dt=float(d['dt'])
    if u.ndim!=2 or u.shape!=y.shape or not np.isfinite(u).all() or not np.isfinite(y).all():
        raise ValueError('bad observation data')
    return u,y,dt


def estimate_z0(u,y,model,dt=.2,prefix=40,iterations=85,lr=.3,prior=1e-5,
                substeps=2):
    """Fit ONLY x0 from noisy y[:,0:prefix] and u[:,0:prefix].

    Model coefficients, neural weights, and all optimizer settings are fixed.
    """
    if not (8<=prefix<u.shape[1]):raise ValueError('invalid prefix')
    if iterations<1 or lr<=0:raise ValueError('invalid optimization settings')
    torch.set_num_threads(1)
    ut=torch.as_tensor(u,dtype=torch.float32);yt=torch.as_tensor(y,dtype=torch.float32)
    z0=torch.zeros((len(u),8),dtype=torch.float32)
    z0[:,3]=yt[:,0]
    z0=z0.detach().requires_grad_(True)
    opt=torch.optim.Adam([z0],lr=lr)
    start=float('nan');end=float('nan')
    for i in range(iterations):
        pred=model.integrate(ut,dt,substeps,limit=prefix,z0=z0)
        loss=((pred-yt[:,:prefix])**2).mean()+prior*(z0**2).mean()
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite state fit')
        if i==0:start=float(loss.detach())
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([z0],1.0);opt.step()
        end=float(loss.detach())
    return z0.detach().numpy(),{'initial_fit_loss':start,'final_fit_loss':end}


def forecast_models(observed_root, split, models, protocol, obs_sha, parts_dir=None, only_models=None):
    """Produce predictions from observed u/y, committing each model atomically.

    An interrupted job can resume from completed model outputs without
    repeating expensive per-trajectory latent-state optimization.
    """
    u,y,dt=read_observed(observed_root,split,obs_sha)
    prefix=protocol['prefix'];horizon=protocol['horizon'];length=prefix+horizon
    if length>u.shape[1]:raise ValueError('not enough observed samples')
    ut=torch.from_numpy(u)
    predictions={};fit_details={}
    if parts_dir is not None:
        parts_dir=Path(parts_dir);parts_dir.mkdir(parents=True,exist_ok=True)
    for name in ('structured','hybrid','oracle_coefficients','scalar_neural','scalar_hybrid'):
        if only_models is not None and name not in only_models:continue
        file=parts_dir/f'{name}.npz' if parts_dir is not None else None
        details=parts_dir/f'{name}.json' if parts_dir is not None else None
        if file is not None and file.exists() and details.exists():
            info=json.loads(details.read_text())
            if info['observed_sha']!=obs_sha or info['model']!=name:
                raise ValueError('cached model result mismatches observed data')
            if info['prediction_sha']!=digest(file):
                raise ValueError('cached prediction tampered')
            with np.load(file,allow_pickle=False) as part:
                predictions.update({k:part[k].copy() for k in part.files})
            if name in ('structured','hybrid','oracle_coefficients'):
                fit_details[name]=info['fit_diagnostics']
            continue
        part={};fit_info={}
        m=models[name]
        if name in ('structured','hybrid','oracle_coefficients'):
            with torch.no_grad():
                zero=torch.zeros((len(u),8),dtype=torch.float32)
                p=m.integrate(ut,dt,protocol['eval_substeps'],limit=length,z0=zero)
                part[name+'_zero']=p[:,prefix:length].numpy()
                visible=zero.clone();visible[:,3]=torch.from_numpy(y[:,0])
                v=m.integrate(ut,dt,protocol['eval_substeps'],limit=length,z0=visible)
                part[name+'_visible']=v[:,prefix:length].numpy()
            z,fit_info=estimate_z0(u,y,m,dt,prefix,protocol['iterations'],
                      protocol['learning_rate'],protocol['prior_strength'],protocol['fit_substeps'])
            with torch.no_grad():
                p=m.integrate(ut,dt,protocol['eval_substeps'],limit=length,z0=torch.from_numpy(z))
            part[name+'_fitted']=p[:,prefix:length].numpy()
            part[name+'_inferred_z0']=z
            fit_details[name]=fit_info
        else:
            with torch.no_grad():
                p=rollout(m,torch.from_numpy(y[:,prefix-HISTORY:prefix]),
                          torch.from_numpy(u[:,prefix-HISTORY:prefix]),
                          torch.from_numpy(u[:,prefix:length]),dt,horizon)
            part[name]=p.numpy()
        if file is not None:
            tmp=file.with_suffix('.partial.npz')
            np.savez_compressed(tmp,**part)
            tmp.replace(file)
            details.write_text(json.dumps({'observed_sha':obs_sha,'model':name,
                'fit_diagnostics':fit_info,'prediction_sha':digest(file)},indent=2))
        predictions.update(part)
        print(json.dumps({'completed_model':name,'split':split}),flush=True)
    return predictions,fit_details


def score_predictions(p,dataset_root,split,proto,obs_sha,sealed_sha):
    # The sealed file is read ONLY after all predictions have been produced.
    sealed=Path(dataset_root)/f'{split}_oracle_sealed.npz'
    if digest(sealed)!=sealed_sha:raise ValueError('sealed reference mismatch')
    with np.load(sealed,allow_pickle=False) as d:
        ref=d['y_clean'].copy();true_z=d['x0'].copy()
    u,y,dt=read_observed(dataset_root,split,obs_sha)
    prefix=proto['prefix'];horizon=proto['horizon'];target=ref[:,prefix:prefix+horizon]
    rows=[];errors={}
    for name,pred in p.items():
        if name.endswith('_inferred_z0'):
            errors[name]={'state_rmse_oracle_only':float(np.sqrt(np.mean((pred-true_z)**2)))}
            continue
        if pred.shape!=target.shape or not np.isfinite(pred).all():raise ValueError('bad predictions '+name)
        sq=(pred-target)**2
        rows.append({'model':name,'rmse':float(np.sqrt(sq.mean())),
                     'final5_rmse':float(np.sqrt(sq[:,-5:].mean())),
                     'n_trajectories':len(sq)})
        errors[name]=np.mean(sq,axis=1).tolist()
    # Privileged true-initial-state reference using known physical coefficients,
    # strictly after predictions are finalized.
    reference=FourMassDynamics('oracle').eval()
    with torch.no_grad():
        full=reference.integrate(torch.from_numpy(u),dt,proto['eval_substeps'],
                        limit=prefix+horizon,z0=torch.from_numpy(true_z)).numpy()[:,prefix:prefix+horizon]
    sq=(full-target)**2
    rows.append({'model':'fully_privileged_true_z0_reference','rmse':float(np.sqrt(sq.mean())),
                 'final5_rmse':float(np.sqrt(sq[:,-5:].mean())),
                 'n_trajectories':len(sq)})
    errors['fully_privileged_true_z0_reference']=np.mean(sq,axis=1).tolist()
    return rows,errors


def run(root,out,seed_list=(90101,90102,90103),n=12,protocol=None,only_seed=None,only_split=None,only_model=None):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    proto=protocol or {'prefix':40,'horizon':30,'iterations':85,'learning_rate':.3,
                      'prior_strength':1e-5,'fit_substeps':2,'eval_substeps':4,
                      'provenance':'Stage6 preset (not tuned to Stage10 held-out)'}
    checkpoints=checkpoint_paths();hashes={k:digest(v) for k,v in checkpoints.items()}
    meta={'source':'LOCAL SYNTHETIC FOUR-CART EQUATIONS; NOT OFFICIAL STUTTGART DATA',
          'training':'frozen Stage9 model weights; only per-trajectory latent x0 optimized',
          'fit_uses':['u','y observed prefix'],
          'fit_excludes':['test future y','reference y_clean','oracle true x0','parameter labels'],
          'checkpoint_sha256':hashes,'protocol':proto,
          'independent_seed_list':list(seed_list)}
    meta_path=out/'FROZEN_PROTOCOL.json'
    if meta_path.exists():
        old=json.loads(meta_path.read_text())
        if old!=meta:raise ValueError('frozen protocol mismatch')
    else:meta_path.write_text(json.dumps(meta,indent=2))
    models=load_frozen_models(checkpoints,hashes)
    rows=[];data_root=out/'datasets'
    for seed in seed_list:
        if only_seed is not None and seed!=only_seed:continue
        d=data_root/str(seed)
        for split,off,amp,hold in [('test',0,1.5,(12,30)),('ood',500,3.0,(4,12))]:
            if only_split is not None and only_split!=split:continue
            a=generate_sealed_split(d,split,seed+off,n=n,amp=amp,hold=hold)
            label=f'{seed}_{split}';prediction_path=out/'predictions'/f'{label}.npz';prediction_path.parent.mkdir(exist_ok=True)
            # Atomic-ish resumability: if checkpoint is present, validate its dataset fingerprints.
            meta_fn=out/'predictions'/f'{label}.json'
            if prediction_path.exists() and meta_fn.exists():
                before=json.loads(meta_fn.read_text())
                if before['observed_sha']!=a['observed_sha'] or before['sealed_sha']!=a['sealed_sha']:
                    raise ValueError('partial result mixed with different dataset')
                if before['prediction_sha']!=digest(prediction_path):
                    raise ValueError('final prediction checksum mismatch')
                with np.load(prediction_path,allow_pickle=False) as z:p={k:z[k] for k in z.files}
                info=before['fit_diagnostics']
            else:
                p,info=forecast_models(d,split,models,proto,a['observed_sha'],parts_dir=out/'predictions'/f'{label}_parts',only_models={only_model} if only_model else None)
                if only_model:
                    print(json.dumps({'partial_model':only_model,'seed':seed,'split':split}),flush=True)
                    continue
                np.savez_compressed(prediction_path,**p)
                meta_fn.write_text(json.dumps({'observed_sha':a['observed_sha'],
                       'sealed_sha':a['sealed_sha'],'fit_diagnostics':info,'prediction_sha':digest(prediction_path)},indent=2))
            # Reference targets are accessed after sealed predictions exist.
            result,errors=score_predictions(p,d,split,proto,a['observed_sha'],a['sealed_sha'])
            for r in result:rows.append({'data_seed':seed,'split':split,**r})
            (out/'predictions'/f'{label}_scores.json').write_text(json.dumps({'rows':result,'per_trajectory_mse':errors},indent=2))
            print(json.dumps({'seed':seed,'split':split,'scores':{x['model']:round(x['rmse'],5) for x in result}}),flush=True)
    if only_model is not None or only_seed is not None or only_split is not None:
        return {'partial_model':only_model,'completed_seed':only_seed,'completed_split':only_split,'records':len(rows)}
    summary={}
    for split in ('test','ood'):
        summary[split]={}
        for model in sorted({r['model'] for r in rows}):
            ms=[r['rmse'] for r in rows if r['split']==split and r['model']==model]
            summary[split][model]={'mean_rmse_across_draws':float(np.mean(ms)),
                                    'sd_rmse_across_draws':float(np.std(ms,ddof=1)) if len(ms)>1 else None,
                                    'per_draw':ms}
    report={'protocol':meta,'n_model_inference_records':len(rows),
            'results':rows,'summary':summary,
            'statistical_limit':'Three synthetic dataset draws; exploratory, no claim of general population significance.',
            'comparison_limit':'Structured model assumes exact force form and frozen learned parameters. Scalar models have four-history inputs; mechanics fits 40-observation prefix. These are NOT equal-prior/equal-input comparisons.'}
    (out/'STAGE10_RESULTS.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--out',required=True)
    pa.add_argument('--seeds',type=int,nargs='+',default=[90101,90102,90103]);pa.add_argument('--n',type=int,default=12);pa.add_argument('--only-seed',type=int,default=None);pa.add_argument('--only-split',choices=['test','ood'],default=None);pa.add_argument('--only-model',choices=['structured','hybrid','oracle_coefficients','scalar_neural','scalar_hybrid'],default=None)
    a=pa.parse_args();run(ROOT,out=a.out,seed_list=a.seeds,n=a.n,only_seed=a.only_seed,only_split=a.only_split,only_model=a.only_model)
