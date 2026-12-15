"""Cycle 8-10 upgrades: frozen-protocol independent data draws and controlled stress.

This script DOES NOT modify old data, checkpoints, metrics, or previous reports.
All synthetic physical parameters used to generate data are stored in a separate
oracle-evaluation-only record. Fitting functions see only trajectories and graph.
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import t as student_t
from .physics import REGIMES, graph, initial_state, simulate
from .rigorous import (fit_oracle_regime,fit_parametric,rollout_parametric,
                       channel_metrics,force_metrics,physical_metrics,projection_population)
from .models import GraphDynamics, rollout

SEEDS=(901,902,903,904,905)
TEST_HORIZONS=(10,50,200)
N_TRAIN=24;N_VAL=8;N_TEST=12;STEPS=201;END=10.


def make_set(regime, split, data_seed, count, amplitude=.55, c=None,beta=None):
    code={'train':1701,'val':1702,'test':1703}[split]
    rng=np.random.default_rng(np.random.SeedSequence([data_seed,ord(regime[-1]),code,round(amplitude*1000)]))
    edges=graph('chain',6)
    override={}
    if c is not None:override['c']=c
    if beta is not None:override['beta']=beta
    states=[]
    for i in range(count):
        y0=initial_state(rng,6,amplitude=amplitude,vel_amplitude=.2)
        _,s=simulate(y0,edges,regime,steps=STEPS,end=END,override=override)
        states.append(s)
    return np.asarray(states,dtype=np.float32),edges,float(END/(STEPS-1))


def add_noise(s,fraction,seed):
    rng=np.random.default_rng(np.random.SeedSequence([seed,8877,round(fraction*1e6)]))
    out=s.astype(np.float64).copy()
    if fraction:
        scales=np.maximum(out.std(axis=(0,1,3),keepdims=True),1e-4)
        out+=rng.normal(size=out.shape)*scales*fraction
    return out.astype(np.float32)


def read_legacy(root,regime,variant,model_seed=11):
    info=torch.load(Path(root)/'results'/regime/variant/f'seed_{model_seed}'/'model.pt',map_location='cpu',weights_only=True)
    m=GraphDynamics(info['variant'],hidden=info['hidden'])
    m.load_state_dict(info['weights']);m.eval()
    return m


def mean_ci(values,level=.95):
    x=np.asarray(values,dtype=np.float64)
    mean=float(np.mean(x));n=len(x)
    if n<2: return {'n':int(n),'mean':mean,'lo':None,'hi':None}
    hw=float(student_t.ppf((1+level)/2,n-1)*np.std(x,ddof=1)/np.sqrt(n))
    return {'n':int(n),'mean':mean,'lo':mean-hw,'hi':mean+hw,
            'warning':'small number of independent data seeds; t-interval is approximate'}


def run_fresh(root,models=('M0','M2','M4'),model_seeds=(11,)):
    root=Path(root);out=root/'runs'/'cycle8_fresh';out.mkdir(parents=True,exist_ok=True)
    rows=json.loads((out/'independent_draws_partial.json').read_text()) if (out/'independent_draws_partial.json').exists() else []
    start=time.monotonic();torch.set_num_threads(1)
    for regime in REGIMES:
        for seed in SEEDS:
            if len([r for r in rows if r['regime']==regime and r['data_seed']==seed])==2+len(models)*len(model_seeds):
                continue
            trains,e,dt=make_set(regime,'train',seed,N_TRAIN)
            vals,_,_=make_set(regime,'val',seed,N_VAL)
            test,_,_=make_set(regime,'test',seed,N_TEST)
            # deterministic regeneration manifest proves split separation via initial state fingerprint.
            ids={s:hashlib.sha256(a.tobytes()).hexdigest() for s,a in [('train',trains),('val',vals),('test',test)]}
            (out/f'{regime}_{seed}_data_hashes.json').write_text(json.dumps(ids,indent=2))
            for name,basis in [('O1',None),('B5',('k','c','beta'))]:
                fit=fit_oracle_regime(trains,e,dt,regime) if basis is None else fit_parametric(trains,e,dt,basis)
                pred=rollout_parametric(test[:,0],e,dt,STEPS-1,fit['coefficients'])
                metrics=channel_metrics(pred,test,TEST_HORIZONS)
                rows.append({'regime':regime,'data_seed':seed,'model':name,'model_seed':None,
                    'basis':fit['basis'],'fitted_k':fit['coefficients']['k'],'fitted_c':fit['coefficients']['c'],
                    'fitted_beta':fit['coefficients']['beta'],'accel_rmse':fit['accel_rmse'],
                    **metrics,**force_metrics(fit['coefficients'],regime,test,e),
                    **physical_metrics(pred,e,regime)})
            for variant in models:
                for model_seed in model_seeds:
                    mod=read_legacy(root,regime,variant,model_seed)
                    with torch.no_grad():
                        pred=rollout(mod,torch.from_numpy(test[:,0]),torch.from_numpy(e.copy()),dt,STEPS-1).numpy()
                    metrics=channel_metrics(pred,test,TEST_HORIZONS)
                    rows.append({'regime':regime,'data_seed':seed,'model':variant,'model_seed':model_seed,
                        'fitted_k':float(mod.k.detach()) if mod.k is not None else None,
                        **metrics,**physical_metrics(pred,e,regime)})
            (out/'independent_draws_partial.json').write_text(json.dumps(rows,indent=2))
        print('FRESH completed',regime,'rows',len(rows),flush=True)
    (out/'independent_draws.json').write_text(json.dumps(rows,indent=2))
    summary=[]
    for reg in REGIMES:
        for mod in ('O1','B5')+tuple(models):
            selected=[r for r in rows if r['regime']==reg and r['model']==mod]
            if len(model_seeds)>1:
                selected=[r for r in selected if r['model_seed'] in (None,model_seeds[0])]
            if not selected:continue
            for metric in ('position_rmse_200','velocity_rmse_200'):
                summary.append({'regime':reg,'model':mod,'metric':metric,**mean_ci([r[metric] for r in selected])})
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    return {'rows':len(rows),'seconds':round(time.monotonic()-start,2),'seeds':list(SEEDS)}


def run_stress(root):
    root=Path(root);out=root/'runs'/'cycle10_stress';out.mkdir(parents=True,exist_ok=True)
    # Predeclared factorial-like one-variable sweeps, exploratory diagnostic; not trained GNN sweep.
    strength={'R1':[.05,.15,.30],'R2':[.10,.25,.40]}
    rows=json.loads((out/'stress_partial.json').read_text()) if (out/'stress_partial.json').exists() else []
    start=time.monotonic()
    for reg in ('R1','R2'):
        for seed in SEEDS:
            for amp in (.25,.55,1.1):
                for force in strength[reg]:
                    kw={'c':force} if reg=='R1' else {'beta':force}
                    if len([r for r in rows if r['regime']==reg and r['seed']==seed and r['amplitude']==amp and r['force_strength']==force])==3:
                        continue
                    train,e,dt=make_set(reg,'train',seed,24,amplitude=amp,**kw)
                    test,_,_=make_set(reg,'test',seed,12,amplitude=amp,**kw)
                    for noise in (0.,.005,.02):
                        observed=add_noise(train,noise,seed)
                        res=fit_parametric(observed,e,dt,basis=('k','c') if reg=='R1' else ('k','beta'),smoothing=noise>0)
                        pred=rollout_parametric(test[:,0],e,dt,STEPS-1,res['coefficients'])
                        proj=projection_population(train,e,k=1.,c=force if reg=='R1' else 0.,beta=force if reg=='R2' else 0.)
                        rows.append({'regime':reg,'seed':seed,'amplitude':amp,'force_strength':force,
                            'noise_fraction':noise,'estimated_k':res['coefficients']['k'],
                            'estimated_missing_coefficient':res['coefficients']['c' if reg=='R1' else 'beta'],
                            'projection_k_ideal':proj['k_projection'],
                            'force_rmse':float(force_metrics(res['coefficients'],reg,test,e)['force_rmse']) if force==REGIMES[reg]['c' if reg=='R1' else 'beta'] else None,
                            'position_rmse_200':channel_metrics(pred,test,(200,))['position_rmse_200'],
                            'velocity_rmse_200':channel_metrics(pred,test,(200,))['velocity_rmse_200']})
                        (out/'stress_partial.json').write_text(json.dumps(rows,indent=2))
            (out/'stress_partial.json').write_text(json.dumps(rows,indent=2))
        print('STRESS completed',reg,len(rows),flush=True)
    (out/'stress_results.json').write_text(json.dumps(rows,indent=2))
    return {'rows':len(rows),'seconds':round(time.monotonic()-start,2),'seeds':list(SEEDS)}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='.')
    p.add_argument('--stage',choices=['fresh','stress','all'],default='fresh')
    a=p.parse_args();s=time.monotonic()
    if a.stage in ('fresh','all'):print(run_fresh(a.root),flush=True)
    if a.stage in ('stress','all'):print(run_stress(a.root),flush=True)
