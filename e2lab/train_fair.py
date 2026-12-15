"""Improved trajectory-only training with deterministic multi-horizon validation.

Distinct from frozen Cycle7 trainer. Model selection uses validation ONLY.
No test-set access and no oracle coefficient/force inputs.
"""
from pathlib import Path
import argparse, json, time, copy, hashlib
import numpy as np
import torch
from .train import read_split,sample_windows
from .models import GraphDynamics,rollout


def multi_horizon_validation(model,states,edges,dt,scales,starts=(0,40,80,120),horizons=(5,25,50),n_trajectories=8):
    model.eval()
    T=states.shape[1];idxs=[s for s in starts if s+max(horizons)<T]
    if not idxs:raise ValueError('No valid validation windows')
    losses={h:[] for h in horizons}
    with torch.no_grad():
        for st in idxs:
            obs=states[:n_trajectories,st:st+max(horizons)+1]
            pred=rollout(model,obs[:,0],edges,dt,max(horizons))
            for h in horizons:
                error=(pred[:,h]-obs[:,h])/scales
                losses[h].append(float(error.square().mean()))
    by_h={str(h):float(np.mean(losses[h])) for h in horizons}
    # Each horizon gets equal influence; training q and v scales are fixed.
    return float(np.mean(list(by_h.values()))),by_h


def fit_fair(root,regime,variant,seed=11,iterations=180,horizon=5,batch=32,
             lr=.012,lambda_pen=.01,hidden=16,fixed_k=None,eval_every=20,out=None):
    torch.set_num_threads(1);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    train,edges,dt=read_split(root,regime,'train');val,ve,vd=read_split(root,regime,'val')
    assert torch.equal(edges,ve) and abs(dt-vd)<1e-7
    scales=train.std(dim=(0,1,3),unbiased=False).clamp(min=.05).reshape(1,2,1)
    model=GraphDynamics(variant,hidden=hidden)
    if fixed_k is not None:
        if model.k is None:raise ValueError('fixed_k requires M2/M3/M4')
        with torch.no_grad():model.log_k.copy_(torch.log(torch.expm1(torch.tensor(float(fixed_k)))))
        model.log_k.requires_grad_(False)
    opt=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=lr)
    trace=[];best=np.inf;best_state=None;best_step=0;start=time.monotonic()
    for step in range(1,iterations+1):
        model.train();obs=sample_windows(train,horizon,batch,rng)
        pred=rollout(model,obs[:,0],edges,dt,horizon)
        mse=(((pred[:,1:]-obs[:,1:])/scales.unsqueeze(1))**2).mean()
        penalty=model.penalty(obs,edges)
        loss=mse/(dt*horizon)**2+lambda_pen*penalty
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        if step==1 or step%eval_every==0 or step==iterations:
            score,by_h=multi_horizon_validation(model,val,edges,dt,scales)
            trace.append({'step':step,'val_multihorizon_normalized_mse':score,'by_horizon':by_h,
                          'train_mse':float(mse.detach()),'penalty':float(penalty.detach())})
            if score<best:
                best=score;best_state={k:v.detach().clone() for k,v in model.state_dict().items()};best_step=step
    model.load_state_dict(best_state)
    info={'regime':regime,'variant':variant,'seed':seed,'iterations':iterations,'best_step':best_step,
          'best_validation':best,'fixed_k':fixed_k,'fitted_k':float(model.k.detach()) if model.k is not None else None,
          'lambda_pen':lambda_pen,'hidden':hidden,'lr':lr,'train_horizon':horizon,
          'validation_horizons':[5,25,50],'val_starts':[0,40,80,120],
          'train_scales_qv':scales.reshape(-1).tolist(),'n_val_trajectories':8,
          'parameter_count':sum(p.numel() for p in model.parameters()),
          'seconds':round(time.monotonic()-start,2),'trace':trace,
          'selection_integrity':'Only train and val files were read; test not accessed.'}
    if out:
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        torch.save({'weights':best_state,'variant':variant,'hidden':hidden},out/'model.pt')
        (out/'run.json').write_text(json.dumps(info,indent=2))
    return model,info


def experiment(root,runroot,regimes=('R0','R1','R2'),models=('M0','M2','M4','O2'),seeds=(11,)):
    runroot=Path(runroot);runroot.mkdir(parents=True,exist_ok=True)
    summaries=[]
    for reg in regimes:
        for model in models:
            for seed in seeds:
                out=runroot/reg/model/f'seed_{seed}'
                if (out/'run.json').exists():
                    info=json.loads((out/'run.json').read_text())
                else:
                    variant='M2' if model=='O2' else model
                    fixed_k=1.0 if model=='O2' else None
                    m,info=fit_fair(root,reg,variant,seed=seed,out=out,fixed_k=fixed_k,
                                    lambda_pen=.01 if model=='M4' else 0.)
                summaries.append({'regime':reg,'model':model,'seed':seed,'fitted_k':info['fitted_k'],
                                 'best_validation':info['best_validation'],'best_step':info['best_step'],
                                 'seconds':info['seconds'],'fixed_k':info['fixed_k']})
                (runroot/'runs_partial.json').write_text(json.dumps(summaries,indent=2))
                print('FAIR',reg,model,seed,'val',round(info['best_validation'],7),flush=True)
    (runroot/'runs.json').write_text(json.dumps(summaries,indent=2))
    return summaries

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='.')
    p.add_argument('--out',default='runs/cycle9_fair');p.add_argument('--seeds',default='11')
    a=p.parse_args();experiment(a.root,a.out,seeds=tuple(int(x) for x in a.seeds.split(',')))
