"""Stage 6: partial-observation latent initial-state inference.

Synthetic source-equation stress test only. Observes only measured last-cart
position and applied force. Fits trajectory-specific latent initial conditions
using PREFIX observations only, then forecasts a disjoint future segment.
No reference latent state enters estimation. The known physical equations are
privileged; this is a system-identification diagnostic, not official Stuttgart.
"""
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.integrate import solve_ivp
from .statesim_mechanistic_hybrid import FourMassDynamics
from .statesim_msd_source_model import integrate_batch, generate_input


def make_nonzero_initial_dataset(path,seed=20261114,n_train=16,n_test=16,steps=80,dt=.2,noise=.006):
    """Separate generation seeds/splits with hidden physical states not in training files."""
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    info={'kind':'stage6_local_nonzero_initial_state','not_official_stuttgart':True,
          'generator_seed':seed,'dt':dt,'steps':steps,'noise_std':noise,
          'initial_distribution':'uniform(-0.25,0.25), independent for all 8 states'}
    for name,n,offset in [('train',n_train,0),('test',n_test,1000)]:
        rng=np.random.default_rng(seed+offset)
        u=generate_input(rng,n,steps,amp=.50,hold_min=8,hold_max=18)
        x0=rng.uniform(-.25,.25,size=(n,8))
        states=integrate_batch(u,x0=x0,dt=dt,substeps=8)
        y_clean=states[:,:,3]
        y=y_clean+rng.normal(0,noise,size=y_clean.shape)
        np.savez_compressed(path/f'{name}.npz',u=u.astype('float32'),y=y.astype('float32'),
                            y_clean=y_clean.astype('float32'),dt=np.float32(dt))
        # The x0 is saved separately, out of the fit input and used ONLY to score diagnostic recovery.
        np.savez_compressed(path/f'{name}_oracle_only.npz',x0=x0.astype('float64'))
        info[f'{name}_data_sha256']=hashlib.sha256((path/f'{name}.npz').read_bytes()).hexdigest()
    (path/'manifest.json').write_text(json.dumps(info,indent=2))
    return info


def fit_initial_states(u,y,dt=.2,prefix=40,iterations=85,lr=.3,prior_strength=1e-5,
                       substeps=2,model=None):
    """Fits one state vector per trajectory; inputs: u, observed y only.

    No test future observations enter either optimization or model selection.
    The same initial-state optimizer is applied to all trajectories, and its
    hyperparameters must be fixed prior to test evaluation.
    """
    torch.set_num_threads(1)
    u=torch.as_tensor(u,dtype=torch.float32)
    y=torch.as_tensor(y,dtype=torch.float32)
    if u.ndim!=2 or y.shape!=u.shape:raise ValueError('u,y must be aligned (batch,time)')
    if not 8 <= prefix < u.shape[1]:raise ValueError('invalid observation prefix length')
    model=FourMassDynamics('oracle') if model is None else model
    for p in model.parameters():p.requires_grad_(False)
    # Initialize visible x3 with the measured initial value, other states with zero.
    z0=torch.zeros(u.shape[0],8)
    z0[:,3]=y[:,0]
    z0=z0.clone().detach().requires_grad_(True)
    opt=torch.optim.Adam([z0],lr=lr)
    history=[]
    for it in range(iterations):
        yhat=model.integrate(u,dt,substeps,limit=prefix,z0=z0)
        loss=torch.mean((yhat-y[:,:prefix])**2)+prior_strength*torch.mean(z0**2)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite initial-state fit loss')
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_([z0], 1.0)
        opt.step()
        if it%10==0 or it==iterations-1:history.append(float(loss.detach()))
    return z0.detach().cpu().numpy(), history


def evaluate(path,out,prefix=40,steps_ahead=30,iterations=85,seed=20261114):
    """Strict locked config: optimize with training examples then test only once."""
    path,out=Path(path),Path(out);out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((path/'manifest.json').read_text())
    assert meta['not_official_stuttgart'] is True
    results={'protocol':'local source-equation nonzero initial-state test',
             'not_official_stuttgart':True,'prefix':prefix,'steps_ahead':steps_ahead,
             'iterations':iterations,'substeps_fit':2,'substeps_eval':4,
             'state_prior':1e-5,'learning_rate':0.3,'metrics':{}}
    for split in ('train','test'):
        with np.load(path/f'{split}.npz',allow_pickle=False) as d:
            u=d['u'].copy();y=d['y'].copy();target=d['y_clean'].copy();dt=float(d['dt'])
        if prefix+steps_ahead>u.shape[1]:raise ValueError('horizon exceeds data')
        z,history=fit_initial_states(u,y,dt,prefix,iterations,lr=.3)
        oracle=FourMassDynamics('oracle').eval()
        torch.set_num_threads(1)
        with torch.no_grad():
            pred=oracle.integrate(torch.from_numpy(u),dt,4,limit=prefix+steps_ahead,z0=torch.from_numpy(z)).numpy()
            zero=oracle.integrate(torch.from_numpy(u),dt,4,limit=prefix+steps_ahead).numpy()
        sl=slice(prefix,prefix+steps_ahead)
        persistence=np.broadcast_to(y[:,prefix-1,None],(u.shape[0],steps_ahead))
        metrics={'inferred_state_forecast_rmse':float(np.sqrt(np.mean((pred[:,sl]-target[:,sl])**2))),
                 'zero_state_forecast_rmse':float(np.sqrt(np.mean((zero[:,sl]-target[:,sl])**2))),
                 'persistence_rmse':float(np.sqrt(np.mean((persistence-target[:,sl])**2))),
                 'prefix_observation_fit_rmse':float(np.sqrt(np.mean((pred[:,:prefix]-y[:,:prefix])**2))),
                 'fit_loss_first':history[0],'fit_loss_final':history[-1]}
        # Reference states intentionally opened only after all trajectory-specific fits are done.
        with np.load(path/f'{split}_oracle_only.npz',allow_pickle=False) as d:reference_z=d['x0']
        metrics['initial_state_rmse_oracle_only']=float(np.sqrt(np.mean((z-reference_z)**2)))
        with torch.no_grad():
            privileged_pred=oracle.integrate(torch.from_numpy(u),dt,4,limit=prefix+steps_ahead,
                                              z0=torch.from_numpy(reference_z.astype('float32'))).numpy()
        metrics['true_initial_state_oracle_forecast_rmse']=float(np.sqrt(np.mean(
            (privileged_pred[:,sl]-target[:,sl])**2)))
        np.savez_compressed(out/f'{split}_inference.npz',u=u,y_observed=y,y_reference=target,
                            z_initial_inferred=z,predicted=pred,predicted_zero=zero)
        results['metrics'][split]=metrics
    (out/'results.json').write_text(json.dumps(results,indent=2))
    return results

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--seed',type=int,default=20261114);parser.add_argument('--iters',type=int,default=85)
    args=parser.parse_args();make_nonzero_initial_dataset(args.data,args.seed)
    print(json.dumps(evaluate(args.data,args.out,iterations=args.iters),indent=2))
