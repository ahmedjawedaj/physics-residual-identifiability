"""Frozen-model UKF benchmark for partially observed, nonlinear four-mass systems.

The UKF receives only input u and noisy scalar y up to forecast origin. The
true eight-dimensional initial state and future clean y are sealed until scoring.
UKF is a standard estimator and this implementation claims no new algorithm.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from e2lab.external.stage10_state_adaptation import checkpoint_paths,load_frozen_models,digest
from e2lab.external.statesim_msd_source_model import generate_input,integrate_batch


def advance(model,z,u,dt=.2,substeps=2):
    """Frozen PyTorch vector-field, vectorized over UKF sigma points."""
    z=np.asarray(z,dtype=np.float64)
    if z.ndim!=2 or z.shape[1]!=8:raise ValueError('must be sigma array (n,8)')
    with torch.no_grad():
        x=torch.as_tensor(z,dtype=torch.float32)
        us=torch.full((len(x),),float(u),dtype=torch.float32)
        h=dt/substeps
        for _ in range(substeps):
            a=model.derivative(x,us);b=model.derivative(x+.5*h*a,us)
            c=model.derivative(x+.5*h*b,us);d=model.derivative(x+h*c,us)
            x=x+(h/6)*(a+2*b+2*c+d)
    out=x.numpy().astype('float64')
    if not np.isfinite(out).all():raise FloatingPointError('nonfinite transition')
    return out

def sigma_points(mean,cov,alpha=1.,beta=2.,kappa=0.):
    mean=np.asarray(mean,dtype=np.float64);cov=np.asarray(cov,dtype=np.float64)
    n=len(mean);l=alpha**2*(n+kappa)-n
    if n+l<=0:raise ValueError('invalid sigma spread')
    weight=np.full(2*n+1,1/(2*(n+l)))
    wm=weight.copy();wc=weight.copy();wm[0]=l/(n+l);wc[0]=wm[0]+(1-alpha**2+beta)
    stabilized=.5*(cov+cov.T)
    for jitter in (1e-12,1e-10,1e-8,1e-6,1e-4):
        try: S=np.linalg.cholesky((n+l)*stabilized+jitter*np.eye(n));break
        except np.linalg.LinAlgError:continue
    else:raise np.linalg.LinAlgError('UKF covariance not positive semidefinite')
    points=np.concatenate((mean[None,:], mean[None,:]+S.T, mean[None,:]-S.T))
    return points,wm,wc

def update_scalar(mean,cov,y,r):
    # y(t) = state[3] + Gaussian observation noise
    if r<=0:raise ValueError('measurement variance must be positive')
    innovation=float(y-mean[3]); denom=cov[3,3]+r
    gain=cov[:,3]/denom
    posterior=mean+gain*innovation
    covnew=cov-np.outer(gain,cov[3,:])
    covnew=.5*(covnew+covnew.T)
    return posterior,covnew

def ukf_filter(model,u,y,origin=40,history=40,noise_std=.03,
               q_var=1e-4,p0_var=.08,dt=.2):
    """Filter at times [origin-history,origin). First sample is used ONCE."""
    if len(u)!=len(y) or not (10<=history<=origin<len(u)):
        raise ValueError('history/origin invalid')
    start=origin-history
    mean=np.zeros(8);P=np.eye(8)*p0_var
    # Initial observed output informs the visible position of the final mass.
    for t in range(start,origin):
        if t>start:
            points,wm,wc=sigma_points(mean,P)
            transitioned=advance(model,points,u[t-1],dt)
            mean=np.einsum('s,si->i',wm,transitioned)
            diff=transitioned-mean
            P=np.einsum('s,si,sj->ij',wc,diff,diff)+np.eye(8)*q_var
            P=.5*(P+P.T)
        mean,P=update_scalar(mean,P,float(y[t]),noise_std**2)
        if not np.isfinite(mean).all():raise FloatingPointError('UKF nonfinite state')
    return mean,P

def forecast_at_same_origin(model,latent,u,origin=40,horizon=30,dt=.2):
    if origin+horizon>len(u):raise ValueError('horizon too long')
    z=latent[None,:].copy();pred=[]
    for t in range(origin,origin+horizon):
        # latent corresponds to t=origin-1. Apply known input at prior t.
        z=advance(model,z,u[t-1],dt)
        pred.append(float(z[0,3]))
    return np.asarray(pred)

def gen_holdouts(draw,split,n=5,steps=75,dt=.2):
    offset=0 if split=='id' else 500
    rng=np.random.default_rng(draw+offset)
    amp=1.5 if split=='id' else 3.0
    u=generate_input(rng,n,steps,amp,12 if split=='id' else 4,30 if split=='id' else 12)
    true_start=rng.uniform(-.25,.25,(n,8))
    y=integrate_batch(u,x0=true_start,dt=dt,substeps=8)[:,:,3]
    return u,y,true_start

def run(out,draws=(3301,3302,3303),noise_levels=(.03,.10),histories=(20,40),n=5):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ck=checkpoint_paths()
    hashes={name:digest(path) for name,path in ck.items() if name in ('structured','hybrid')}
    meta={'draws':list(draws),'noise_levels':list(noise_levels),'histories':list(histories),'n':n,
          'origin':40,'horizon':30,'process_var':1e-4,'prior_var':.08,
          'models':hashes,'data_provenance':'locally simulated published four-mass equations; NOT official Stuttgart data',
          'method':'fixed-parameter UKF, no neural or physical model weight updates'}
    frozen=out/'FROZEN_PROTOCOL.json'
    if frozen.exists() and json.loads(frozen.read_text())!=meta:raise ValueError('protocol mismatch')
    frozen.write_text(json.dumps(meta,indent=2))
    models=load_frozen_models({x:ck[x] for x in hashes},hashes)
    rows=[]
    for draw in draws:
      for split in ('id','ood'):
        u,clean,_=gen_holdouts(draw,split,n=n)
        for noise in noise_levels:
          rng=np.random.default_rng(draw+10000+(0 if split=='id' else 1000)+int(noise*1000))
          observed=clean+rng.normal(0,noise,size=clean.shape)
          for name in ('structured','hybrid'):
            model=models[name]
            for history in histories:
              pred=[]
              for i in range(n):
                latent,_=ukf_filter(model,u[i],observed[i],history=history,noise_std=noise)
                pred.append(forecast_at_same_origin(model,latent,u[i]))
              pred=np.asarray(pred);target=clean[:,40:70]
              per=np.sqrt(np.mean((pred-target)**2,axis=1))
              rec={'draw':draw,'split':split,'noise':noise,'model':name,
                   'history':history,'rmse':float(np.sqrt(np.mean((pred-target)**2))),
                   'per_trajectory_rmse':per.tolist(),'last10_rmse':float(np.sqrt(np.mean((pred[:,-10:]-target[:,-10:])**2)))}
              rows.append(rec)
              result=out/'predictions'/str(draw)/split;result.mkdir(parents=True,exist_ok=True)
              np.savez_compressed(result/f'{name}_noise{noise}_history{history}.npz',prediction=pred,reference=target)
              print(f'finished {draw} {split} noise={noise} {name} hist={history}',flush=True)
    (out/'ALL_RESULTS.json').write_text(json.dumps(rows,indent=2))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--n',type=int,default=5)
    args=p.parse_args();run(args.out,n=args.n)
