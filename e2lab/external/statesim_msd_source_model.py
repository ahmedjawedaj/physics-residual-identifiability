"""Independent numerical port of statesim CoupledMsd 4-mass equations.

Upstream provenance:
  Dany-L/statesim src/statesim/system/coupled_msd.py
  Git blob SHA: 13dede24bb19a3c7c5ce5a2eca458c038fbcb9fc
  config/msd.json SHA: 84e681dbbf0b6c9b68ab063c775475f8572f05d7

This reproduces the publicly documented *equations and parameter values*.
The experimental sampling and random-input protocol below is independently
specified and is NOT the released Stuttgart dataset or its original splits.
"""
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp

K=np.array([1.0,0.83333,0.6666666,0.5],dtype=np.float64)
C=np.array([0.25,0.33333,0.4166667,0.5],dtype=np.float64)
M=np.array([0.25,0.33333,0.4166667,0.5],dtype=np.float64)


def gamma(d):
    d=np.asarray(d)
    return np.where(d<=-1,d+0.75,np.where(d<1,0.25*d,d-0.75))


def rhs(x,v,u):
    """Return acceleration of four carts for x,v of shape (...,4)."""
    x=np.asarray(x,dtype=np.float64)
    v=np.asarray(v,dtype=np.float64)
    force=np.zeros_like(x)
    force[...,0] = np.asarray(u).reshape(x.shape[:-1]) + K[0]*gamma(-x[...,0]) - C[0]*v[...,0]
    for i in range(1,4):
        dis=x[...,i]-x[...,i-1]
        vel=v[...,i]-v[...,i-1]
        pair=K[i]*gamma(dis)+C[i]*vel
        force[...,i-1]+=pair
        force[...,i]-=pair
    return force/M


def derivative(xv,u):
    x=xv[...,:4];v=xv[...,4:]
    return np.concatenate((v,rhs(x,v,u)),axis=-1)


def integrate_batch(u,x0=None,dt=.2,substeps=8):
    """RK4 with piecewise-constant input, shape (N,T) -> (N,T,8)."""
    u=np.asarray(u,dtype=np.float64)
    if u.ndim!=2: raise ValueError('u must have shape (trajectories,time)')
    n,t=u.shape
    states=np.zeros((n,t,8))
    current=np.zeros((n,8)) if x0 is None else np.asarray(x0,dtype=np.float64).copy()
    h=dt/substeps
    for step in range(t):
        states[:,step]=current
        if step==t-1:break
        uk=u[:,step,None]
        for _ in range(substeps):
            k1=derivative(current,uk)
            k2=derivative(current+h*k1/2,uk)
            k3=derivative(current+h*k2/2,uk)
            k4=derivative(current+h*k3,uk)
            current=current+h*(k1+2*k2+2*k3+k4)/6
    return states


def generate_input(rng,num,steps,amp,hold_min,hold_max):
    us=np.zeros((num,steps))
    for i in range(num):
        at=0
        while at<steps:
            duration=int(rng.integers(hold_min,hold_max+1))
            us[i,at:at+duration]=rng.uniform(-amp,amp)
            at+=duration
    return us


def generate(out,seed=20261114,steps=160,dt=.2):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    provenance={
      'kind':'source_equations_replication',
      'NOT':'NOT published Stuttgart dataset, NOT original official dataset splits',
      'source_code':'https://github.com/Dany-L/statesim/blob/main/src/statesim/system/coupled_msd.py',
      'source_sha':'13dede24bb19a3c7c5ce5a2eca458c038fbcb9fc',
      'original_config_sha':'84e681dbbf0b6c9b68ab063c775475f8572f05d7',
      'generator_seed':seed,'dt':dt,'steps':steps,'noise_std':.03,
      'split_sizes':{'train':100,'val':24,'test':24,'ood':24},
      'independent_input_design':{'ID_amplitude':1.5,'ID_hold_steps':[12,30],
          'OOD_amplitude':3.0,'OOD_hold_steps':[4,12]},
      'equations':'4 mass chain; piecewise gamma spring; mass0 external input; y=position of mass3'
    }
    for split,n in provenance['split_sizes'].items():
        ood=split=='ood'
        u=generate_input(rng,n,steps,3.0 if ood else 1.5,
                         4 if ood else 12,12 if ood else 30)
        xs=integrate_batch(u,dt=dt)
        y_clean=xs[:,:,3]
        y_obs=y_clean+rng.normal(0,.03,size=y_clean.shape)
        if not np.isfinite(xs).all():raise FloatingPointError('simulation diverged')
        np.savez_compressed(out/f'{split}.npz',u=u.astype('float32'),y=y_obs.astype('float32'),
                            y_clean=y_clean.astype('float32'),dt=np.float32(dt))
        provenance[split+'_sha256']=hashlib.sha256((out/f'{split}.npz').read_bytes()).hexdigest()
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    return provenance


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=20261114)
    a=p.parse_args()
    print(json.dumps(generate(a.out,seed=a.seed),indent=2))
