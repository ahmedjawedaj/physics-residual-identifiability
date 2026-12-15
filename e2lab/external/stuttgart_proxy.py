"""Independent scalar-input/output proxy for the Stuttgart benchmark interface.

NOT the Stuttgart dataset, and NOT a reconstruction of the authors' exact
system. This synthetic forced, coupled 2-mass oscillator tests only the new
partial-observation data/training/inference path.
"""
from __future__ import annotations
import json,hashlib
from pathlib import Path
import numpy as np

DT=0.075
T=120


def rhs(state, u, par):
    x1, v1, x2, v2 = state
    k1,k2,kc,c1,c2,cc,beta = par
    relative = x1-x2
    dv=v1-v2
    interaction = kc*relative+cc*dv+beta*relative**3
    return np.array([v1, -k1*x1-c1*v1-interaction+u,
                     v2, -k2*x2-c2*v2+interaction],dtype=np.float64)


def rk4(state, dt, u, par):
    a=rhs(state,u,par);b=rhs(state+.5*dt*a,u,par)
    c=rhs(state+.5*dt*b,u,par);d=rhs(state+dt*c,u,par)
    return state+(dt/6)*(a+2*b+2*c+d)


def trajectory(rng, out_of_distribution=False, noise_ratio=0.006):
    # Input piecewise constant, with random switching every 5-12 samples.
    u=np.zeros(T,dtype=np.float64)
    scale=1.9 if out_of_distribution else .8
    cursor=0
    while cursor<T:
        run=int(rng.integers(5,13))
        u[cursor:min(T,cursor+run)]=rng.uniform(-scale,scale)
        cursor+=run
    # Held-out OOD set changes forcing amplitude and initial-state support,
    # NOT force coefficients. This isolates excitation distribution shift.
    par=np.array([.6,.82,1.45,.07,.055,.11,.38],dtype=np.float64)
    init_scale=.28 if out_of_distribution else .14
    state=rng.normal(0,init_scale,size=4)
    states=np.zeros((T,4),np.float64)
    for i in range(T):
        states[i]=state
        for _ in range(5):state=rk4(state, DT/5, u[i], par)
    true_y=states[:,2]
    noise_std=noise_ratio * max(np.std(true_y),0.05)
    observed_y=true_y + rng.normal(0,noise_std,size=T)
    return u, observed_y, true_y, states


def generate(out, seed=20261114, sizes=(80,20,20,24), noise_ratio=.006):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    manifest={'dataset_id':'local_2mass_input_output_PROXY_NOT_STUTTGART',
              'is_official_stuttgart':False,'is_official_nri':False,
              'physical_system':'locally designed nonlinear two-mass forced oscillator',
              'original_dataset_url':'https://doi.org/10.18419/DARUS-4768',
              'relationship':'input/output shape analogue only, not equivalent equations',
              'sampling_interval':DT,'samples_per_trajectory':T,'noise_ratio':noise_ratio,
              'split_count':{},'sha256':{},'seed':seed}
    for split,count in zip(('train','val','test','ood'),sizes):
        data=[trajectory(rng,split=='ood',noise_ratio) for _ in range(count)]
        arr={name:np.stack([d[j] for d in data]).astype(np.float32)
             for j,name in enumerate(('u','y','y_clean','states_private'))}
        path=out/f'{split}.npz';np.savez_compressed(path,**arr,dt=np.float32(DT))
        manifest['sha256'][split]=hashlib.sha256(path.read_bytes()).hexdigest()
        manifest['split_count'][split]=count
    (out/'provenance.json').write_text(json.dumps(manifest,indent=2))
    return manifest

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=20261114)
    a=p.parse_args();print(json.dumps(generate(a.out,a.seed),indent=2))
