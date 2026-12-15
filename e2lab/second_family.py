"""Optional second interaction law: nonlinear sine-coupled oscillator graph.

Not a physical pendulum with gravity, and not a distinct physical application;
it is a second non-polynomial pairwise force family used as stress validation.
"""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import lsq_linear
from .physics import graph,initial_state
from .rigorous import incidence,observed_acceleration,channel_metrics


def field(t,y,edges,k=1.,alpha=.25):
    n=len(y)//2;q=y[:n];v=y[n:];i,j=np.asarray(edges).T
    d=q[j]-q[i];ff=k*d+alpha*np.sin(d)
    B=incidence(edges,n)
    return np.r_[v,B@ff]


def simulate(y0,edges,k=1.,alpha=.25,steps=201,end=10.):
    t=np.linspace(0,end,steps)
    r=solve_ivp(lambda tt,yy:field(tt,yy,edges,k,alpha),(0,end),np.asarray(y0,float),t_eval=t,
                method='DOP853',rtol=1e-10,atol=1e-12)
    if not r.success:raise RuntimeError(r.message)
    return r.y.T.reshape(steps,2,len(y0)//2)


def energy(s,edges,k=1.,alpha=.25):
    q=s[...,0,:];v=s[...,1,:];i,j=np.asarray(edges).T
    d=q[...,j]-q[...,i]
    return .5*np.sum(v*v,axis=-1)+.5*k*np.sum(d*d,axis=-1)+alpha*np.sum(1-np.cos(d),axis=-1)


def fit(states,edges,dt,smoothing=False):
    s=np.asarray(states,float);n=s.shape[-1];B=incidence(edges,n)
    i,j=np.asarray(edges).T;mid=s[:,2:-2]
    d=mid[:,:,0,j]-mid[:,:,0,i]
    features=np.stack([d,np.sin(d)],axis=-1)
    X=np.einsum('ne,btef->btnf',B,features).reshape(-1,2)
    a=observed_acceleration(s,dt,smoothing=smoothing).reshape(-1)
    res=lsq_linear(X,a,bounds=(0.,np.inf),tol=1e-12)
    return {'k':float(res.x[0]),'alpha':float(res.x[1]),'condition_number':float(np.linalg.cond(X)),
            'accel_rmse':float(np.sqrt(np.mean((X@res.x-a)**2)))}


def run(root):
    root=Path(root);out=root/'runs'/'cycle11_second_family';out.mkdir(parents=True,exist_ok=True)
    rows=[];e=graph('chain',6);t=np.linspace(0,10,201)
    for amplitude in (.10,.25,.55,1.1):
        for seed in (1401,1402,1403,1404,1405):
            rng=np.random.default_rng(np.random.SeedSequence([seed,int(amplitude*1000)]))
            states=np.asarray([simulate(initial_state(rng,6,amplitude=amplitude),e) for _ in range(14)],np.float32)
            delta=np.max(np.abs(energy(states,e)-energy(states,e)[:,0,None]))
            coeff=fit(states,e,.05)
            rows.append({'amplitude':amplitude,'data_seed':seed,'true_k':1.,'true_alpha':.25,
                        'k_est':coeff['k'],'alpha_est':coeff['alpha'],
                        'condition_number':coeff['condition_number'],
                        'max_abs_energy_change':float(delta),'accel_rmse':coeff['accel_rmse']})
        print('SECOND_FAMILY',amplitude,'rows',len(rows),flush=True)
    (out/'results.json').write_text(json.dumps(rows,indent=2))
    return rows

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',default='.');a=p.parse_args();run(a.root)
