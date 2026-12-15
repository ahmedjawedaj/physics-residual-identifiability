"""Reference mechanics for scalar-coordinate graph-coupled mass-spring systems.

All forces are pairwise equal and opposite. They are scalar generalized-coordinate
forces, NOT 3D distance-based springs. Order of each edge orientation is arbitrary.
"""
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

REGIMES = {
    'R0': {'k':1.0,'c':0.0,'beta':0.0,'delta_k':0.0},
    'R1': {'k':1.0,'c':0.15,'beta':0.0,'delta_k':0.0},
    'R2': {'k':1.0,'c':0.0,'beta':0.25,'delta_k':0.0},
    'R3': {'k':1.0,'c':0.0,'beta':0.0,'delta_k':0.30},
}


def graph(kind='chain', n=6):
    if n < 2: raise ValueError('n>=2')
    if kind == 'chain': return np.array([(i,i+1) for i in range(n-1)], dtype=int)
    if kind == 'ring': return np.array([(i,(i+1)%n) for i in range(n)],dtype=int)
    raise ValueError(kind)


def field(t, y, edges, k=1.0, c=0.0, beta=0.0, delta_k=0.0):
    n=len(y)//2
    q,v=y[:n],y[n:]
    i,j=edges.T
    d=q[j]-q[i]
    w=v[j]-v[i]
    f=(k+delta_k)*d + c*w + beta*d**3
    acc=np.zeros(n,dtype=np.float64)
    np.add.at(acc,i,f)
    np.add.at(acc,j,-f)
    return np.concatenate([v,acc])


def simulate(y0, edges, regime='R0', steps=201, end=10.0, override=None):
    params=dict(REGIMES[regime]); params.update(override or {})
    t=np.linspace(0,end,steps)
    out=solve_ivp(lambda tt,yy: field(tt, yy, edges, **params), (t[0],t[-1]),
                 np.asarray(y0,dtype=float), t_eval=t, method='DOP853',
                 rtol=1e-10, atol=1e-12)
    if not out.success: raise RuntimeError(out.message)
    return t, out.y.T.reshape((steps,2,len(y0)//2))


def energy(states, edges, k=1.0, beta=0., delta_k=0.):
    q,v=states[...,0,:],states[...,1,:]
    i,j=edges.T
    d=q[...,j]-q[...,i]
    return (.5*(v**2).sum(-1) + .5*(k+delta_k)*(d**2).sum(-1)
            +.25*beta*(d**4).sum(-1))


def initial_state(rng,n=6,amplitude=.55,vel_amplitude=.2):
    q=rng.uniform(-amplitude,amplitude,n);v=rng.uniform(-vel_amplitude,vel_amplitude,n)
    q-=q.mean(); v-=v.mean()
    return np.r_[q,v]


def projection_bias(displacements,k=1.,beta=.25):
    d=np.asarray(displacements)
    return float(k+beta*(d**4).mean()/(d**2).mean())
