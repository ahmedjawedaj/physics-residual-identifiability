"""Independent exact linear-system solutions for mass/spring graph systems.

Explicit matrix dynamics, derived independently of physics.field and RK4.
Covers R0, R1 and R3; R2 nonlinear uses DOP853/Radau parity.
"""
import numpy as np
from scipy.linalg import eigh,expm
from .rigorous import incidence


def exact_conservative(states0,edges,times,k=1.):
    y0=np.asarray(states0,float);n=len(y0)//2
    B=incidence(edges,n);L=B@B.T
    eig,U=eigh(L)
    om=np.sqrt(np.maximum(k*eig,0))
    q0=U.T@y0[:n];v0=U.T@y0[n:]
    qq=[];vv=[]
    for t in times:
        co=np.cos(om*t);si=np.sin(om*t)
        sinc=np.where(om>1e-8, np.sin(om*t)/np.maximum(om,1e-8), t)
        q=co*q0+sinc*v0
        v=-om*si*q0+co*v0
        qq.append(U@q);vv.append(U@v)
    return np.stack([np.asarray(qq),np.asarray(vv)],axis=1)


def exact_linear_damped(y0,edges,times,k=1.,c=.15):
    y0=np.asarray(y0,float);n=len(y0)//2
    B=incidence(edges,n);L=B@B.T
    Z=np.zeros((n,n));I=np.eye(n)
    A=np.block([[Z,I],[-k*L,-c*L]])
    out=np.asarray([expm(A*t)@y0 for t in times])
    return np.stack([out[:,:n],out[:,n:]],axis=1)
