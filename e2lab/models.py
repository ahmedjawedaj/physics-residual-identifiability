"""M0-M4: differentiable graph dynamics and matched RK4 time stepping."""
import math
import torch
from torch import nn
import torch.nn.functional as F

VALID_MODELS=('M0','M1','M2','M3','M4')

class EdgeResidual(nn.Module):
    """Odd edge force f(-d,-w)=-f(d,w); permutation-equivariant by sharing weights."""
    def __init__(self,hidden=16):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2,hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,2))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,d,w):
        # inputs are squared and hence even in edge orientation
        x=torch.stack([d*d,w*w],dim=-1)
        a,b=self.net(x).unbind(dim=-1)
        return d*a+w*b

class GraphDynamics(nn.Module):
    def __init__(self,variant='M2',k_init=.7,hidden=16):
        super().__init__()
        if variant not in VALID_MODELS: raise ValueError(variant)
        self.variant=variant
        if variant!='M1':
            self.log_k=nn.Parameter(torch.tensor(math.log(math.expm1(k_init)),dtype=torch.float32))
        if variant!='M0':
            self.residual=EdgeResidual(hidden)

    @property
    def k(self):
        return F.softplus(self.log_k) if self.variant != 'M1' else None

    def forces(self,state,edges):
        # state shape [B,2,N]
        i,j=edges[:,0],edges[:,1]
        d=state[:,0,j]-state[:,0,i]
        w=state[:,1,j]-state[:,1,i]
        prior=self.k*d if self.variant!='M1' else torch.zeros_like(d)
        residual=self.residual(d,w) if self.variant!='M0' else torch.zeros_like(d)
        return d,prior,residual

    def forward(self,state,edges):
        _,prior,resid=self.forces(state,edges)
        f=prior+resid
        a=torch.zeros_like(state[:,0,:]);i,j=edges[:,0],edges[:,1]
        a.index_add_(1,i,f);a.index_add_(1,j,-f)
        return torch.stack([state[:,1,:],a],dim=1)

    def penalty(self,states,edges):
        if self.variant not in ('M3','M4'):
            return states.new_zeros(())
        if states.ndim==3: states=states[:,None,:,:]
        b,t,c,n=states.shape
        sf=states.reshape(b*t,c,n)
        d,_,g=self.forces(sf,edges)
        d=d.reshape(b,t,-1);g=g.reshape(b,t,-1)
        if self.variant=='M3': return (g*g).mean()
        # per-trajectory window, squared projection coefficient, avoid batch cancellation
        p=(d*g).sum(dim=(1,2))/(d.square().sum(dim=(1,2))+1e-8)
        return p.square().mean()

def rk4(model,state,edges,dt):
    k1=model(state,edges)
    k2=model(state+.5*dt*k1,edges)
    k3=model(state+.5*dt*k2,edges)
    k4=model(state+dt*k3,edges)
    return state+(dt/6)*(k1+2*k2+2*k3+k4)

def rollout(model,state,edges,dt,steps):
    out=[state]
    for _ in range(steps):
        state=rk4(model,state,edges,dt)
        out.append(state)
    return torch.stack(out,dim=1)
