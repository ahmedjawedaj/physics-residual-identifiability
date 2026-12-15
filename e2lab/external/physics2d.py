"""Shared physics-informed 2D graph model for NRI-compatible trajectories."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class EvenScalarNet(nn.Module):
    def __init__(self,hidden=24):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(3,hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,2))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,dp,dv):
        invariants=torch.stack((dp.square().sum(dim=1),dv.square().sum(dim=1),(dp*dv).sum(dim=1)),dim=-1)
        a,b=self.net(invariants).unbind(-1)
        return dp*a[:,None,:]+dv*b[:,None,:]

class HybridSpring2D(nn.Module):
    """Shared isotropic edge force, graph permutation-equivariant.
    The prior k*dp is added in M0/M2; M1 uses residual alone.
    Edges are *observed* in NRI benchmark, NOT inferred.
    """
    def __init__(self,variant='M2',hidden=24,k_init=.07):
        super().__init__()
        if variant not in ('M0','M1','M2','O1'): raise ValueError(variant)
        self.variant=variant
        if variant!='M1':
            self.log_k=nn.Parameter(torch.tensor(math.log(math.expm1(k_init)),dtype=torch.float32))
        if variant!='M0' and variant!='O1': self.residual=EvenScalarNet(hidden)
        if variant=='O1':
            self.log_c=nn.Parameter(torch.tensor(math.log(math.expm1(0.09)),dtype=torch.float32))
    @property
    def k(self): return F.softplus(self.log_k) if self.variant!='M1' else None
    @property
    def c(self): return F.softplus(self.log_c) if self.variant=='O1' else None
    def forward(self,s,graph):
        # state [B,2,2,N]; graph [B,N,N]. Each edge i<j appears once.
        b,channels,dims,n=s.shape
        if channels!=2 or dims!=2 or graph.shape!=(b,n,n): raise ValueError('Bad state/graph shape')
        i,j=torch.triu_indices(n,n,offset=1,device=s.device)
        dp=s[:,0,:,j]-s[:,0,:,i]  # B,2,E
        dv=s[:,1,:,j]-s[:,1,:,i]
        force=self.k*dp if self.variant!='M1' else torch.zeros_like(dp)
        if self.variant=='O1': force=force+self.c*dv
        if self.variant not in ('M0','O1'): force=force+self.residual(dp,dv)
        force=force*graph[:,i,j][:,None,:]
        acc=torch.zeros_like(s[:,0]);acc.index_add_(2,i,force);acc.index_add_(2,j,-force)
        return torch.stack((s[:,1],acc),dim=1)


def rk4(model,state,graph,dt):
    a=model(state,graph)
    b=model(state+dt*.5*a,graph)
    c=model(state+dt*.5*b,graph)
    d=model(state+dt*c,graph)
    return state+(dt/6)*(a+2*b+2*c+d)


def rollout(model,initial,graph,dt,steps):
    res=[initial];y=initial
    for _ in range(steps):
        y=rk4(model,y,graph,dt);res.append(y)
    return torch.stack(res,dim=1)
