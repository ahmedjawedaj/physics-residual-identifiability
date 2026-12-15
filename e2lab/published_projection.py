"""2025 Györök et al. Eq. (13)-(14) projection regularizer port to E2 mechanics.

The paper studies discrete-time state transitions. Here the corresponding PHYSICAL
PARAMETER subspace is the continuous-time NODE ACCELERATION field: phi(x) = B d.
We compute the reduced SVD basis Q of a fixed train-only reference sample and
penalize ||Q^T g_node(X)||^2 / N, where g_node denotes neural acceleration.

This is an EQUATION-ALIGNED TRANSFER, not a faithful re-run of the authors'
F1Tenth/SUBNET setup or their optimization/normalization scheme.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn


def edge_to_node(edge_forces, edges, nodes):
    """Oriented forces acting on the first and second endpoint, respectively."""
    out=torch.zeros((edge_forces.shape[0],nodes),dtype=edge_forces.dtype,device=edge_forces.device)
    out.index_add_(1,edges[:,0],edge_forces)
    out.index_add_(1,edges[:,1],-edge_forces)
    return out


class FixedGlobalProjection(nn.Module):
    """One-dimensional reduced SVD projection for parameter k in f_k=k*B*d."""
    def __init__(self, train_states, edges, *, max_trajectories=24, stride=10):
        super().__init__()
        # Only training observations; never uses true k, acceleration or forces.
        states=train_states[:max_trajectories, ::stride].contiguous().reshape(-1,2,train_states.shape[-1]).detach()
        edges=edges.to(dtype=torch.long)
        n=states.shape[-1]
        d=states[:,0,edges[:,1]]-states[:,0,edges[:,0]]
        physical=edge_to_node(d,edges,n).reshape(-1,1)
        # Exact SVD Q, as in Györök et al. (2025), Eq. (10)-(14).
        Q, singular, _=torch.linalg.svd(physical,full_matrices=False)
        if float(singular[0]) < 1e-8:
            raise ValueError('Insufficient excitation: physical-basis rank is zero')
        self.register_buffer('reference_states',states)
        self.register_buffer('Q',Q[:,0].detach())
        self.register_buffer('edges',edges)
        self.reference_count=int(states.shape[0]);self.feature_count=int(physical.numel())
        self.rank=1
        self.sample_policy={'max_trajectories':int(max_trajectories),'time_stride':int(stride),
                            'reference_states':self.reference_count,'physical_features':self.feature_count}

    def forward(self,model):
        _,_,residual=model.forces(self.reference_states,self.edges)
        neural_nodes=edge_to_node(residual,self.edges,self.reference_states.shape[-1]).reshape(-1)
        # Dividing by the number of output coordinates changes the effective beta
        # but not the projection subspace; keep normalization consistent across runs.
        return (torch.dot(self.Q,neural_nodes)**2)/self.feature_count


def node_global_penalty_numpy(displacements, residual_forces, incidence):
    """Standalone NumPy oracle of the same subspace penalty (one parameter)."""
    d=np.asarray(displacements,dtype=np.float64)
    g=np.asarray(residual_forces,dtype=np.float64)
    B=np.asarray(incidence,dtype=np.float64)
    phi=(d@B.T).reshape(-1)
    out=(g@B.T).reshape(-1)
    return float((phi@out)**2/((phi@phi)*len(phi)))
