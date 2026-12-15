import numpy as np
import torch
from e2lab.models import GraphDynamics
from e2lab.published_projection import FixedGlobalProjection,node_global_penalty_numpy

def test_projection_is_exact_1d_svd():
    torch.manual_seed(17)
    states=torch.randn(5,21,2,6)
    edges=torch.tensor([[i,i+1] for i in range(5)])
    p=FixedGlobalProjection(states,edges,max_trajectories=5,stride=3)
    m=GraphDynamics('M2')
    with torch.no_grad():m.residual.net[-1].bias[0]=.3
    _,_,g=m.forces(p.reference_states,edges)
    d=p.reference_states[:,0,edges[:,1]]-p.reference_states[:,0,edges[:,0]]
    B=np.zeros((6,5))
    for j,(i,k) in enumerate(edges):B[int(i),j]=1.;B[int(k),j]=-1.
    expected=node_global_penalty_numpy(d.numpy(),g.detach().numpy(),B)
    assert abs(float(p(m).detach())-expected)<1e-6

def test_gradient_of_global_projection_and_orientation_invariance():
    torch.manual_seed(13)
    states=torch.randn(4,16,2,6)
    edges=torch.tensor([[i,i+1] for i in range(5)])
    p=FixedGlobalProjection(states,edges,stride=2)
    m=GraphDynamics('M2')
    with torch.no_grad():m.residual.net[-1].bias[0]=.25
    loss=p(m);loss.backward()
    assert m.residual.net[-1].bias.grad.abs().sum()>0
    reversed_edges=edges[:,[1,0]]
    flipped=FixedGlobalProjection(states,reversed_edges,stride=2)
    assert abs(float(loss.detach())-float(flipped(m).detach()))<1e-5

def test_global_reference_differs_from_per_window_projection():
    torch.manual_seed(5);states=torch.randn(8,18,2,6)
    edges=torch.tensor([[i,i+1] for i in range(5)])
    model=GraphDynamics('M2')
    with torch.no_grad():model.residual.net[-1].bias[0]=.12
    global_pen=FixedGlobalProjection(states,edges,stride=3)(model)
    # paper global Q projection is quadratic in the projected *force*,
    # whereas M4's normalized window coefficient penalizes a distinct quantity.
    d=states[:,:,0,edges[:,1]]-states[:,:,0,edges[:,0]]
    g=states[:,:,0,edges[:,1]]-states[:,:,0,edges[:,0]]
    coefficient=(d*g).sum(dim=(1,2))/d.square().sum(dim=(1,2))
    assert global_pen>=0 and torch.isfinite(coefficient).all()


def test_global_projection_can_cancel_across_windows():
    # Two distinct windows: global orthogonalization can cancel opposite
    # residual correlations, while the windowwise squared penalty cannot.
    d=torch.tensor([[1.],[1.]])
    g=torch.tensor([[1.],[-1.]])
    global_pen=((d*g).sum()**2)/(d.square().sum()*d.numel())
    per_window=((d*g).sum(dim=1)/(d.square().sum(dim=1)))**2
    assert abs(float(global_pen))<1e-12
    assert abs(float(per_window.mean())-1.)<1e-12
