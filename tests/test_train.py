import numpy as np
import torch
from e2lab.physics import graph,simulate,initial_state
from e2lab.models import GraphDynamics,rollout

def test_trajectory_only_training_is_differentiable():
    torch.set_num_threads(1)
    t, x=simulate(initial_state(np.random.default_rng(9)),graph(),'R0',steps=21,end=1.)
    y=torch.tensor(x[None,:,:,:],dtype=torch.float32)
    e=torch.tensor(graph(),dtype=torch.long)
    model=GraphDynamics('M0',k_init=.7)
    opt=torch.optim.Adam(model.parameters(),lr=.08)
    initial=float(model.k.detach())
    for _ in range(40):
        forecast=rollout(model,y[:,0],e,dt=.05,steps=12)
        loss=(forecast[:,1:]-y[:,1:13]).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    assert abs(float(model.k.detach())-1.)<abs(initial-1.)
