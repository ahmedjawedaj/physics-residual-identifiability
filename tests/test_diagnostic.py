import numpy as np,torch
from e2lab.models import GraphDynamics
from e2lab.physics import graph
from e2lab.excitation_diagnostic import learned_projection

def test_total_force_projection_gauge_invariant():
    torch.manual_seed(3)
    m=GraphDynamics('M2',k_init=.7,hidden=6)
    x=np.random.default_rng(3).normal(size=(4,11,2,6)).astype('float32')
    e=graph()
    v1=learned_projection(m,x,e)
    # exact reparameterization of current EdgeResidual: d*A + w*B
    with torch.no_grad():
        old=float(m.k.detach());delta=.22
        m.log_k.copy_(torch.log(torch.expm1(torch.tensor(old+delta))))
        m.residual.net[-1].bias[0]-=delta
    v2=learned_projection(m,x,e)
    assert abs(v1-v2)<3e-7
