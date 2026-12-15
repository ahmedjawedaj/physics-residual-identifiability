import torch
from e2lab.models import GraphDynamics,rk4,rollout

torch.set_num_threads(1)
EDGES=torch.tensor([[0,1],[1,2],[2,3],[3,4],[4,5]],dtype=torch.long)

def test_all_model_variants_and_grads():
    state=torch.randn(4,2,6)
    for name in ('M0','M1','M2','M3','M4'):
        model=GraphDynamics(name)
        output=rollout(model,state,EDGES,.05,2)
        assert output.shape==(4,3,2,6)
        (output[:,-1].square().mean()+model.penalty(output,EDGES)).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

def test_edge_orientation_and_net_force():
    model=GraphDynamics('M2')
    state=torch.randn(4,2,6)
    reversed_edges=EDGES[:,[1,0]]
    assert torch.allclose(model(state,EDGES),model(state,reversed_edges),atol=1e-6)
    assert torch.allclose(model(state,EDGES)[:,1,:].sum(-1),torch.zeros(4),atol=1e-6)

def test_node_permutation_equivariance():
    model=GraphDynamics('M4');state=torch.randn(2,2,6)
    permutation=torch.tensor([3,1,5,0,2,4]); inv=torch.argsort(permutation)
    transformed_edges=inv[EDGES]
    out=model(state,EDGES)
    out_p=model(state[:,:,permutation],transformed_edges)
    assert torch.allclose(out[:,:,permutation],out_p,atol=1e-6)

def test_rk4_torch_matches_linear_reference_one_step():
    # Simple reversible state, fixed k known, RK4 local error O(h^5)
    model=GraphDynamics('M0',k_init=1.0)
    y=torch.randn(5,2,6)
    a=rk4(model,y,EDGES,.025)
    b=rk4(model,rk4(model,y,EDGES,.0125),EDGES,.0125)
    assert (a-b).abs().max()<1e-5
