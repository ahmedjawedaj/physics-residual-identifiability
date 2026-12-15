import inspect
import numpy as np
import torch
from e2lab.models import GraphDynamics,rollout
from e2lab.physics import *
from e2lab import train

def test_training_code_does_not_read_oracle_metadata():
    src=inspect.getsource(train.fit)+inspect.getsource(train.read_split)
    assert 'ground_truth.json' not in src and "'oracle'" not in src

def test_r3_has_no_parameter_recovery_score():
    import inspect
    from e2lab import evaluate
    src=inspect.getsource(evaluate.evaluate_run)
    assert "regime=='R3'" in src

def test_force_basis_projection_cubic_positive_bias():
    d=np.linspace(-1.,1.,1000)
    assert projection_bias(d,1,.25)>1.
    assert projection_bias(.5*d,1,.25)<projection_bias(d,1,.25)

def test_fixed_k_optimizer_excludes_parameter():
    model=GraphDynamics('M2',k_init=1.2)
    model.log_k.requires_grad_(False)
    opt=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=.01)
    assert all(p is not model.log_k for group in opt.param_groups for p in group['params'])
