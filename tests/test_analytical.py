import numpy as np
from e2lab.physics import graph,simulate,initial_state
from e2lab.analytical import exact_conservative,exact_linear_damped

def test_analytic_R0_R3():
    e=graph('ring',8);y=initial_state(np.random.default_rng(42),n=8)
    for reg,k in [('R0',1.),('R3',1.3)]:
        t,ref=simulate(y,e,reg,steps=101,end=6.)
        analytic=exact_conservative(y,e,t,k)
        assert analytic.shape==ref.shape
        assert np.max(np.abs(analytic-ref))<2e-8

def test_exact_damped_R1():
    e=graph('chain',6);y=initial_state(np.random.default_rng(11),n=6)
    t,ref=simulate(y,e,'R1',steps=41,end=3.)
    ana=exact_linear_damped(y,e,t,1.,.15)
    assert np.max(np.abs(ana-ref))<3e-9
