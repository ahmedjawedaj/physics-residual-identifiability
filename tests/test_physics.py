import numpy as np
import pytest
from e2lab.physics import *

def test_edges_and_orientation():
    y=np.linspace(-.4,.5,12)
    e=graph('chain',6)
    assert np.allclose(field(0,y,e),field(0,y,e[:,::-1]))

def test_pairwise_force_conserves_momentum():
    rng=np.random.default_rng(25)
    y=initial_state(rng)
    for r in REGIMES.values():
        assert abs(field(0,y,graph(),**r)[6:].sum())<1e-12

def test_r0_energy_and_r2_energy():
    y=initial_state(np.random.default_rng(651));e=graph()
    for r in ['R0','R2']:
        _,x=simulate(y,e,r)
        E=energy(x,e,**{k:REGIMES[r][k] for k in ('k','beta','delta_k')})
        assert max(abs(E-E[0]))<1e-8

def test_dissipation():
    y=initial_state(np.random.default_rng(651));e=graph()
    _,x=simulate(y,e,'R1')
    E=energy(x,e)
    assert E[-1]<E[0] and max(np.diff(E))<1e-8

def test_equivalent_worlds():
    y=initial_state(np.random.default_rng(651));e=graph()
    _,a=simulate(y,e,'R3')
    _,b=simulate(y,e,'R3',override={'k':1.3,'delta_k':0.})
    assert np.max(abs(a-b))<1e-12

def test_projection_identity():
    d=np.linspace(-.65,.65,201)
    kfit=np.sum(d*(1.*d+.25*d**3))/np.sum(d*d)
    assert abs(kfit-projection_bias(d))<1e-12

def test_graph_transfer_force_conservation():
    y=initial_state(np.random.default_rng(2),n=8)
    assert abs(field(0,y,graph('ring',8),**REGIMES['R2'])[8:].sum())<1e-12
