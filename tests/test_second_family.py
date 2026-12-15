import numpy as np
from e2lab.physics import graph,initial_state
from e2lab.second_family import simulate,energy,fit

def test_sine_force_conserves_energy_and_is_identifiable_under_excitation():
    e=graph();rng=np.random.default_rng(41)
    states=np.stack([simulate(initial_state(rng,6,amplitude=.8),e,steps=101,end=5) for _ in range(5)])
    en=energy(states,e)
    assert np.max(np.abs(en-en[:,0,None]))<1e-7
    p=fit(states,e,.05)
    assert abs(p['k']-1)<.003 and abs(p['alpha']-.25)<.003
