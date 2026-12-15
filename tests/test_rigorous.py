import numpy as np
from e2lab.physics import graph,simulate,initial_state
from e2lab.rigorous import (fit_parametric,fit_oracle_regime,rollout_parametric,
    channel_metrics,force_metrics,projection_population,independent_laplacian_rhs,
    cross_solver_verification,physical_metrics)


def synthetic(regime,n=6,count=5,steps=41,end=2):
    rng=np.random.default_rng(41)
    e=graph('chain',n)
    s=np.stack([simulate(initial_state(rng,n),e,regime,steps=steps,end=end)[1] for _ in range(count)])
    return s,e,end/(steps-1)


def test_regime_oracles_fit_from_trajectories():
    for reg in ('R0','R1','R2','R3'):
        states,e,dt=synthetic(reg)
        r=fit_oracle_regime(states,e,dt,reg)
        assert abs(r['coefficients']['k']-(1.3 if reg=='R3' else 1.0))<.015,(reg,r)
        if reg=='R1': assert abs(r['coefficients']['c']-.15)<.01
        if reg=='R2': assert abs(r['coefficients']['beta']-.25)<.01
        assert 'ground_truth' not in r['estimator']


def test_disjoint_units_and_rollout():
    s,e,dt=synthetic('R1')
    r=fit_parametric(s,e,dt,('k','c'))
    p=rollout_parametric(s[:,0],e,dt,40,r['coefficients'])
    out=channel_metrics(p,s,horizons=(10,40))
    assert out['position_rmse_40']<.003
    assert out['velocity_rmse_40']<.003
    assert 'rmse_40' not in out
    assert force_metrics(r['coefficients'],'R1',s,e)['force_rmse']<.004
    assert 'positive_energy_increment_fraction' in physical_metrics(p,e,'R1')


def test_projection_dependency_from_full_distribution():
    s,e,dt=synthetic('R2',count=4)
    p=projection_population(s,e,k=1.,beta=.25)
    assert abs(p['k_projection']-(1+.25*p['E_d4']/p['E_d2']))<1e-12
    assert p['k_projection']>1.


def test_independent_field_and_two_solvers():
    e=graph(); y=initial_state(np.random.default_rng(12))
    from e2lab.physics import field
    params={'k':1.,'c':.15,'beta':.25,'delta_k':0.}
    assert np.max(np.abs(independent_laplacian_rhs(0.,y,e,params)-field(0.,y,e,**params)))<1e-14
    r=cross_solver_verification(y,e,params,end=2,samples=41)
    assert r['dop853_radau_max_abs']<2e-8
