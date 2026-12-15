import numpy as np
from e2lab.symbolic_mechanics import evaluate_symbolic
from e2lab.physics import field,graph,REGIMES

def test_lagrange_rayleigh_matches_four_reference_regimes():
    rng=np.random.default_rng(20261109)
    for n,topology in [(3,'chain'),(4,'ring')]:
        edges=graph(topology,n)
        for r in REGIMES:
            for _ in range(5):
                y=rng.normal(size=2*n)
                symbolic=evaluate_symbolic(y,edges,REGIMES[r])
                explicit=field(0,y,edges,**REGIMES[r])[n:]
                assert np.max(np.abs(symbolic-explicit)) < 2e-12,(r,n,topology)
