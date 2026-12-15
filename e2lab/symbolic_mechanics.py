"""Independent Euler-Lagrange/Rayleigh mechanics check with SymPy.

This derivation does not call the existing force field or incidence implementation.
It proves equality of the assigned mechanical law for small graph systems.
It is NOT an independent external physics engine.
"""
import numpy as np
import sympy as sp
from functools import lru_cache

@lru_cache(maxsize=6)
def symbolic_acceleration(n,edge_pairs):
    q=sp.symbols(f'q0:{n}',real=True)
    v=sp.symbols(f'v0:{n}',real=True)
    k,c,beta,dk=sp.symbols('k c beta delta_k',real=True)
    V=0;D=0
    for i,j in edge_pairs:
        displacement=q[j]-q[i]
        velocity=v[j]-v[i]
        V+=(k+dk)*displacement**2/2+beta*displacement**4/4
        D+=c*velocity**2/2
    forces=[-sp.diff(V,q_i)-sp.diff(D,v_i) for q_i,v_i in zip(q,v)]
    fun=sp.lambdify((*q,*v,k,c,beta,dk),forces,modules='numpy')
    return fun, forces

def evaluate_symbolic(y,edges,params):
    n=len(y)//2
    fun,_=symbolic_acceleration(n,tuple((int(i),int(j)) for i,j in edges))
    return np.asarray(fun(*y,params['k'],params['c'],params['beta'],params['delta_k']),dtype=np.float64)
