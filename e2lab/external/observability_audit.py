"""Local linear observability audit of the *known-equation* 4-mass chain.

A full-rank observability matrix demonstrates local linear-system observability
but does NOT guarantee stable state recovery from finite noisy observations.
This is not global nonlinear identifiability or a claim about Stuttgart data.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from .statesim_msd_source_model import K,C,M

# E maps x to wall/neighbor relative displacements.
E=np.array([[-1,0,0,0],[-1,1,0,0],[0,-1,1,0],[0,0,-1,1]],dtype=np.float64)

def linearized_state_matrix():
    stiffness=(E.T@np.diag(.25*K)@E)/M[:,None]
    damping=(E.T@np.diag(C)@E)/M[:,None]
    return np.block([[np.zeros((4,4)),np.eye(4)],[-stiffness,-damping]])

def observability(prefix=40,dt=.2):
    A=linearized_state_matrix(); Ad=expm(A*dt)
    H=np.zeros(8);H[3]=1
    O=np.stack([H@np.linalg.matrix_power(Ad,t) for t in range(prefix)])
    singular=np.linalg.svd(O,compute_uv=False)
    return {'prefix':prefix,'dt':dt,'rank':int(np.linalg.matrix_rank(O)),
            'dimension':8,'condition_number':float(singular[0]/singular[-1]),
            'min_singular_value':float(singular[-1]),
            'max_singular_value':float(singular[0]),
            'singular_values':singular.tolist(),
            'explanation':'full rank does not imply well-conditioned recovery under noisy partial observation',
            'scope':'local linearization around equilibrium; known equations; synthetic system'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    results=[observability(t) for t in (8,16,24,40,60)]
    out.write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
