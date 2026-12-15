"""Cycle 8+ auditable mechanistic controls and physics metrics.

All estimation uses observed q,v trajectories ONLY. No oracle coefficients,
forces, or accelerations are read by fitted O1/B5 routines. True coefficients
are used solely in separate evaluation code.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy.optimize import lsq_linear
from scipy.signal import savgol_filter
from scipy.integrate import solve_ivp
from .physics import REGIMES, graph, energy

PARAM_NAMES=('k','c','beta')
BASIS={'R0':('k',),'R1':('k','c'),'R2':('k','beta'),'R3':('k',)}


def incidence(edges, n):
    out=np.zeros((n,len(edges)),dtype=np.float64)
    for e,(i,j) in enumerate(edges):
        out[int(i),e]=1.
        out[int(j),e]=-1.
    return out


def observed_acceleration(states, dt, smoothing=False):
    """Fourth-order centered derivative of observed velocity, or smoothed derivative.

Uses five observed frames and no simulator acceleration labels.
"""
    s=np.asarray(states,dtype=np.float64)
    if s.shape[1]<7: raise ValueError('At least 7 observations required')
    v=s[:,:,1,:]
    if smoothing:
        window=min(11,s.shape[1] if s.shape[1]%2 else s.shape[1]-1)
        return savgol_filter(v,window_length=window,polyorder=3,deriv=1,delta=dt,axis=1,mode='interp')[:,2:-2,:]
    return (v[:,:-4,:]-8*v[:,1:-3,:]+8*v[:,3:-1,:]-v[:,4:,:])/(12.*dt)


def design_matrix(states,edges,dt,spacing=2,smoothing=False):
    """Returns observed acceleration y and node-assembled force features X."""
    s=np.asarray(states,dtype=np.float64)
    n=s.shape[-1]; B=incidence(edges,n)
    i,j=np.asarray(edges).T
    middle=s[:,2:-2,:,:]
    d=middle[:,:,0,j]-middle[:,:,0,i]
    w=middle[:,:,1,j]-middle[:,:,1,i]
    # (batch,time,edge,3); map edge features through incidence to node forces.
    phi=np.stack((d,w,d**3),axis=-1)
    X=np.einsum('ne,btef->btnf',B,phi)
    a=observed_acceleration(s,dt,smoothing=smoothing)
    if spacing>1: X=X[:,::spacing];a=a[:,::spacing]
    return X.reshape(-1,3),a.reshape(-1)


def fit_parametric(states,edges,dt,basis=('k','c','beta'),spacing=2,smoothing=False):
    """Estimate only coefficients for predeclared terms using observed states.

    O1 specifies a true-form basis (privileged knowledge of which terms exist).
    B5 uses all three terms as an assumed candidate basis, without regime label.
    """
    if not basis or any(x not in PARAM_NAMES for x in basis):
        raise ValueError('Unknown basis')
    X,y=design_matrix(states,edges,dt,spacing,smoothing)
    keep=[PARAM_NAMES.index(b) for b in basis]
    Xsel=X[:,keep]
    solution=lsq_linear(Xsel,y,bounds=(0.,np.inf),tol=1e-12,max_iter=200,lsmr_tol='auto')
    if not solution.success: raise RuntimeError(solution.message)
    coefs={p:0.0 for p in PARAM_NAMES}
    coefs.update(zip(basis,map(float,solution.x)))
    residual=Xsel@solution.x-y
    return {'coefficients':coefs,'basis':list(basis),'accel_rmse':float(np.sqrt(np.mean(residual**2))),
            'num_equations':int(len(y)),'condition_number':float(np.linalg.cond(Xsel)),
            'estimator':'five-point observed-velocity derivative + bounded node-level least squares',
            'smoothing':bool(smoothing)}


def fit_oracle_regime(states,edges,dt,regime):
    """O1: correct functional form supplied, not true coefficient values."""
    return fit_parametric(states,edges,dt,basis=BASIS[regime])


def np_field_batched(x,edges,params):
    # Independent vectorized integrator implementation (not independent physics engine).
    q=x[:,0,:];v=x[:,1,:]
    i,j=np.asarray(edges).T
    d=q[:,j]-q[:,i]; w=v[:,j]-v[:,i]
    f=params.get('k',0.)*d+params.get('c',0.)*w+params.get('beta',0.)*d**3
    a=np.zeros_like(q)
    for col,(ii,jj) in enumerate(edges):
        a[:,int(ii)]+=f[:,col]
        a[:,int(jj)]-=f[:,col]
    return np.stack((v,a),axis=1)


def rollout_parametric(x0,edges,dt,steps,params):
    x=np.asarray(x0,dtype=np.float64).copy()
    out=[x.copy()]
    for _ in range(steps):
        a=np_field_batched(x,edges,params)
        b=np_field_batched(x+.5*dt*a,edges,params)
        c=np_field_batched(x+.5*dt*b,edges,params)
        d=np_field_batched(x+dt*c,edges,params)
        x=x+dt*(a+2*b+2*c+d)/6.
        out.append(x.copy())
    return np.stack(out,axis=1)


def channel_metrics(pred,true,horizons=(10,50,200)):
    # q and v have separate units: do NOT mix into a primary state RMSE.
    d=np.asarray(pred)-np.asarray(true)
    out={}
    for h in horizons:
        if h >= len(d[0]): continue
        for channel,name in enumerate(('position','velocity')):
            per=np.sqrt(np.mean(d[:,h,channel,:]**2,axis=-1))
            out[f'{name}_rmse_{h}']=float(np.sqrt(np.mean(d[:,h,channel,:]**2)))
            out[f'{name}_per_trajectory_{h}']=per.tolist()
    return out


def force_metrics(params,regime,states,edges):
    # Evaluation-only: explicitly uses oracle coefficients to compare force laws.
    truth=REGIMES[regime];i,j=np.asarray(edges).T
    d=states[:,:,0,j]-states[:,:,0,i]
    w=states[:,:,1,j]-states[:,:,1,i]
    true_f=(truth['k']+truth['delta_k'])*d+truth['c']*w+truth['beta']*d**3
    model_f=params['k']*d+params['c']*w+params['beta']*d**3
    return {'force_rmse':float(np.sqrt(np.mean((true_f-model_f)**2)))}


def physical_metrics(pred,edges,regime):
    """Evaluate using the *true* conserved/dissipated energy; oracle evaluation only."""
    tr=REGIMES[regime]
    e=energy(np.asarray(pred),edges,k=tr['k']+tr['delta_k'],beta=tr['beta'])
    rel=(e-e[:,0,None])/(np.abs(e[:,0,None])+1e-12)
    out={'max_abs_relative_energy_change':float(np.max(np.abs(rel))),
         'median_final_relative_energy_change':float(np.median(rel[:,-1]))}
    if tr['c']>0:
        ups=np.diff(e,axis=1)
        out['positive_energy_increment_fraction']=float(np.mean(ups>1e-7))
        out['median_positive_energy_increment_total']=float(np.median(np.maximum(ups,0).sum(axis=1)))
    return out


def projection_population(states,edges,k=1.,c=0.,beta=0.,delta_k=0.):
    s=np.asarray(states,dtype=np.float64);i,j=np.asarray(edges).T
    d=s[:,:,0,j]-s[:,:,0,i];w=s[:,:,1,j]-s[:,:,1,i]
    m2=np.mean(d*d)
    if m2<=0: raise ValueError('Zero excitation: projection undefined')
    out={'E_d2':float(m2),'E_dw':float(np.mean(d*w)),'E_d4':float(np.mean(d**4))}
    out['k_projection']=float(k+delta_k+c*out['E_dw']/m2+beta*out['E_d4']/m2)
    return out


def independent_laplacian_rhs(t,y,edges,params):
    """Independent node-by-edge incidence-matrix ODE, not calling physics.field."""
    n=len(y)//2;q=y[:n];v=y[n:]
    D=incidence(edges,n)
    dd=-D.T@q;ww=-D.T@v
    ff=params['k']*dd+params['c']*ww+params['beta']*dd**3
    return np.r_[v,D@ff]


def cross_solver_verification(y0,edges,params,end=6.,samples=121):
    t=np.linspace(0,end,samples)
    rhs=lambda tt,yy:independent_laplacian_rhs(tt,yy,edges,params)
    high=solve_ivp(rhs,[0,end],y0,t_eval=t,method='DOP853',rtol=1e-10,atol=1e-12)
    other=solve_ivp(rhs,[0,end],y0,t_eval=t,method='Radau',rtol=1e-10,atol=1e-12)
    if not (high.success and other.success):raise RuntimeError('Independent integration failed')
    return {'dop853_radau_max_abs':float(np.max(np.abs(high.y-other.y))),
            'note':'Independent incidence formulation, two solvers; NOT an Exudyn engine result'}
