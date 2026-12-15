"""Training-data-only parameter loss landscape, *not* a confidence region.

Grid search only identifies parameters *within* the assumed, restricted
correct-form mechanistic family. It says nothing about unique identifiability
with an unrestricted residual; see Cycle 7 gauge proof.
"""
from pathlib import Path
import argparse,json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from e2lab.external.statesim_mechanistic_hybrid import load_split,K_REF,C_REF,M_REF,gamma


def predict_grid(u, k_scales, c_scales, steps=64, dt=.2, substeps=3):
    # one batch dimension per grid-point/trajectory combination
    nk=len(k_scales); nc=len(c_scales); nt=len(u)
    grid=np.array([(k,c) for k in k_scales for c in c_scales],dtype=np.float32)
    k=torch.from_numpy(np.repeat(grid[:,0],nt)).reshape(-1,1)
    c=torch.from_numpy(np.repeat(grid[:,1],nt)).reshape(-1,1)
    src=u.repeat(nk*nc,1)
    z=torch.zeros(src.shape[0],8)
    def rhs(s,a):
        x,v=s[:,:4],s[:,4:]
        dis=torch.cat((-x[:,0:1],x[:,1:]-x[:,:-1]),1)
        vel=torch.cat((-v[:,0:1],v[:,1:]-v[:,:-1]),1)
        f=k*K_REF[None,:]*gamma(dis)+c*C_REF[None,:]*vel
        force=torch.cat((f[:,0:1]+f[:,1:2],-f[:,1:2]+f[:,2:3],
                         -f[:,2:3]+f[:,3:4],-f[:,3:4]),dim=1)
        first=force[:,0:1]+a.reshape(-1,1)
        force=torch.cat((first,force[:,1:]),dim=1)
        return torch.cat((v,force/M_REF[None,:]),dim=1)
    ys=[];h=dt/substeps
    for t in range(steps):
        ys.append(z[:,3])
        if t==steps-1:break
        for _ in range(substeps):
            a=src[:,t]
            k1=rhs(z,a);k2=rhs(z+.5*h*k1,a)
            k3=rhs(z+.5*h*k2,a);k4=rhs(z+h*k3,a)
            z=z+(h/6)*(k1+2*k2+2*k3+k4)
    return torch.stack(ys,dim=1).reshape(nk,nc,nt,steps)


def run(data,out,steps=64,trajectories=16,points=17):
    torch.set_num_threads(1)
    source=load_split(data,'train')
    ku=np.linspace(.65,1.35,points,dtype=np.float32)
    cu=np.linspace(.55,1.45,points,dtype=np.float32)
    target=source['y'][:trajectories,:steps]
    with torch.no_grad():
        predicted=predict_grid(source['u'][:trajectories],ku,cu,steps,source['dt'],3)
        mse=((predicted-target)**2).mean(dim=(2,3)).numpy()
    j,i=np.unravel_index(np.argmin(mse),mse.shape)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'parameter_surface.npz',k=ku,c=cu,mse=mse)
    report={'source':'local Stage4 train observations; no test/OOD data',
            'grid_optimum_k':float(ku[j]),'grid_optimum_c':float(cu[i]),
            'grid_min_train_mse':float(mse[j,i]),
            'assumption':'published relative mechanics; zero initial latent state; only global K,C scaling identified',
            'limitation':'grid profile is not a statistical confidence interval and does not resolve hybrid gauge ambiguity'}
    (out/'profile_summary.json').write_text(json.dumps(report,indent=2))
    fig,ax=plt.subplots(figsize=(6.4,5.0),dpi=160)
    m=ax.contourf(ku,cu,np.log10(mse.T+1e-10),levels=35,cmap='viridis')
    ax.plot(1,1,'w*',ms=11,label='Assigned parameter scales (oracle)')
    ax.plot(ku[j],cu[i],'rx',ms=10,mew=2,label='Minimum of train loss grid')
    ax.set_xlabel('Global spring stiffness scale');ax.set_ylabel('Global damping scale')
    ax.set_title('Restricted physics: training-output loss surface')
    ax.legend(loc='upper right',fontsize=7)
    fig.colorbar(m,ax=ax,label='log10(training MSE)')
    fig.tight_layout();fig.savefig(out/'parameter_surface.png');plt.close(fig)
    return report

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True)
 a=p.parse_args();print(json.dumps(run(a.data,a.out),indent=2))
