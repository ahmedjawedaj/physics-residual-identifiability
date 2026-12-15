"""Versioned 2025 global-projection adaptation with validation-only selection."""
from pathlib import Path
import json,hashlib,time,argparse
import numpy as np
import torch
from .models import GraphDynamics,rollout
from .train import sample_windows,read_split
from .train_fair import multi_horizon_validation
from .published_projection import FixedGlobalProjection


def fit(root,regime,seed=11,beta=.01,iterations=180,hidden=16,lr=.012,
        horizon=5,batch=32,ref_trajectories=24,ref_stride=10,out=None):
    torch.set_num_threads(1);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    train,edges,dt=read_split(root,regime,'train');val,ve,vd=read_split(root,regime,'val')
    assert torch.equal(edges,ve) and abs(dt-vd)<1e-7
    scales=train.std(dim=(0,1,3),unbiased=False).clamp(min=.05).reshape(1,2,1)
    model=GraphDynamics('M2',hidden=hidden)
    project=FixedGlobalProjection(train,edges,max_trajectories=ref_trajectories,stride=ref_stride)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    best_val=np.inf;best_weights=None;best_step=0;trace=[];start=time.monotonic()
    for step in range(1,iterations+1):
        model.train();obs=sample_windows(train,horizon,batch,rng)
        pred=rollout(model,obs[:,0],edges,dt,horizon)
        mse=(((pred[:,1:]-obs[:,1:])/scales.unsqueeze(1))**2).mean()
        penalty=project(model)
        loss=mse/(dt*horizon)**2+beta*penalty
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite projection loss')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        if step==1 or step%20==0 or step==iterations:
            score,by_h=multi_horizon_validation(model,val,edges,dt,scales)
            trace.append({'step':step,'train_mse':float(mse.detach()),'global_penalty':float(penalty.detach()),
                         'val':score,'by_horizon':by_h})
            if score<best_val:
                best_val=score;best_weights={k:v.detach().clone() for k,v in model.state_dict().items()};best_step=step
    model.load_state_dict(best_weights)
    info={'method':'P25_global_orthogonal_projection_Eq13_port','not_original_paper_reproduction':True,
          'source':'https://proceedings.mlr.press/v283/gyorok25a.html',
          'regime':regime,'train_seed':seed,'beta':beta,'iterations':iterations,'hidden':hidden,
          'lr':lr,'train_horizon':horizon,'batch':batch,'best_step':best_step,
          'best_validation':best_val,'fitted_k':float(model.k.detach()),'sample_policy':project.sample_policy,
          'comparison':'M2/M4 use the same differentiable RK4 and multi-horizon validation; projection objective differs.',
          'elapsed_sec':round(time.monotonic()-start,2),'trace':trace}
    if out:
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        torch.save({'weights':best_weights,'variant':'M2','hidden':hidden,'method':'P25-port','beta':beta},out/'model.pt')
        (out/'run.json').write_text(json.dumps(info,indent=2))
    return model,info


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--regime',required=True)
    p.add_argument('--seed',type=int,default=11);p.add_argument('--beta',type=float,default=.01)
    p.add_argument('--iterations',type=int,default=180);p.add_argument('--out',required=True)
    a=p.parse_args();_,info=fit(a.root,a.regime,seed=a.seed,beta=a.beta,iterations=a.iterations,out=a.out)
    print(json.dumps({k:v for k,v in info.items() if k!='trace'},indent=2))
