"""Training, evaluation and standalone inference for NRI-compatible 2D data.

All model fitting uses state trajectories, graph masks, and time step only;
physical coefficients and target forces are *not* used by the optimizer.
"""
import json,copy,time,random
from pathlib import Path
import numpy as np
import torch
from .physics2d import HybridSpring2D,rollout


def load_split(root,split):
    with np.load(Path(root)/f'{split}.npz',allow_pickle=False) as z:
        states=torch.from_numpy(z['states'].astype(np.float32))
        graphs=torch.from_numpy(z['edges'].astype(np.float32))
        ids=list(map(str,z['ids']))
        dt=float(z['dt'])
    assert states.ndim==5 and states.shape[2:4]==(2,2)
    assert states.shape[0]==graphs.shape[0]==len(ids)
    assert graphs.shape[1:]==(states.shape[-1],states.shape[-1])
    return states,graphs,dt,ids


def windows(states,graphs,horizon,batch,rng):
    traj=rng.integers(0,len(states),size=batch)
    start=rng.integers(0,states.shape[1]-horizon,size=batch)
    idx=torch.from_numpy((start[:,None]+np.arange(horizon+1)[None,:]).astype(np.int64))
    traj=torch.from_numpy(traj.astype(np.int64))
    return states[traj[:,None],idx],graphs[traj]


def train(root,out,variants=('M0','M1','M2'),seed=2026,iterations=240,horizon=5,batch=24,hidden=24,lr=.006):
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    rng=np.random.default_rng(seed)
    trainstates,traingraph,dt,trainids=load_split(root,'train')
    valstates,valgraph,dtval,valids=load_split(root,'val')
    teststates,testgraph,dttest,testids=load_split(root,'test')
    if len(set(trainids)&set(valids)) or len(set(trainids)&set(testids)) or len(set(valids)&set(testids)):
        raise ValueError('Trajectory ID leakage')
    if abs(dt-dtval)>1.e-7 or abs(dt-dttest)>1.e-7: raise ValueError('Time steps mismatch')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    results=[]
    for variant in variants:
        model=HybridSpring2D(variant=variant,hidden=hidden)
        opt=torch.optim.Adam(model.parameters(),lr=lr)
        best=float('inf');bestweights=None;beststep=0
        history=[]
        t0=time.time()
        for step in range(1,iterations+1):
            model.train()
            target,graph=windows(trainstates,traingraph,horizon,batch,rng)
            pred=rollout(model,target[:,0],graph,dt,horizon)
            loss=((pred[:,1:]-target[:,1:])**2).mean()/(dt*horizon)**2
            if not torch.isfinite(loss).item(): raise FloatingPointError(f'nonfinite training loss {variant} iter {step}')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            if step==1 or step%20==0 or step==iterations:
                model.eval()
                with torch.no_grad():
                    # Entire fixed validation set and first 5-step interval; no randomness
                    vpred=rollout(model,valstates[:,0],valgraph,dt,min(10,valstates.shape[1]-1))
                    ve=float(((vpred-valstates[:,:vpred.shape[1]])**2).mean().item())
                history.append({'step':step,'train_loss':float(loss.detach()),'val_mse':ve})
                if ve<best:best=ve;beststep=step;bestweights=copy.deepcopy(model.state_dict())
        model.load_state_dict(bestweights);model.eval()
        ckpath=out/f'{variant}.pt'
        torch.save({'weights':bestweights,'variant':variant,'hidden':hidden,'dt':dt,'source_root':str(root)},ckpath)
        horizon_eval=min(30,teststates.shape[1]-1)
        with torch.no_grad():
            pred=rollout(model,teststates[:,0],testgraph,dt,horizon_eval).numpy()
        truth=teststates[:,:horizon_eval+1].numpy()
        err=pred-truth
        pos_rmse=float(np.sqrt(np.mean(err[:,-1,0]**2)))
        vel_rmse=float(np.sqrt(np.mean(err[:,-1,1]**2)))
        pos_avg=float(np.sqrt(np.mean(err[:,1:,0]**2)))
        record={'variant':variant,'training_seed':seed,'iterations':iterations,
            'best_step':beststep,'val_mse':best,'test_horizon_steps':horizon_eval,
            'test_pos_rmse':pos_rmse,'test_vel_rmse':vel_rmse,
            'test_pos_avg_rmse':pos_avg,'fitted_k':float(model.k.detach()) if model.k is not None else None,
            'fitted_c':float(model.c.detach()) if model.c is not None else None,
            'seconds':round(time.time()-t0,2),'train_count':len(trainstates),
            'val_count':len(valstates),'test_count':len(teststates),'history':history}
        results.append(record)
        print(json.dumps({k:v for k,v in record.items() if k!='history'}),flush=True)
        np.savez_compressed(out/f'{variant}_test_predictions.npz',predictions=pred,truth=truth,graph=testgraph.numpy(),dt=np.float32(dt))
    summary_file=out/'benchmark_summary.json'
    older=json.loads(summary_file.read_text()) if summary_file.exists() else []
    by_variant={x['variant']:x for x in older}
    by_variant.update({x['variant']:x for x in results})
    summary_file.write_text(json.dumps(list(by_variant.values()),indent=2))
    return results


def infer(checkpoint,states,graphs,steps=15):
    torch.set_num_threads(1)
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=HybridSpring2D(variant=ck['variant'],hidden=ck['hidden'])
    model.load_state_dict(ck['weights']);model.eval()
    with torch.no_grad():
        pred=rollout(model,torch.as_tensor(states,dtype=torch.float32),torch.as_tensor(graphs,dtype=torch.float32),float(ck['dt']),steps)
    return pred.numpy()
