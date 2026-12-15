"""Held-out independent-seed evaluation of Cycle9 validation-selected checkpoints.
Never tunes models on the new datasets. All model selection happened on original train/val.
"""
from pathlib import Path
import json, numpy as np, torch
from .upgrade_experiments import SEEDS,make_set,mean_ci
from .rigorous import fit_oracle_regime,fit_parametric,rollout_parametric,channel_metrics
from .models import GraphDynamics,rollout


def run(root):
    root=Path(root);dest=root/'runs'/'cycle9_fair';p=dest/'new_draw_evaluations.json'
    rows=json.loads(p.read_text()) if p.exists() else []
    torch.set_num_threads(1)
    for reg in ('R0','R1','R2'):
        for seed in SEEDS:
            if len([r for r in rows if r['regime']==reg and r['data_seed']==seed])==6:continue
            train,e,dt=make_set(reg,'train',seed,24)
            test,_,_=make_set(reg,'test',seed,12)
            for mode in ('O1_v2','B5_v2'):
                basis= None if mode=='O1_v2' else ('k','c','beta')
                fit=fit_oracle_regime(train,e,dt,reg) if basis is None else fit_parametric(train,e,dt,basis)
                pred=rollout_parametric(test[:,0],e,dt,200,fit['coefficients'])
                met=channel_metrics(pred,test,(10,50,200))
                rows.append({'regime':reg,'data_seed':seed,'model':mode,
                             'fit_coefficients':fit['coefficients'],**met})
            for model in ('M0','M2','M4','O2'):
                path=dest/reg/model/'seed_11'/'model.pt'
                package=torch.load(path,weights_only=True,map_location='cpu')
                m=GraphDynamics(package['variant'],hidden=package['hidden']);m.load_state_dict(package['weights']);m.eval()
                with torch.no_grad():
                    pred=rollout(m,torch.from_numpy(test[:,0]),torch.from_numpy(e.copy()),dt,200).numpy()
                met=channel_metrics(pred,test,(10,50,200))
                rows.append({'regime':reg,'data_seed':seed,'model':model,
                    'fitted_k':float(m.k.detach()) if m.k is not None else None,**met})
            p.write_text(json.dumps(rows,indent=2))
            print('EVALUATED',reg,seed,'rows',len(rows),flush=True)
    summary=[]
    for reg in ('R0','R1','R2'):
        for mod in ('O1_v2','B5_v2','M0','M2','M4','O2'):
            rr=[r for r in rows if r['regime']==reg and r['model']==mod]
            for metric in ('position_rmse_200','velocity_rmse_200'):
                summary.append({'regime':reg,'model':mod,'metric':metric,**mean_ci([r[metric] for r in rr])})
    (dest/'new_draw_summary.json').write_text(json.dumps(summary,indent=2))
    return len(rows)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',default='.');a=p.parse_args();print(run(a.root))
