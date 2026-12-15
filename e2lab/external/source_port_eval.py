"""Paired cross-generator evaluation on NRI source-port heldout trajectories.

External validity: source-port == locally reconstructed upstream NRI SpringSim;
not downloaded official data and not a reproduction of NRI graph inference.
"""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import torch
from .train2d import infer,load_split

PROJECT=Path(__file__).resolve().parents[2]

def run(data_root,out_root,old_root,source_root,steps=30):
    data_root=Path(data_root);out_root=Path(out_root);old_root=Path(old_root);source_root=Path(source_root)
    out_root.mkdir(parents=True,exist_ok=True)
    states,graphs,dt,ids=load_split(data_root,'test')
    steps=min(steps,states.shape[1]-1)
    targets=states[:,:steps+1].numpy()
    rows=[]
    for seed in (2026,11,22):
        for variant in ('M0','M1','M2'):
            checkpoints={
                'independent_fixture_training': (old_root/'checkpoints' if seed==2026 else old_root/'replicates'/f'seed_{seed}') / f'{variant}.pt',
                'nri_source_port_training': source_root/'runs'/f'seed_{seed}'/f'{variant}.pt'
            }
            for origin,ckpt in checkpoints.items():
                if not ckpt.exists():raise FileNotFoundError(ckpt)
                pred=infer(ckpt,states[:,0],graphs,steps)
                if pred.shape!=targets.shape:raise AssertionError(f'mismatch {pred.shape} {targets.shape}')
                e=pred-targets
                rows.append({'seed':seed,'variant':variant,'training_origin':origin,
                    'test_origin':'locally_reconstructed_NRI_upstream_SpringSim',
                    'test_n':len(states),'step_count':steps,'dt':dt,
                    'position_rmse':float(np.sqrt(np.mean(e[:,-1,0]**2))),
                    'velocity_rmse':float(np.sqrt(np.mean(e[:,-1,1]**2))),
                    'position_mean_horizon_rmse':float(np.sqrt(np.mean(e[:,1:,0]**2))),
                    'checkpoint_sha256':hashlib.sha256(ckpt.read_bytes()).hexdigest()})
    summary=[]
    for variant in ('M0','M1','M2'):
        for origin in ('independent_fixture_training','nri_source_port_training'):
            rec=[r for r in rows if r['variant']==variant and r['training_origin']==origin]
            summary.append({'variant':variant,'training_origin':origin,
                  'position_rmse_mean':float(np.mean([r['position_rmse'] for r in rec])),
                  'position_rmse_std_optimizer_seeds':float(np.std([r['position_rmse'] for r in rec],ddof=1)),
                  'velocity_rmse_mean':float(np.mean([r['velocity_rmse'] for r in rec]))})
    result={'provenance':'NRI GitHub source-faithful local reconstruction, NOT official downloaded files',
            'evaluations':rows,'aggregate':summary}
    (out_root/'cross_generator_comparison.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(summary,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='external_bench/nri_source_port')
    p.add_argument('--out',default='external_bench/nri_source_port/reports')
    p.add_argument('--old',default='external_bench')
    p.add_argument('--source',default='external_bench/nri_source_port')
    a=p.parse_args();run(a.data,a.out,a.old,a.source)
