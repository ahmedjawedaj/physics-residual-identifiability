"""Frozen-checkpoint operational initial-observation-noise sensitivity.

The reference is opened only for scoring after prediction. Gaussian perturbations
are seeded per dataset/split/level, shared across model families and seeds.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .duffing import read,sha
from .phase13_confirm import evaluate_selected
from .orthogonal_baseline import load_projected
from .duffing import DuffingModel

NOISE_LEVELS=(0.0,0.03,0.10)
SPLITS=('test','ood_excitation')
MODELS=('hybrid','hybrid_orth','correct_form')

def load_old(data,ckdir,kind,seed):
    man=json.loads((data/'manifest.json').read_text());p=ckdir/f'{kind}_seed{seed}.pt'
    meta=json.loads(p.with_suffix('.json').read_text())
    if sha(p)!=meta['sha256']:raise ValueError('bad checkpoint checksum')
    for split in ('train','val'):
        expected=man['files'][f'{split}.npz']
        if sha(data/f'{split}.npz')!=expected or meta['config'][f'{split}_sha']!=expected:
            raise ValueError('training/validation dataset not bound to checkpoint')
    ck=torch.load(p,map_location='cpu',weights_only=True)
    m=DuffingModel(kind,ck['width']).eval();m.load_state_dict(ck['weights'])
    return m

def perturb_initial(observed,draw:int,split:str,additional_sigma:float):
    if additional_sigma<0:raise ValueError('negative noise')
    if additional_sigma==0:return observed[:,0].copy()
    sid=SPLITS.index(split)
    rng=np.random.default_rng(101337+draw*97+sid*1001+int(additional_sigma*10000))
    return (observed[:,0]+rng.normal(0,additional_sigma,size=observed[:,0].shape)).astype('float32')

def run(root:Path,forecast=35):
    root=Path(root);bench=root/'external_bench'/'thesis_duffing_prospective13'
    frozen=json.loads((bench/'FROZEN_PROTOCOL.json').read_text())
    results=[];torch.set_num_threads(1)
    for draw in frozen['dataset_seeds']:
        droot=bench/'datasets'/str(draw)
        dm=json.loads((droot/'manifest.json').read_text())
        for split in SPLITS:
            if sha(droot/f'{split}.npz')!=dm['files'][f'{split}.npz']:
                raise ValueError('test bytes do not match original manifest')
            obs,controls,dt,ref=read(droot,split)
            for sigma in NOISE_LEVELS:
                z0=perturb_initial(obs,draw,split,sigma)
                for seed in frozen['optimizer_seeds']:
                    ckdir=bench/'checkpoints'/str(draw)
                    for kind in MODELS:
                        m=(load_projected(droot,ckdir,seed) if kind=='hybrid_orth'
                           else load_old(droot,ckdir,kind,seed))
                        with torch.no_grad():
                            preds=m.simulate(torch.from_numpy(z0),torch.from_numpy(controls[:,:forecast]),dt,substeps=3).numpy()
                        target=ref[:,:forecast]
                        results.append({'dataset_seed':draw,'optimizer_seed':seed,'model':kind,'split':split,
                          'additional_observation_noise_std':sigma,'forecast':forecast,
                          'position_rmse':float(np.sqrt(np.mean((preds[:,:,0]-target[:,:,0])**2))),
                          'velocity_rmse':float(np.sqrt(np.mean((preds[:,:,1]-target[:,:,1])**2)))})
        print(f'noise evaluation dataset {draw} done',flush=True)
    out=root/'external_bench'/'thesis_noise13';out.mkdir(parents=True,exist_ok=True)
    (out/'ALL_RESULTS.json').write_text(json.dumps(results,indent=2))
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',default='.');a=p.parse_args()
    run(Path(a.project_root))
