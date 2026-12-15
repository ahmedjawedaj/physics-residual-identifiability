"""Read-only Phase 14 prediction export and independent metric verification.

Frozen datasets/checkpoints are read, never changed. New outputs live in a
separate evidence release directory with their own manifest and hashes.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from e2lab.thesis_ext.duffing import DuffingModel, read
from e2lab.thesis_ext.orthogonal_baseline import load_projected
from .release import sha

SPLITS=('test','ood_excitation','ood_parameters')


def predictions(source: Path, out: Path) -> dict:
    source, out=Path(source),Path(out)
    protocol=json.loads((source/'FROZEN_PROTOCOL.json').read_text())
    records=json.loads((source/'ALL_RESULTS.json').read_text())
    lookup={(r['draw'],r['optimizer_seed'],r['model'],r['split']):r for r in records}
    expected=len(protocol['draws'])*len(protocol['optimizer_seeds'])*len(protocol['models'])*len(SPLITS)
    if len(lookup)!=expected or len(records)!=expected:
        raise ValueError('source evaluation matrix incomplete or duplicated')
    out.mkdir(parents=True,exist_ok=True)
    entries=[]
    torch.set_num_threads(1)
    for draw in protocol['draws']:
        data=source/'datasets'/str(draw)
        dm=json.loads((data/'manifest.json').read_text())
        ckdir=source/'checkpoints'/str(draw)
        for seed in protocol['optimizer_seeds']:
            for kind in protocol['models']:
                checkpoint=ckdir/f'{kind}_seed{seed}.pt'
                metadata=json.loads(checkpoint.with_suffix('.json').read_text())
                if sha(checkpoint)!=metadata['sha256']:
                    raise ValueError('checkpoint checksum mismatch')
                if kind=='hybrid_orth':
                    model=load_projected(data,ckdir,seed)
                else:
                    payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
                    model=DuffingModel(kind,payload['width']).eval()
                    model.load_state_dict(payload['weights'])
                for split in SPLITS:
                    source_file=data/f'{split}.npz'
                    if sha(source_file)!=dm['files'][source_file.name]:
                        raise ValueError('source dataset checksum mismatch')
                    observed,force,dt,reference=read(data,split)
                    horizon=protocol['forecast']
                    with torch.no_grad():
                        estimate=model.simulate(torch.from_numpy(observed[:,0]),
                                                torch.from_numpy(force[:,:horizon]),dt,substeps=3).numpy()
                    target=reference[:,:horizon]
                    if estimate.shape!=target.shape or not np.isfinite(estimate).all():
                        raise ValueError('prediction invalid')
                    rmse_position=float(np.sqrt(np.mean((estimate[:,:,0]-target[:,:,0])**2)))
                    rmse_velocity=float(np.sqrt(np.mean((estimate[:,:,1]-target[:,:,1])**2)))
                    key=(draw,seed,kind,split)
                    saved=lookup[key]
                    if not (math.isclose(rmse_position,saved['rmse_position'],abs_tol=1e-7,rel_tol=1e-6)
                            and math.isclose(rmse_velocity,saved['rmse_velocity'],abs_tol=1e-7,rel_tol=1e-6)):
                        raise ValueError(f'prediction mismatch recorded metrics: {key}')
                    path=out/f'{draw}_{seed}_{kind}_{split}.npz'
                    if not path.exists():
                        np.savez_compressed(path,predicted=estimate,reference=target,
                                            initial_observed=observed[:,0],control=force[:,:horizon],
                                            dt=np.float32(dt))
                    with np.load(path,allow_pickle=False) as z:
                        if not np.array_equal(z['predicted'],estimate) or not np.array_equal(z['reference'],target):
                            raise ValueError(f'existing evidence output changed: {path}')
                    entries.append({'draw':draw,'optimizer_seed':seed,'model':kind,'split':split,
                                    'path':path.name,'bytes':path.stat().st_size,'sha256':sha(path),
                                    'checkpoint_sha256':sha(checkpoint),'dataset_sha256':sha(source_file),
                                    'rmse_position_recomputed':rmse_position,
                                    'rmse_velocity_recomputed':rmse_velocity})
        print(f'exported draw {draw}',flush=True)
    manifest={'schema_version':'1.0','source_protocol':protocol['id'],
              'source':'locally_generated_synthetic_Duffing','count':len(entries),
              'metrics':'global float32 position and velocity RMSE over held-out trajectories and 35 steps',
              'exports':entries}
    path=out/'PREDICTION_EXPORT_MANIFEST.json'
    if path.exists() and json.loads(path.read_text())!=manifest:
        raise ValueError('existing prediction manifest differs')
    if not path.exists():path.write_text(json.dumps(manifest,indent=2))
    return manifest


def verify(source: Path, out: Path) -> dict:
    source,out=Path(source),Path(out)
    manifest=json.loads((out/'PREDICTION_EXPORT_MANIFEST.json').read_text())
    records=json.loads((source/'ALL_RESULTS.json').read_text())
    lookup={(r['draw'],r['optimizer_seed'],r['model'],r['split']):r for r in records}
    if manifest['count']!=len(manifest['exports']) or manifest['count']!=len(lookup):
        raise ValueError('prediction export matrix mismatch')
    for item in manifest['exports']:
        path=out/item['path']
        if sha(path)!=item['sha256'] or path.stat().st_size!=item['bytes']:
            raise ValueError('prediction export checksum mismatch')
        key=(item['draw'],item['optimizer_seed'],item['model'],item['split'])
        if key not in lookup:
            raise ValueError('unknown prediction record')
        ck=source/'checkpoints'/str(item['draw'])/f'{item["model"]}_seed{item["optimizer_seed"]}.pt'
        ds=source/'datasets'/str(item['draw'])/f'{item["split"]}.npz'
        if sha(ck)!=item['checkpoint_sha256'] or sha(ds)!=item['dataset_sha256']:
            raise ValueError('prediction source changed')
        with np.load(path,allow_pickle=False) as z:
            prediction,target=z['predicted'],z['reference']
        for component,name in ((0,'position'),(1,'velocity')):
            value=float(np.sqrt(np.mean((prediction[:,:,component]-target[:,:,component])**2)))
            if not math.isclose(value,lookup[key][f'rmse_{name}'],abs_tol=1e-7,rel_tol=1e-6):
                raise ValueError(f'{name} RMSE mismatch')
            if not math.isclose(value,item[f'rmse_{name}_recomputed'],abs_tol=1e-7,rel_tol=1e-6):
                raise ValueError(f'{name} exported RMSE mismatch')
    return {'status':'verified','exports':len(manifest['exports'])}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path('external_bench/thesis_duffing_replication14'))
    p.add_argument('--out',type=Path,default=Path('evidence_release/phase14_predictions_v1'))
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    print(json.dumps(verify(a.source,a.out) if a.verify else {'exports':predictions(a.source,a.out)['count']},indent=2))


if __name__=='__main__':main()
