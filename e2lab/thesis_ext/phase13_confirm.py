"""Prospective, frozen 5-data-draw check of Duffing orthogonal hybrid.

Critical sequencing: ALL checkpoint training + checksum verification complete
before reading test or OOD target arrays. Training uses only train/val observed.
This is synthetic, NOT published external-data validation.
"""
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
from .duffing import Settings,generate,train,DuffingModel,read,sha
import numpy as np
import torch
from .orthogonal_baseline import train_projected,evaluate_projected

PROTOCOL={
    'id':'PHASE13_PROSPECTIVE_DUFFING_V1',
    'dataset_seeds':[1401,1402,1403,1404,1405],
    'optimizer_seeds':[11,23],
    'model_families':['hybrid','hybrid_orth','correct_form'],
    'updates':160,'window':10,'batch':32,'n_anchor':512,
    'forecast':35,'initialization':'observed_noisy_state',
    'training_inputs':'observed_state_and_external_force_ONLY',
    'checkpoints_selected':'validation_window_MSE_only',
    'dataset_source':'LOCAL_SYNTHETIC_DUFFING_NOT_OFFICIAL_STUTTGART',
    'note':'No post-hoc hyperparameter selection on test sets. Entire result is confirmatory for this frozen configuration.'
}

def evaluate_selected(data,ckdir,kind,seed,forecast=35):
    """Test-only evaluation of the two actually trained non-orth families."""
    datam=json.loads((data/'manifest.json').read_text())
    path=ckdir/f'{kind}_seed{seed}.pt'
    meta=json.loads(path.with_suffix('.json').read_text())
    if sha(path)!=meta['sha256']:raise ValueError('checkpoint hash mismatch')
    for split in ('train','val'):
        if sha(data/f'{split}.npz')!=datam['files'][f'{split}.npz'] or meta['config'][f'{split}_sha']!=datam['files'][f'{split}.npz']:
            raise ValueError('checkpoint/data mismatch')
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model=DuffingModel(kind,ck['width']).eval();model.load_state_dict(ck['weights'])
    rows=[]
    for split in ('test','ood_excitation','ood_parameters'):
        if sha(data/f'{split}.npz')!=datam['files'][f'{split}.npz']:
            raise ValueError('test dataset hash mismatch')
        observed,u,dt,reference=read(data,split)
        with torch.no_grad():
            preds=model.simulate(torch.from_numpy(observed[:,0]),torch.from_numpy(u[:,:forecast]),dt,substeps=3).numpy()
            k=float(torch.exp(model.logk))
        target=reference[:,:forecast]
        rows.append({'model':kind,'split':split,'optimizer_seed':seed,
            'initialization':'observed','rmse':float(np.sqrt(np.mean((preds-target)**2))),
            'rmse_position':float(np.sqrt(np.mean((preds[:,:,0]-target[:,:,0])**2))),
            'rmse_velocity':float(np.sqrt(np.mean((preds[:,:,1]-target[:,:,1])**2))),
            'k_estimated':k,
            'per_trajectory_rmse':np.sqrt(np.mean((preds-target)**2,axis=(1,2))).tolist()})
    return rows


def run(root:Path):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    protocol_path=root/'FROZEN_PROTOCOL.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=PROTOCOL:
        raise ValueError('attempted change to frozen confirmatory protocol')
    if not protocol_path.exists():protocol_path.write_text(json.dumps(PROTOCOL,indent=2))
    manifest=[]
    # First generate/train/save all planned runs. No evaluation/test load here.
    for draw in PROTOCOL['dataset_seeds']:
        data=root/'datasets'/str(draw)
        dm=generate(data,draw,Settings())
        for seed in PROTOCOL['optimizer_seeds']:
            ck=root/'checkpoints'/str(draw)
            for kind in PROTOCOL['model_families']:
                if kind=='hybrid_orth':record=train_projected(data,ck,seed,updates=PROTOCOL['updates'])
                else:record=train(data,ck,kind,seed,updates=PROTOCOL['updates'])
                manifest.append({'dataset_seed':draw,'optimizer_seed':seed,'kind':kind,
                    'checkpoint_sha256':record['sha256'],
                    'validation_mse':record['best_validation_mse']})
            print(f'frozen train complete {draw}/{seed}',flush=True)
    if len(manifest)!=30:raise AssertionError('incomplete training matrix')
    # Only here may test/OOD data be opened for final evaluation.
    rows=[]
    for draw in PROTOCOL['dataset_seeds']:
        data=root/'datasets'/str(draw);ck=root/'checkpoints'/str(draw)
        for seed in PROTOCOL['optimizer_seeds']:
            for kind in ('hybrid','correct_form'):
                for r in evaluate_selected(data,ck,kind,seed,forecast=35):
                    rows.append(dict(r,dataset_seed=draw))
            for r in evaluate_projected(data,ck,seed,root/'evaluations'/str(draw)/str(seed)/'orth',forecast=35):
                rows.append(dict(r,dataset_seed=draw,model='hybrid_orth'))
    (root/'TRAINING_AUDIT.json').write_text(json.dumps(manifest,indent=2))
    (root/'ALL_RESULTS.json').write_text(json.dumps(rows,indent=2))
    print(f'confirmatory evaluation completed ({len(rows)} model-split records)',flush=True)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',default='.');a=p.parse_args()
    run(Path(a.project_root)/'external_bench'/'thesis_duffing_prospective13')
