"""Standalone inference from frozen Duffing checkpoints; never opens clean truth."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from .duffing import read,sha,DuffingModel

def predict(data_root,model_root,out,kind='hybrid',seed=11,split='test',horizon=35):
    data_root=Path(data_root);model_root=Path(model_root);out=Path(out)
    if kind not in {'physics','neural','hybrid','correct_form'}:raise ValueError('unknown kind')
    if split not in {'test','ood_excitation','ood_parameters'}:raise ValueError('no train/val inference export')
    manifest=json.loads((data_root/'manifest.json').read_text())
    datafile=data_root/f'{split}.npz'
    if manifest['files'].get(datafile.name)!=sha(datafile):raise ValueError('dataset digest mismatch')
    ckfile=model_root/f'{kind}_seed{seed}.pt';meta=json.loads((model_root/f'{kind}_seed{seed}.json').read_text())
    if sha(ckfile)!=meta['sha256']:raise ValueError('checkpoint digest mismatch')
    if (meta['config']['train_sha']!=manifest['files']['train.npz'] or
        meta['config']['val_sha']!=manifest['files']['val.npz']):raise ValueError('mismatched training dataset')
    checkpoint=torch.load(ckfile,weights_only=True,map_location='cpu')
    model=DuffingModel(kind,checkpoint['width']).eval();model.load_state_dict(checkpoint['weights'])
    # Critical: reference fields are NEVER opened or returned by inference.
    measured,force,dt,_=read(data_root,split,include_reference=False)
    if not (2<=horizon<=len(force[0])):raise ValueError('invalid horizon')
    with torch.no_grad():
        predictions=model.simulate(torch.from_numpy(measured[:,0]),
            torch.from_numpy(force[:,:horizon]),dt,substeps=3).numpy()
    if not np.isfinite(predictions).all():raise FloatingPointError('nonfinite predictions')
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.pending.npz');np.savez_compressed(tmp,predictions=predictions)
    tmp.replace(out)
    report={'source':'locally generated Duffing, not published dataset',
            'split':split,'model':kind,'seed':seed,'horizon':horizon,
            'initialization':'measured noisy state, not reference',
            'training_sha256':{'train':meta['config']['train_sha'],'val':meta['config']['val_sha']},
            'checkpoint_sha256':sha(ckfile),'dataset_sha256':sha(datafile),'prediction_sha256':sha(out),
            'n_trajectories':len(predictions)}
    out.with_suffix('.json').write_text(json.dumps(report,indent=2))
    return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--models',required=True)
    p.add_argument('--out',required=True);p.add_argument('--kind',default='hybrid')
    p.add_argument('--seed',type=int,default=11);p.add_argument('--split',default='test')
    p.add_argument('--horizon',type=int,default=35)
    args=p.parse_args();print(json.dumps(predict(args.data,args.models,args.out,args.kind,args.seed,args.split,args.horizon),indent=2))
