"""Safely adapt a REAL input-output benchmark after inspecting its archive.

Only handles explicit user-supplied split files with documented array keys.
Do not assume arbitrary archive paths or infer unavailable physical states.
Example mapping (edit after inspecting genuine archive):
{
  "origin": "doi:10.18419/DARUS-4768",
  "sampling_interval": 0.01,
  "splits": {
    "train": {"path":"/data/train.npz","u_key":"u","y_key":"y"},
    "val":   {"path":"/data/valid.npz","u_key":"u","y_key":"y"},
    "test":  {"path":"/data/test.npz","u_key":"u","y_key":"y"},
    "ood":   {"path":"/data/ood1.npz","u_key":"u","y_key":"y"}
  }
}
This is NOT a claim about the archive's actual filenames or array keys.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

ALLOWED_SPLITS=('train','val','test','ood')

def _open_arrays(spec):
    path=Path(spec['path'])
    if not path.exists():raise FileNotFoundError(f'Manifest source missing: {path}')
    if path.suffix=='.npz':
        with np.load(path,allow_pickle=False) as z:
            u=np.asarray(z[spec['u_key']]);y=np.asarray(z[spec['y_key']])
    elif path.suffix=='.npy':
        # Supports separate input and output NPY files with explicit paths.
        u=np.load(path,allow_pickle=False)
        y=np.load(Path(spec['y_path']),allow_pickle=False)
    else:raise ValueError(f'Unsupported source {path}; inspect original archive and adapt first')
    def standardize(x,name):
        if x.ndim==3 and x.shape[-1]==1:x=x[...,0]
        if x.ndim!=2:raise ValueError(f'{name} expected (trajectory,time) or (trajectory,time,1), got {x.shape}')
        if x.shape[1]<40:raise ValueError('Need at least 40 samples per trajectory for history and evaluation')
        if not np.isfinite(x).all():raise ValueError(f'{name} contains NaN/Inf')
        return x.astype(np.float32)
    u=standardize(u,'u');y=standardize(y,'y')
    if u.shape!=y.shape:raise ValueError(f'input and output shapes mismatch {u.shape} vs {y.shape}')
    return u,y


def transform(mapping_path,out):
    path=Path(mapping_path);doc=json.loads(path.read_text())
    if 'origin' not in doc or 'sampling_interval' not in doc:raise ValueError('Manifest needs origin and explicit sampling_interval')
    dt=float(doc['sampling_interval'])
    if not (0<dt<10):raise ValueError('Invalid sampling interval')
    if set(doc['splits'])!=set(ALLOWED_SPLITS):raise ValueError('Explicit train,val,test,ood splits required')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    manifest={'origin':doc['origin'],'adaptor':'stuttgart_scalar_explicit_split_loader',
              'is_original_published_data':doc['origin']=='doi:10.18419/DARUS-4768',
              'original_data_verified':False, # set ONLY after provenance/MD5 checks against actual archive
              'has_clean_targets':False,'sample_dt':dt,'splits':{},'warnings':[]}
    # Stronger than checking separate filenames: repeated trajectories in any
    # two splits are forbidden even when files have different names.
    seen=set()
    prepared={}
    for split in ALLOWED_SPLITS:
        u,y=_open_arrays(doc['splits'][split])
        for i in range(len(u)):
            h=hashlib.sha256(np.concatenate((u[i],y[i])).tobytes()).hexdigest()
            if h in seen:raise ValueError(f'Duplicate trajectory found in {split} split')
            seen.add(h)
        prepared[split]=(u,y)
    for split,(u,y) in prepared.items():
        f=out/f'{split}.npz'
        np.savez_compressed(f,u=u,y=y,dt=np.float32(dt))
        manifest['splits'][split]={'shape':list(u.shape),'file':str(f.name),
                   'source':str(doc['splits'][split]['path']),
                   'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
    if manifest['is_original_published_data']:
        manifest['warnings'].append('Dataset origin is user-declared; full original archive and license/hash still require verification before publication claims')
    (out/'import_manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mapping',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();print(json.dumps(transform(a.mapping,a.out),indent=2))
