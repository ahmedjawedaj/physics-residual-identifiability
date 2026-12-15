"""Build a small, correctly labeled *synthetic fixture* for Stage 7 IO validation.

Inputs are locally generated trajectories from the Stuttgart author's published
coupled-msd equations. This utility NEVER downloads or emulates the official
published sample IDs/splits, and its outputs cannot be used for official claims.
"""
from __future__ import annotations
import argparse,csv,io,json,zipfile
from pathlib import Path
import numpy as np


def load_npz(file):
    with np.load(file,allow_pickle=False) as a:
        return np.asarray(a['u']),np.asarray(a['y']),float(a['dt'])


def build(source,out):
    source=Path(source);out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    main=source/'data'
    id_splits={s:load_npz(main/f'{s}.npz') for s in ('train','val','test')}
    ood_sources=[load_npz(root/'data'/'ood.npz') for root in [source,source/'dataset_20261115',source/'dataset_20261116']]
    # No reuse of any source trajectory across groups.
    ood_records=[(seed,i,u[i],y[i],dt) for seed,(u,y,dt) in enumerate(ood_sources)
                 for i in range(len(u))]
    # Interleave source dataset seeds so each group sees distinct data draws.
    ood_records=sorted(ood_records,key=lambda x:(x[1],x[0]))
    assert len(ood_records)>=60,'Need at least 60 independent OOD trajectories'
    ood_records=ood_records[:60]
    counter=0
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for split,(uu,yy,dt) in id_splits.items():
            name='validation' if split=='val' else split
            for i in range(len(uu)):
                write_csv(z,f'SYNTHETIC_ONLY/id/processed/{name}/{i:04d}_measurement.csv',uu[i],yy[i],dt)
                counter+=1
        for group_idx in range(10):
            batch=ood_records[group_idx*6:(group_idx+1)*6]
            for j,(source_seed,source_index,u,y,dt) in enumerate(batch):
                write_csv(z,f'SYNTHETIC_ONLY/ood_group_{group_idx+1:02d}/processed/test/'
                           f'{j:04d}_seed{source_seed}_index{source_index}.csv',u,y,dt)
                counter+=1
    manifest={'source':'LOCAL_SYNTHETIC_STUTTGART_EQUATIONS_NOT_OFFICIAL_RELEASE',
              'archive':str(out),'total_csv':counter,
              'ID_counts':{s:len(a[0]) for s,a in id_splits.items()},
              'OOD_counts':[6]*10,
              'warning':'Never describe this fixture as downloaded Stuttgart data.'}
    (out.parent/'fixture_source.json').write_text(json.dumps(manifest,indent=2))
    return manifest


def write_csv(z,path,u,y,dt):
    s=io.StringIO();w=csv.writer(s);w.writerow(['t','u_1','y_1'])
    for t,(ui,yi) in enumerate(zip(u,y)):
        w.writerow([f'{t*dt:.8f}',f'{ui:.9g}',f'{yi:.9g}'])
    z.writestr(path,s.getvalue())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();print(json.dumps(build(a.source,a.out),indent=2))
