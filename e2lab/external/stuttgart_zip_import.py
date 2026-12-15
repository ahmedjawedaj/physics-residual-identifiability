"""Strict import of Stuttgart author `statesim` CSV files from a verified ZIP.

Does not claim to know published archive's internal folder layout before it is
inspected. Requires explicit user-checked split manifest: train,val,test,OOD.
The published 2025 release MD5 is used as an identity check, not proof of
scientific correctness. The input/output CSV schema is grounded in upstream
statesim `src/statesim/io.py`: `t`, `u_1`, `y_1` (and optional hidden `x_i`).

Raw state columns are deliberately ignored: training must use only u/y.
"""
from __future__ import annotations
import argparse,csv,hashlib,io,json,re,zipfile
from pathlib import Path
import numpy as np

EXPECTED_MD5='04949dfadc2bd01a404223ca93e7d789'


def checksum(path,algorithm='md5',chunk=4*1024*1024):
    h=hashlib.new(algorithm)
    with open(path,'rb') as f:
        while part:=f.read(chunk):h.update(part)
    return h.hexdigest()


def list_contents(zip_file):
    with zipfile.ZipFile(zip_file) as z:
        return [{'name':i.filename,'bytes':i.file_size} for i in z.infolist() if not i.is_dir()]


def read_csv(z, name, max_bytes=64_000_000):
    entry=z.getinfo(name)
    if entry.file_size>max_bytes:raise ValueError(f'Rejected oversized CSV {name}')
    if '..' in Path(name).parts or name.startswith('/'):
        raise ValueError('Unsafe archive path')
    with z.open(entry) as f:
        text=io.TextIOWrapper(f,encoding='utf-8-sig',newline='')
        reader=csv.DictReader(text)
        expected={'t','u_1','y_1'}
        if reader.fieldnames is None or not expected.issubset(reader.fieldnames):
            raise ValueError(f'Expected statesim columns {sorted(expected)} in {name}; got {reader.fieldnames}')
        rows=[]
        for row in reader:
            try:rows.append((float(row['t']),float(row['u_1']),float(row['y_1'])))
            except (ValueError,TypeError) as e:raise ValueError(f'Invalid numeric data in {name}') from e
        a=np.asarray(rows,dtype=np.float64)
        if a.ndim!=2 or len(a)<40:raise ValueError(f'Short/empty trajectory in {name}')
        if not np.isfinite(a).all():raise ValueError(f'Non-finite data in {name}')
        dt=np.diff(a[:,0]);sampling=float(np.median(dt))
        if sampling<=0 or not np.allclose(dt,sampling,rtol=5e-4,atol=1e-7):
            raise ValueError(f'Irregular/nonmonotonic time samples in {name}')
        return a[:,1].astype('float32'),a[:,2].astype('float32'),sampling


def import_manifest(zip_file,mapping_file,out,allow_unverified_fixture=False):
    zip_file=Path(zip_file); mapping=json.loads(Path(mapping_file).read_text())
    if '_stage7_discovery' in mapping and mapping.get('_stage7_review') not in (
            'ACCEPTED_FOR_SYNTHETIC_PIPELINE_TEST_ONLY', 'ACCEPTED_FOR_OFFICIAL_IMPORT'):
        raise ValueError('Stage 7 discovered split plan needs explicit researcher review and acceptance')
    if mapping.get('_stage7_review') == 'ACCEPTED_FOR_OFFICIAL_IMPORT' and mapping['_stage7_discovery'].get('official_checksum_verified') is not True:
        raise ValueError('Cannot accept unverified fixture for OFFICIAL import')
    actual_md5=checksum(zip_file)
    original=actual_md5==EXPECTED_MD5
    if not original and not allow_unverified_fixture:
        raise ValueError(f'Archive MD5 {actual_md5} does not match official Stuttgart release {EXPECTED_MD5}. '\
                         'Use --allow-fixture only for explicitly labeled test data, never to claim published results.')
    keys={'train','val','test','ood_groups'}
    if not keys.issubset(mapping):raise ValueError(f'Mapping requires {sorted(keys)}')
    if not mapping['ood_groups']:raise ValueError('At least one explicit OOD group is required')
    splits={s:mapping[s] for s in ('train','val','test')}
    splits.update({f'ood_{g}':v for g,v in mapping['ood_groups'].items()})
    if any(not isinstance(x,list) or not x for x in splits.values()):
        raise ValueError('Every split must list original CSV paths')
    paths=[p for files in splits.values() for p in files]
    if len(set(paths))!=len(paths):raise ValueError('A source CSV appears in multiple splits')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    result={'md5':actual_md5,'source_archive_path':str(zip_file.resolve()),
            'official_archive_verified':original,'origin':'doi:10.18419/DARUS-4768' if original else 'unverified_test_fixture',
            'schema':'statesim CSV t,u_1,y_1; hidden x_i ignored','clean_targets_available':False,
            'split_manifest':str(mapping_file),'splits':{}}
    fingerprints=set()
    with zipfile.ZipFile(zip_file) as z:
        names=set(z.namelist())
        for split,files in splits.items():
            uu=[];yy=[];dts=[]
            for path in files:
                if path not in names:raise FileNotFoundError(f'Mapping refers to absent file: {path}')
                u,y,dt=read_csv(z,path)
                h=hashlib.sha256(u.tobytes()+y.tobytes()).hexdigest()
                if h in fingerprints:raise ValueError('Trajectory content duplicated across original splits')
                fingerprints.add(h);uu.append(u);yy.append(y);dts.append(dt)
            if len({len(u) for u in uu})!=1:raise ValueError(f'Mixed trajectory lengths in {split}')
            if not np.allclose(dts,dts[0],rtol=1e-4):raise ValueError(f'Variable sampling within {split}')
            f=out/f'{split}.npz';np.savez_compressed(f,u=np.stack(uu),y=np.stack(yy),dt=np.float32(dts[0]))
            result['splits'][split]={'trajectories':len(files),'samples':len(uu[0]),'dt':float(dts[0]),
                                     'sha256':checksum(f,'sha256'),'file':f.name}
    (out/'provenance.json').write_text(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--zip',required=True);p.add_argument('--mapping');p.add_argument('--out')
    p.add_argument('--list',action='store_true');p.add_argument('--allow-fixture',action='store_true')
    a=p.parse_args()
    if a.list:
        print(json.dumps(list_contents(a.zip)[:500],indent=2))
    else:
        if not a.mapping or not a.out: p.error('--mapping and --out are required unless --list is used')
        print(json.dumps(import_manifest(a.zip,a.mapping,a.out,a.allow_fixture),indent=2))
