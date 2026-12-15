"""Fail-closed checks on imported benchmark artifacts, without reading test labels.

Checks file identities/metadata only. These do not replace archive MD5 verification
at import time or establish provenance if the researcher falsifies metadata.
"""
from __future__ import annotations
import hashlib,json,zipfile
from pathlib import Path
import numpy as np
from .stuttgart_zip_import import EXPECTED_MD5


def verify_prepared_data(root,*,allow_fixture=False,source_zip=None):
    root=Path(root);info=json.loads((root/'provenance.json').read_text())
    official=info.get('official_archive_verified',False)
    if not official and not allow_fixture:
        raise ValueError('Data are unverified fixture; official benchmark claims prohibited')
    if official:
        # Provenance JSON alone is a claim, not source authentication. Verify
        # the actual original archive before emitting an official result.
        raw=source_zip or info.get('source_archive_path')
        if not raw or not Path(raw).is_file():
            raise ValueError('Original Stuttgart archive is required for official-data claims')
        source_digest=hashlib.md5()
        with Path(raw).open('rb') as archive:
            while part:=archive.read(8*1024*1024):source_digest.update(part)
        if source_digest.hexdigest()!=EXPECTED_MD5:
            raise ValueError('Original Stuttgart archive checksum mismatch')
        if info.get('md5')!=EXPECTED_MD5 or info.get('origin')!='doi:10.18419/DARUS-4768':
            raise ValueError('Official provenance identity is inconsistent')
        counts={name:info['splits'][name]['trajectories'] for name in ('train','val','test')}
        ood=[name for name in info['splits'] if name.startswith('ood_')]
        if counts!={'train':120,'val':20,'test':60} or len(ood)!=10 or any(info['splits'][g]['trajectories']!=50 for g in ood):
            raise ValueError('Official dataset split counts do not match published metadata')
    if not {'train','val','test'}.issubset(info.get('splits',{})):
        raise ValueError('Missing required dataset splits')
    for split,entry in info['splits'].items():
        p=root/entry['file']
        h=hashlib.sha256()
        with p.open('rb') as f:
            while chunk:=f.read(8*1024*1024): h.update(chunk)
        if h.hexdigest()!=entry['sha256']:
            raise ValueError(f'{split} imported file checksum mismatch')
        # Inspect ZIP-contained NumPy headers only. Crucially, training must
        # NOT read held-out label arrays even for shape checking.
        with zipfile.ZipFile(p) as z:
            if set(z.namelist())!={'u.npy','y.npy','dt.npy'}:
                raise ValueError(f'{split} contains unexpected arrays')
            shapes={}
            for field in ('u','y','dt'):
                with z.open(field+'.npy') as stream:
                    version=np.lib.format.read_magic(stream)
                    if version==(1,0):shape,_,_=np.lib.format.read_array_header_1_0(stream)
                    elif version==(2,0):shape,_,_=np.lib.format.read_array_header_2_0(stream)
                    elif version==(3,0):shape,_,_=np.lib.format.read_array_header_3_0(stream)
                    else:raise ValueError(f'{split} unknown NumPy header version: {version}')
                    shapes[field]=shape
        if shapes['u']!=shapes['y'] or len(shapes['u'])!=2 or shapes['u']!=(entry['trajectories'],entry['samples']):
            raise ValueError(f'{split} incompatible with provenance dimensions')
        if shapes['dt']!=():raise ValueError(f'{split} dt is not scalar')
        if not 0<float(entry['dt'])<100:raise ValueError(f'{split} invalid sampling interval')
    return info
