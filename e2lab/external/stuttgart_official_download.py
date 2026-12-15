"""Resumable official Stuttgart dataset download with strict identity verification.

Run on a network-enabled machine; never reports success until the entire
published archive passes its MD5 and ZIP-structure checks. Existing .part files
are resumed only if server acknowledges RFC 7233 byte ranges correctly.
"""
from __future__ import annotations
import argparse, hashlib, json, os, time, zipfile
from pathlib import Path
from urllib.request import Request,urlopen

URL='https://darus.uni-stuttgart.de/api/access/datafile/364205'
MD5='04949dfadc2bd01a404223ca93e7d789'

def digest(path,algorithm='md5'):
    h=hashlib.new(algorithm)
    with Path(path).open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()

def fetch_verified(dest,url=URL,expected_md5=MD5,max_retries=3,opener=urlopen,
                   chunk_bytes=4*1024*1024):
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if digest(dest)==expected_md5 and zipfile.is_zipfile(dest):
            return {'status':'existing_verified','path':str(dest),'md5':expected_md5,'bytes':dest.stat().st_size}
        raise ValueError('Destination exists but does NOT match the published archive. Refusing to overwrite it.')
    part=Path(str(dest)+'.part')
    for attempt in range(max_retries):
        have=part.stat().st_size if part.exists() else 0
        headers={'User-Agent':'residual-physics-research/1.0'}
        if have:headers['Range']=f'bytes={have}-'
        try:
            response=opener(Request(url,headers=headers),timeout=60)
            with response as r:
                status=getattr(r,'status',200)
                if have and status==206:
                    content_range=r.headers.get('Content-Range','')
                    if not content_range.startswith(f'bytes {have}-'):
                        raise RuntimeError(f'Server returned inconsistent Content-Range: {content_range}')
                    mode='ab'
                elif have and status==200:
                    # Server ignored Range. Safely restart; never append duplicate bytes.
                    mode='wb'
                elif status==200:
                    mode='wb'
                else:
                    raise RuntimeError(f'Unexpected download response status {status}')
                with part.open(mode) as f:
                    while True:
                        b=r.read(chunk_bytes)
                        if not b:break
                        f.write(b)
            # Successful response; don't retry bad integrity silently.
            found=digest(part)
            if found!=expected_md5:
                raise ValueError(f'Published MD5 mismatch: expected {expected_md5}, found {found}. '
                                 'Retained .part for investigation; no official-data claim permitted.')
            if not zipfile.is_zipfile(part) or zipfile.ZipFile(part).testzip() is not None:
                raise ValueError('Downloaded file is not an intact ZIP archive')
            part.replace(dest)
            return {'status':'downloaded_verified','path':str(dest),'bytes':dest.stat().st_size,
                    'md5':found,'sha256':digest(dest,'sha256'),'source':url}
        except (OSError,TimeoutError,ConnectionError) as e:
            if attempt==max_retries-1:raise
            time.sleep(min(attempt+1,3))
    raise RuntimeError('Download did not complete')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description='Download and verify official Stuttgart 2025 dataset')
    ap.add_argument('--out',required=True,help='Output ZIP path, not an extracted folder')
    a=ap.parse_args();print(json.dumps(fetch_verified(a.out),indent=2))
