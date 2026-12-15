"""Safely inventory the published Stuttgart archive before defining data tensors.

The published dataset is scalar input-output (1 input, 1 output), NOT the same
full-state 6-node graph trajectories as R0-R3. Do not force it into GNN arrays.
"""
from pathlib import Path
import zipfile,json,argparse

def inspect(path,out=None):
    p=Path(path)
    if not zipfile.is_zipfile(p):raise ValueError('Expected valid original Stuttgart ZIP')
    with zipfile.ZipFile(p) as z:
        files=[{'name':x.filename,'bytes_uncompressed':x.file_size,'bytes_compressed':x.compress_size}
               for x in z.infolist() if not x.is_dir()]
    record={'source_doi':'10.18419/DARUS-4768','zip_file':str(p), 'files':files,
            'warning':'Training requires inspecting actual observable signals and sampling metadata; no fabricated full-state graph mapping.'}
    if out:Path(out).write_text(json.dumps(record,indent=2))
    return record

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('zip');a.add_argument('--out');args=a.parse_args()
    result=inspect(args.zip,args.out)
    print('zip entries:',len(result['files']))
    for f in result['files'][:40]:print(f['name'],f['bytes_uncompressed'])
