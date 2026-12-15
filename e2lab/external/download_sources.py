"""Optional network-enabled downloader. Never claims a download unless verified.

  python -m e2lab.external.download_sources --provider nri --out external_sources/nri
  python -m e2lab.external.download_sources --provider stuttgart --out external_sources/stuttgart

Stuttgart is ~752 MB (compressed); the official file may need more disk on extraction.
"""
from pathlib import Path
from urllib.request import Request,urlopen
import argparse,hashlib,json,zipfile

NRI={
    'generate_dataset.py':'https://raw.githubusercontent.com/ethanfetaya/NRI/master/data/generate_dataset.py',
    'synthetic_sim.py':'https://raw.githubusercontent.com/ethanfetaya/NRI/master/data/synthetic_sim.py',
}
API='https://darus.uni-stuttgart.de/api/datasets/:persistentId/?persistentId=doi:10.18419/DARUS-4768'

def fetch(url,dest):
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    temp=dest.with_suffix(dest.suffix+'.part')
    h=hashlib.sha256();n=0
    with urlopen(Request(url,headers={'User-Agent':'residual-physics-research/1.0'}),timeout=45) as resp,temp.open('wb') as out:
        while True:
            b=resp.read(1024*1024)
            if not b:break
            out.write(b);h.update(b);n+=len(b)
    temp.replace(dest)
    return {'name':dest.name,'bytes':n,'sha256':h.hexdigest(),'source':url}

def download_nri(out):
    ret=[fetch(url,Path(out)/name) for name,url in NRI.items()]
    (Path(out)/'download_manifest.json').write_text(json.dumps(ret,indent=2))
    return ret

def discover_stuttgart(out,download=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    meta=fetch(API,out/'dataverse_metadata.json')
    data=json.loads((out/'dataverse_metadata.json').read_text())
    files=data['data']['latestVersion']['files']
    inventory=[{'id':x['dataFile']['id'],'name':x['dataFile']['filename'],
                'bytes':x['dataFile'].get('filesize'),'md5':x['dataFile'].get('md5')} for x in files]
    (out/'file_inventory.json').write_text(json.dumps(inventory,indent=2))
    if download:
        for item in inventory:
            r=fetch(f"https://darus.uni-stuttgart.de/api/access/datafile/{item['id']}",out/item['name'])
            if item['name'].endswith('.zip') and not zipfile.is_zipfile(out/item['name']):
                raise ValueError('Downloaded archive failed ZIP validation')
    return inventory

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provider',choices=['nri','stuttgart'],required=True)
    p.add_argument('--out',required=True);p.add_argument('--download-stuttgart',action='store_true')
    a=p.parse_args()
    print(json.dumps(download_nri(a.out) if a.provider=='nri' else discover_stuttgart(a.out,a.download_stuttgart),indent=2))
