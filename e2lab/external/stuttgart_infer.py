"""Standalone inference after loading a selected scalar-IO checkpoint."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .stuttgart_scalar import _load,ScalarDynamics,test_result


def infer(data_root, checkpoint, split, output):
    if split not in ('test','ood'):raise ValueError('Inference split must be test or ood')
    data,dt=_load(data_root,split)
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=ScalarDynamics(variant=ck['variant'],width=int(ck['width']))
    model.load_state_dict(ck['weights']);model.eval()
    result=test_result(model,data,dt,20)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,predictions=result['predictions'],truth=result['truth'],dt=np.float32(dt),
                        variant=np.array(ck['variant']))
    return {key:value for key,value in result.items() if key not in ('predictions','truth')}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--split',choices=['test','ood'],default='test')
    p.add_argument('--output',required=True)
    a=p.parse_args();print(json.dumps(infer(a.data,a.checkpoint,a.split,a.output),indent=2))
