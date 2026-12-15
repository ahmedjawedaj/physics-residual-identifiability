"""Exploratory orthogonality-anchor sample-size sensitivity, NOT confirmatory.

Uses already inspected prospective datasets; no changes to the frozen main
Phase 13 checkpoints. Variants are stored under separate experiment identifiers.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
from .orthogonal_baseline import train_projected,evaluate_projected
from .duffing import sha
PROTOCOL={'id':'PHASE13_EXPLORATORY_ANCHOR_SIZE_V1','datasets':[1401,1402,1403,1404,1405],
          'seeds':[11,23],'sizes':[128,512,1024],'updates':160,
          'label':'POST_HOC_EXPLORATORY_ANCHOR_SIZE_SENSITIVITY_NOT_CONFIRMATORY'}

def run(root,draws=None):
    root=Path(root);bench=root/'external_bench'/'thesis_duffing_prospective13'
    out=root/'external_bench'/'thesis_anchor_ablation13';out.mkdir(parents=True,exist_ok=True)
    p=out/'FROZEN_PROTOCOL.json'
    if p.exists() and json.loads(p.read_text())!=PROTOCOL:raise ValueError('anchor ablation protocol mismatch')
    p.write_text(json.dumps(PROTOCOL,indent=2))
    rows=[]
    for draw in (draws if draws is not None else PROTOCOL['datasets']):
        if draw not in PROTOCOL['datasets']:raise ValueError('not a declared dataset')
        data=bench/'datasets'/str(draw)
        for size in PROTOCOL['sizes']:
            ck=out/'checkpoints'/f'anchors{size}'/str(draw) if size!=512 else bench/'checkpoints'/str(draw)
            for seed in PROTOCOL['seeds']:
                if size!=512:train_projected(data,ck,seed,updates=PROTOCOL['updates'],n_anchor=size)
                items=evaluate_projected(data,ck,seed,out/'evaluations'/f'anchors{size}'/str(draw)/str(seed))
                rows.extend(dict(x,dataset_seed=draw,anchor_count=size) for x in items)
            print(f'anchor ablation draw {draw} size {size} completed',flush=True)
    # Preserve incremental results per draw, merging by unique evaluation identity.
    existing=[];res=out/'ALL_RESULTS.json'
    if res.exists():existing=json.loads(res.read_text())
    merged={(r['dataset_seed'],r['anchor_count'],r['optimizer_seed'],r['split']):r for r in existing}
    merged.update({(r['dataset_seed'],r['anchor_count'],r['optimizer_seed'],r['split']):r for r in rows})
    res.write_text(json.dumps(list(merged.values()),indent=2))
    return list(merged.values())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',default='.');p.add_argument('--draws',nargs='*',type=int,default=None)
    a=p.parse_args();run(Path(a.project_root),a.draws)
