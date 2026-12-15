"""Unified CLI: NRI original conversion, NRI-style demo, training, and inference."""
import argparse,json
from pathlib import Path
import numpy as np
from .nri_data import generate_nri_style,pack_original_nri
from .train2d import train,load_split,infer


def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='command',required=True)
    g=sp.add_parser('generate-fixture');g.add_argument('--out',required=True);g.add_argument('--train',type=int,default=64);g.add_argument('--val',type=int,default=16);g.add_argument('--test',type=int,default=16)
    c=sp.add_parser('convert-nri');c.add_argument('--source',required=True);c.add_argument('--out',required=True);c.add_argument('--dt',type=float,default=.1)
    t=sp.add_parser('train');t.add_argument('--data',required=True);t.add_argument('--out',required=True);t.add_argument('--iterations',type=int,default=240);t.add_argument('--seed',type=int,default=2026)
    i=sp.add_parser('infer');i.add_argument('--data',required=True);i.add_argument('--model',required=True);i.add_argument('--out',required=True);i.add_argument('--steps',type=int,default=15)
    args=p.parse_args()
    if args.command=='generate-fixture':
        print(json.dumps(generate_nri_style(args.out,(args.train,args.val,args.test)),indent=2))
    elif args.command=='convert-nri':
        print(json.dumps(pack_original_nri(args.source,args.out,dt=args.dt),indent=2))
    elif args.command=='train':
        train(args.data,args.out,iterations=args.iterations,seed=args.seed)
    else:
        st,gr,dt,ids=load_split(args.data,'test')
        steps=min(args.steps,st.shape[1]-1)
        yp=infer(args.model,st[:4,0].numpy(),gr[:4].numpy(),steps=steps)
        actual=st[:4,:steps+1].numpy()
        out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out,predictions=yp,truth=actual,graphs=gr[:4].numpy(),ids=ids[:4],dt=np.float32(dt))
        print('inference_samples',len(yp),'steps',steps,'position_rmse',np.sqrt(np.mean((yp[:,-1,0]-actual[:,-1,0])**2)))
if __name__=='__main__':main()
