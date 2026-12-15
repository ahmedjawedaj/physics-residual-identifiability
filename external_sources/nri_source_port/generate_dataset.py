"""Run the NRI SpringSim source-faithful port and save original NRI .npy schema.

Our CLI adds explicit provenance and split manifests. The underlying SpringSim
implements the cited upstream formula, but source bytes are NOT downloaded.
"""
import argparse, hashlib, json, pathlib, sys
import numpy as np
from synthetic_sim import SpringSim

p=argparse.ArgumentParser()
p.add_argument('--out',type=pathlib.Path,required=True)
p.add_argument('--num-train',type=int,default=80)
p.add_argument('--num-valid',type=int,default=20)
p.add_argument('--num-test',type=int,default=20)
p.add_argument('--length',type=int,default=1600)
p.add_argument('--sample-freq',type=int,default=20)
p.add_argument('--n-balls',type=int,default=5)
p.add_argument('--seed',type=int,default=20261114)
args=p.parse_args()
if any(x<=0 for x in [args.num_train,args.num_valid,args.num_test,args.length,args.sample_freq,args.n_balls]):raise ValueError('Positive arguments required')
if args.n_balls<2 or args.length%args.sample_freq:raise ValueError('Bad n/length/sampling')
args.out.mkdir(parents=True,exist_ok=True)
np.random.seed(args.seed)
sim=SpringSim(n_balls=args.n_balls,noise_var=0.)
suffix=f'_springs{args.n_balls}'
manifest={'origin':'locally_reconstructed_NRI_upstream_SpringSim','is_downloaded_official_data':False,
 'url':'https://github.com/ethanfetaya/NRI','upstream_synthetic_sim_blob_sha':'76ef2ab1bdb3d4d6982cca3da98157746cd552b2',
 'seed':args.seed,'fine_step':0.001,'sample_freq':args.sample_freq,'sample_dt':.001*args.sample_freq,'n_balls':args.n_balls,
 'train_val_test_counts':{'train':args.num_train,'valid':args.num_valid,'test':args.num_test},'splits':{}}
for split,count in [('train',args.num_train),('valid',args.num_valid),('test',args.num_test)]:
    loc=[];vel=[];edges=[]
    for i in range(count):
        a,b,c=sim.sample_trajectory(T=args.length,sample_freq=args.sample_freq)
        loc.append(a);vel.append(b);edges.append(c)
    payload={'loc':np.stack(loc),'vel':np.stack(vel),'edges':np.stack(edges)}
    for k,v in payload.items():np.save(args.out/f'{k}_{split}{suffix}.npy',v)
    manifest['splits'][split]={k:{'shape':list(v.shape),'sha256':hashlib.sha256(v.tobytes()).hexdigest()} for k,v in payload.items()}
(args.out/'generation_manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({'output':str(args.out),'origin':manifest['origin'],'shapes':{s:{k:v['shape'] for k,v in x.items()} for s,x in manifest['splits'].items()}},indent=2))
