"""NRI spring benchmark IO and an independent NRI-style fixture generator.

The NRI-style fixture emulates the *documented mechanics* of the official
SpringSim; it is NOT a download of an official NRI dataset, nor is it an exact
replication of published NRI results. The load_nri_files() path consumes
original outputs from https://github.com/ethanfetaya/NRI/data/generate_dataset.py.

Official origin: Kipf et al., Neural Relational Inference (2018), MIT license.
Official generator github blob SHA (verified 2026-11):
    synthetic_sim.py: 76ef2ab1bdb3d4d6982cca3da98157746cd552b2
    generate_dataset.py: 37d82a8315698acca28f2596c8955079df896e99
"""
from pathlib import Path
import json
import hashlib
import numpy as np

DT_FINE=0.001
SPRING_K=0.1


def nri_style_spring_trajectory(rng, n=5, length=1600, sample_freq=20, damping=0.0):
    """Independent vectorized Verlet-like NRI-style integrator with elastic box.

    Returns [T,2,2,N] (state, spatial dim, nodes), edge weights [N,N].
    Spatial dim 0/1 is x/y, state dim 0/1 is position/velocity.
    This is a synthetic *adapter fixture*, not original NRI data.
    """
    if length % sample_freq != 0 or n<2:
        raise ValueError('length must be multiple of sample_freq and n >= 2')
    raw=(rng.uniform(size=(n,n)) < 0.5).astype(np.float64)
    edges=np.tril(raw,-1)
    edges=edges+edges.T
    pos=rng.normal(scale=0.5,size=(2,n))
    vel=rng.normal(size=(2,n))
    vel=0.5*vel/(np.linalg.norm(vel,axis=0,keepdims=True)+1.e-12)
    def reflect(p,v):
        # reflections occur only on contact; bounds have no impact in normal fixtures
        above=p>5.0;below=p< -5.0
        p[above]=10.0-p[above];v[above]=-np.abs(v[above])
        p[below]=-10.0-p[below];v[below]=np.abs(v[below])
    def acceleration(p):
        # F_i = .1 sum_j edge_ij (p_j - p_i), unit masses
        f= SPRING_K * (p @ edges.T - p*edges.sum(axis=1)[None,:])
        if damping:
            f += damping * (vel @ edges.T - vel*edges.sum(axis=1)[None,:])
        return np.clip(f,-100.,100.)
    vel+=DT_FINE*acceleration(pos)
    out=[]
    for i in range(1,length):
        pos+=DT_FINE*vel
        reflect(pos,vel)
        vel+=DT_FINE*acceleration(pos)
        if i%sample_freq==0:
            out.append(np.stack((pos.copy(),vel.copy()),axis=0))
    return np.stack(out).astype(np.float32),edges.astype(np.float32)


def generate_nri_style(root,counts=(64,16,16),n=5,length=1600,sample_freq=20,seed=20261114,damping=0.0):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    metadata={'origin':'independently_generated_NRI_style_fixture_NOT_official_NRI',
        'official_source':'https://github.com/ethanfetaya/NRI',
        'generator':'e2lab.external.nri_data.nri_style_spring_trajectory',
        'dt':DT_FINE*sample_freq,'n_nodes':n,'length':length,'sample_freq':sample_freq,
        'seed':seed,'true_spring_k':SPRING_K,'damping':damping,'splits':{}}
    for si,(split,count) in enumerate(zip(('train','val','test'),counts)):
        rng=np.random.default_rng(np.random.SeedSequence([seed,si+101]))
        states=[];graphs=[]
        for _ in range(count):
            s,e=nri_style_spring_trajectory(rng,n,length,sample_freq,damping=damping)
            states.append(s);graphs.append(e)
        states=np.stack(states);graphs=np.stack(graphs)
        ids=np.array([f'nri_style_{split}_{i:04}' for i in range(count)])
        np.savez_compressed(root/f'{split}.npz',states=states,edges=graphs,ids=ids,dt=np.float32(DT_FINE*sample_freq))
        metadata['splits'][split]={'count':count,'shape':list(states.shape),
            'sha256':hashlib.sha256(states.tobytes()).hexdigest(),
            'id_sha256':hashlib.sha256(ids.tobytes()).hexdigest()}
    (root/'manifest.json').write_text(json.dumps(metadata,indent=2))
    return metadata


def load_nri_files(path,split,suffix='_springs5',dt=0.1):
    """Load *official* NRI generated .npy files (no graph or target leakage).
    Expected loc/vel: [trajectories,time,xy,nodes], edges:[trajectories,nodes,nodes].
    dt must match sample_freq * 0.001 used by the external generator.
    """
    path=Path(path)
    names={k:path/f'{k}_{split}{suffix}.npy' for k in ('loc','vel','edges')}
    missing=[str(p) for p in names.values() if not p.exists()]
    if missing: raise FileNotFoundError('Missing official NRI files: '+', '.join(missing))
    loc=np.load(names['loc'],allow_pickle=False).astype(np.float32)
    vel=np.load(names['vel'],allow_pickle=False).astype(np.float32)
    graph=np.load(names['edges'],allow_pickle=False).astype(np.float32)
    if loc.shape!=vel.shape or loc.ndim!=4 or loc.shape[2]!=2 or graph.shape!=(len(loc),loc.shape[-1],loc.shape[-1]):
        raise ValueError(f'Unexpected NRI data shapes loc {loc.shape} vel {vel.shape} edges {graph.shape}')
    states=np.stack((loc,vel),axis=2)
    if not np.all(np.isfinite(states)): raise ValueError('Nonfinite states')
    return states,graph,dt


def pack_original_nri(path,out,dt=.1,suffix='_springs5'):
    """Convert all available original generated splits without mixing trajectories."""
    path=Path(path);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    generator_metadata = path / 'generation_manifest.json'
    origin = 'official_NRI_generator_outputs_unverified_source'
    upstream_commit = None
    if generator_metadata.exists():
        meta = json.loads(generator_metadata.read_text())
        origin = meta.get('origin', origin)
        upstream_commit = meta.get('upstream_synthetic_sim_blob_sha')
    manifest={'origin':origin,
              'official_dataset_downloaded':False if 'locally_reconstructed' in origin else None,
              'source':'https://github.com/ethanfetaya/NRI',
              'upstream_synthetic_sim_blob_sha': upstream_commit,
              'dt':dt,'suffix':suffix,'splits':{}}
    for origin,target in [('train','train'),('valid','val'),('test','test')]:
        states,graphs,_=load_nri_files(path,origin,suffix,dt)
        ids=np.array([f'official_nri_{target}_{i:06d}' for i in range(len(states))])
        np.savez_compressed(out/f'{target}.npz',states=states,edges=graphs,ids=ids,dt=np.float32(dt))
        manifest['splits'][target]={'count':len(states),'shape':list(states.shape),'sha256':hashlib.sha256(states.tobytes()).hexdigest()}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest
