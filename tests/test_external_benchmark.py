import json
from pathlib import Path
import numpy as np
import torch
from e2lab.external.nri_data import generate_nri_style, load_nri_files
from e2lab.external.physics2d import HybridSpring2D,rollout
from e2lab.external.train2d import load_split,train,infer

def test_nri_style_fixture_is_deterministic_and_disjoint(tmp_path):
    a=tmp_path/'a';b=tmp_path/'b'
    generate_nri_style(a,(3,2,2),length=100,sample_freq=10,seed=7)
    generate_nri_style(b,(3,2,2),length=100,sample_freq=10,seed=7)
    ids=[]
    for sp in ['train','val','test']:
        with np.load(a/f'{sp}.npz') as x, np.load(b/f'{sp}.npz') as y:
            np.testing.assert_array_equal(x['states'],y['states'])
            assert x['states'].shape==(3 if sp=='train' else 2,9,2,2,5)
            assert np.all(np.isfinite(x['states']))
            np.testing.assert_allclose(x['edges'],x['edges'].transpose(0,2,1))
            ids.extend(map(str,x['ids']))
    assert len(set(ids))==len(ids)

def test_edge_forces_newton_third_law():
    torch.manual_seed(3)
    model=HybridSpring2D('M2')
    y=torch.randn(2,2,2,5)
    g=torch.ones(2,5,5)-torch.eye(5)[None]
    rhs=model(y,g)
    torch.testing.assert_close(rhs[:,1].sum(-1),torch.zeros_like(rhs[:,1].sum(-1)),atol=1e-6,rtol=0)
    s=rollout(model,y,g,.02,3)
    assert s.shape==(2,4,2,2,5)
    assert torch.isfinite(s).all()

def test_position_translation_equivariance():
    model=HybridSpring2D('M2')
    state=torch.randn(1,2,2,5)
    g=torch.ones(1,5,5)-torch.eye(5)[None]
    shifted=state.clone();shifted[:,0]+=3.14
    torch.testing.assert_close(model(state,g),model(shifted,g),atol=3e-6,rtol=3e-6)

def test_official_nri_input_adapter(tmp_path):
    n,t,m=3,9,5
    loc=np.zeros((n,t,2,m),dtype=np.float32)
    vel=np.ones_like(loc)
    adj=np.zeros((n,m,m),dtype=np.float32)
    for key,a in [('loc',loc),('vel',vel),('edges',adj)]:
        np.save(tmp_path/f'{key}_train_springs5.npy',a)
    state,graph,dt=load_nri_files(tmp_path,'train')
    assert state.shape==(3,9,2,2,5)
    assert (state[:,:,0]==0).all() and (state[:,:,1]==1).all()

def test_checkpoint_train_and_independent_inference(tmp_path):
    d=tmp_path/'data';o=tmp_path/'fit'
    generate_nri_style(d,(8,3,3),length=120,sample_freq=10,seed=2026)
    rec=train(d,o,variants=('M2',),seed=3,iterations=5,horizon=2,batch=4,hidden=8)
    assert len(rec)==1 and np.isfinite(rec[0]['test_pos_rmse'])
    test,graphs,dt,ids=load_split(d,'test')
    got=infer(o/'M2.pt',test[:2,0],graphs[:2],steps=2)
    assert got.shape==(2,3,2,2,5) and np.isfinite(got).all()

def test_missing_damping_changes_trajectory_and_remains_finite():
    from e2lab.external.nri_data import nri_style_spring_trajectory
    r1=np.random.default_rng(6);r2=np.random.default_rng(6)
    bare,edges=nri_style_spring_trajectory(r1,length=200,sample_freq=10,damping=0.)
    damped,edges2=nri_style_spring_trajectory(r2,length=200,sample_freq=10,damping=.18)
    np.testing.assert_array_equal(edges,edges2)
    assert np.all(np.isfinite(damped))
    assert np.max(np.abs(damped-bare))>1e-6

def test_correct_form_2d_oracle_trains_without_hidden_true_parameters():
    model=HybridSpring2D('O1')
    assert model.k is not None and model.c is not None
    z=torch.randn(4,2,2,5)
    g=torch.ones(4,5,5)-torch.eye(5)[None]
    f=model(z,g)
    loss=(f**2).mean();loss.backward()
    assert torch.isfinite(model.log_k.grad).all()
    assert torch.isfinite(model.log_c.grad).all()
