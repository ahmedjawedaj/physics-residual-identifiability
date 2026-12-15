"""Checks for the locally reconstructed NRI SpringSim source-port.

Provenance matters: the original upstream file bytes were not downloaded.
"""
import importlib.util
from pathlib import Path
import numpy as np
import torch
from e2lab.external.physics2d import HybridSpring2D
from e2lab.external.nri_data import pack_original_nri

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'external_sources/nri_source_port/synthetic_sim.py'

def load_spring_sim():
    spec=importlib.util.spec_from_file_location('nri_source_port',SOURCE)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m.SpringSim

def test_source_port_trajectory_seed_reproducibility():
    Sim=load_spring_sim()
    np.random.seed(171)
    a,b,g=Sim().sample_trajectory(T=200,sample_freq=20)
    np.random.seed(171)
    aa,bb,gg=Sim().sample_trajectory(T=200,sample_freq=20)
    np.testing.assert_array_equal(a,aa)
    np.testing.assert_array_equal(b,bb)
    np.testing.assert_array_equal(g,gg)
    assert a.shape==(9,2,5)
    assert np.isfinite(a).all()
    assert np.allclose(g,g.T)
    assert np.all(np.diag(g)==0)
    assert set(np.unique(g)).issubset({0.0,1.0})

def test_source_port_short_run_energy_consistency():
    Sim=load_spring_sim()
    np.random.seed(100)
    model=Sim()
    loc,vel,g=model.sample_trajectory(T=1000,sample_freq=20)
    energy=np.array([model._energy(x,v,g) for x,v in zip(loc,vel)])
    assert np.isfinite(energy).all()
    assert (energy.max()-energy.min())/(energy.mean()+1e-9)<2e-3

def test_physics_model_matches_source_port_spring_force():
    torch.manual_seed(8)
    state=torch.randn(2,2,2,5)*.3
    graph=torch.tensor([[[0,1,0,1,0],[1,0,1,0,0],[0,1,0,0,0],[1,0,0,0,1],[0,0,0,1,0]]]*2,dtype=torch.float32)
    model=HybridSpring2D(variant='M0',k_init=.1)
    model.eval()
    with torch.no_grad():
        actual=model(state,graph)[:,1]
        p=state[:,0]
        expected=.1*(torch.bmm(p,graph.transpose(1,2))-p*graph.sum(-1)[:,None,:])
    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)

def test_manifest_preserves_local_reconstruction_provenance(tmp_path):
    generated=ROOT/'external_sources/nri_source_port/generated'
    if not (generated/'generation_manifest.json').exists():
        return
    result=pack_original_nri(generated,tmp_path,dt=.02,suffix='_springs5')
    assert result['origin']=='locally_reconstructed_NRI_upstream_SpringSim'
    assert result['official_dataset_downloaded'] is False
    with np.load(tmp_path/'test.npz',allow_pickle=False) as z:
        assert z['states'].shape==(20,79,2,2,5)
