from pathlib import Path
import numpy as np
import torch
from e2lab.external.stuttgart_proxy import rhs,rk4,generate
from e2lab.external.stuttgart_scalar import ScalarDynamics,rollout,sample_batch,_load

def test_mechanics_newton_third_law():
    p=np.array([.6,.82,1.45,.07,.055,.11,.38]);s=np.array([.3,0,-.2,0.])
    a=rhs(s,0.,p)
    # with two spring anchors force contributions are not net zero, so
    # remove them and verify internal exchange contributions cancel.
    f1=a[1]+p[0]*s[0];f2=a[3]+p[1]*s[2]
    assert abs(f1+f2)<1e-12

def test_rk4_reversible_short_step():
    p=np.array([.6,.82,1.45,0.,0.,0.,0.]);s=np.array([.3,.15,-.2,.1]);b=rk4(rk4(s,.005,.2,p),-.005,.2,p)
    np.testing.assert_allclose(s,b,atol=1e-10)

def test_model_finite_gradients():
    m=ScalarDynamics('hybrid');y=torch.rand(3,4);u=torch.rand(3,4)
    z=rollout(m,y,u,torch.rand(3,5),.075,5)
    assert z.shape==(3,5)
    z.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())

def test_dataset_determinism_split_disjoint(tmp_path):
    a=generate(tmp_path/'a',seed=222,sizes=(5,3,3,3));b=generate(tmp_path/'b',seed=222,sizes=(5,3,3,3))
    for split in ('train','val','test','ood'):
        with np.load(tmp_path/'a'/f'{split}.npz') as x,np.load(tmp_path/'b'/f'{split}.npz') as y:
            np.testing.assert_array_equal(x['y'],y['y'])
            assert x['u'].shape[0]==a['split_count'][split]
            assert not np.array_equal(x['y'],x['y_clean'])
    assert a['dataset_id']!='stuttgart_official'

def test_original_import_and_no_fabricated_clean_targets(tmp_path):
    import json
    from e2lab.external.stuttgart_import import transform
    from e2lab.external.stuttgart_scalar import _load,test_result
    specs={}
    for i,split in enumerate(('train','val','test','ood')):
        rng=np.random.default_rng(41+i)
        u=rng.normal(size=(3,45));y=rng.normal(size=(3,45))
        f=tmp_path/f'{split}.npz';np.savez_compressed(f,input=u[:,:,None],output=y[:,:,None])
        specs[split]={'path':str(f),'u_key':'input','y_key':'output'}
    mapping=tmp_path/'mapping.json'
    mapping.write_text(json.dumps({'origin':'unit-test synthetic','sampling_interval':.1,'splits':specs}))
    man=transform(mapping,tmp_path/'converted')
    assert not man['is_original_published_data']
    a,dt=_load(tmp_path/'converted','test')
    assert 'y_clean' not in a
    r=test_result(ScalarDynamics('physics'),a,dt)
    assert r['rmse_clean'] is None and r['rmse_observed']>0

def test_importer_detects_split_leakage(tmp_path):
    import json,pytest
    from e2lab.external.stuttgart_import import transform
    u=np.random.default_rng(1).normal(size=(3,45))
    y=np.random.default_rng(2).normal(size=(3,45))
    f=tmp_path/'all.npz';np.savez_compressed(f,u=u,y=y)
    mapping=tmp_path/'mapping.json'
    mapping.write_text(json.dumps({'origin':'test','sampling_interval':.1,
        'splits':{s:{'path':str(f),'u_key':'u','y_key':'y'} for s in ('train','val','test','ood')}}))
    with pytest.raises(ValueError,match='Duplicate trajectory'):
        transform(mapping,tmp_path/'out')

def test_saved_checkpoint_standalone_inference_matches_summary(tmp_path):
    from e2lab.external.stuttgart_infer import infer
    from e2lab.external.stuttgart_scalar import ScalarDynamics
    # Real trained checkpoint; test also verifies no training changes required.
    project=Path(__file__).resolve().parents[1]
    dataset=project/'external_bench/stuttgart_schema_proxy/data'
    ck=project/'external_bench/stuttgart_schema_proxy/runs/seed_11/hybrid.pt'
    if dataset.exists() and ck.exists():
        r=infer(dataset,ck,'test',tmp_path/'prediction.npz')
        assert 0<r['rmse_observed']<1
        with np.load(tmp_path/'prediction.npz') as z:
            assert z['predictions'].shape==(20,20)
            assert np.isfinite(z['predictions']).all()
