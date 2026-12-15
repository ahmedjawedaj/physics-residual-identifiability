from pathlib import Path
import json
import numpy as np
from e2lab.dataset import trajectories,generate

def test_deterministic_and_disjoint():
    a,e,ia=trajectories('R0','train',6,steps=11)
    b,_,ib=trajectories('R0','train',6,steps=11)
    _,_,iv=trajectories('R0','val',6,steps=11)
    assert np.array_equal(a,b) and np.array_equal(ia,ib)
    assert set(ia).isdisjoint(set(iv))
    assert a.shape==(200,11,2,6)

def test_dataset_no_truth_leak(tmp_path):
    generate(tmp_path,steps=11)
    p=np.load(tmp_path/'data'/'R2_train.npz')
    assert set(p.files)=={'states','edges','ids','dt'}
    assert 'beta' not in str(p.files)
    assert (tmp_path/'oracle'/'ground_truth.json').exists()
    manifests=json.loads((tmp_path/'data'/'manifest.json').read_text())
    assert manifests['regimes']['R2']['ood_topology']['nodes']==8
    assert manifests['regimes']['R2']['test']['count']==40
    assert manifests['regimes']['R2']['ood_size']['topology']=='chain'
