"""Audit actual stored upgrade artifacts; no expensive experiment retraining."""
from pathlib import Path
import hashlib,json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def test_protocols_are_hashed_and_frozen():
    for ver in ('v1','v2'):
        p=ROOT/'protocols'/f'locked_{ver}.json'
        expected=(ROOT/'protocols'/f'locked_{ver}.sha256').read_text().split()[0]
        assert hashlib.sha256(p.read_bytes()).hexdigest()==expected


def test_multidata_has_complete_fits_and_sealed_tests():
    r=ROOT/'runs'/'cycle10_multidata'
    summary=json.loads((r/'fits.json').read_text())
    rows=json.loads((r/'multidata_test_results.json').read_text())
    assert len(summary)==60 and len(rows)==60
    assert len({(x['data_seed'],x['regime'],x['variant'],x['train_seed']) for x in summary})==60
    for d in (1201,1202,1203,1204,1205):
        for reg in ('R1','R2'):
            trainroot=r/'data_seeds'/f'data_{d}'
            assert not (trainroot/'data'/f'{reg}_test.npz').exists()
            assert (trainroot/'sealed_test'/f'{reg}_test.npz').exists()
            with np.load(trainroot/'data'/f'{reg}_train.npz') as a, np.load(trainroot/'sealed_test'/f'{reg}_test.npz') as b:
                assert not np.array_equal(a['states'][:12,0],b['states'][:,0])


def test_stress_grid_and_other_evidence_complete():
    r=ROOT/'runs'
    stress=json.loads((r/'cycle10_stress'/'stress_results.json').read_text())
    assert len(stress)==270
    assert len({(x['regime'],x['seed'],x['amplitude'],x['force_strength'],x['noise_fraction']) for x in stress})==270
    second=json.loads((r/'cycle11_second_family'/'results.json').read_text())
    assert len(second)==20
    old=json.loads((ROOT/'results'/'evaluation.json').read_text())
    assert len(old)==240
    assert len(list((ROOT/'results').glob('R*/M*/seed_*/model.pt')))==60
