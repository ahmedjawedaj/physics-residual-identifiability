"""Regression and provenance tests for the separately executed post-hoc sweep."""
import json
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[1]

def test_lambda_grid_is_complete():
    raw=[json.loads(p.read_text()) for p in (BASE/'results'/'sensitivity_runs').glob('*.json')]
    combos={(z['regime'],z['variant'],z['lambda'],z['seed']) for z in raw}
    expected={(r,'M4',lam,seed) for r in ('R1','R2') for lam in (0.,.001,.01,.1) for seed in (11,22,33)}
    assert len(raw)==24 and combos==expected
    assert all(z['iterations']==160 and np.isfinite(z['heldout_rmse_200']) for z in raw)

def test_zero_penalty_matches_unconstrained_hybrid():
    raw=[json.loads(p.read_text()) for p in (BASE/'results'/'sensitivity_runs').glob('*.json')]
    saved=json.loads((BASE/'results'/'evaluation.json').read_text())
    for x in raw:
        if x['lambda']!=0.:continue
        y=next(r for r in saved if r['regime']==x['regime'] and r['model']=='M2' and
               r['seed']==x['seed'] and r['split']=='test')
        assert abs(x['estimated_k']-y['k_estimate'])<2e-6
        assert abs(x['heldout_rmse_200']-y['rmse_200'])<2e-6

def test_selected_penalty_depends_only_on_validation():
    s=json.loads((BASE/'results'/'sensitivity_summary.json').read_text())
    for r in ('R1','R2'):
        rows=s['analysis'][r]['grid']
        selected=min(rows,key=lambda x:x['validation_mse_mean'])['lambda']
        assert s['analysis'][r]['selected_lambda_by_validation']==selected
