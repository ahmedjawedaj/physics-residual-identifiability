"""Aggregate official-data evaluation outputs into one auditable JSON (no new training, no data re-reads).

Stuttgart: per-split observed-output RMSE per model over optimizer seeds 11, 22, 33.
Seeds share one fixed data release, so seed spread is optimizer variability only, not data-draw uncertainty.
"""
import json
from pathlib import Path
import numpy as np

SPLITS = ['test'] + [f'ood_group_{i:02}' for i in range(1, 11)]
MODELS = ['persistence', 'linear', 'physics', 'neural', 'hybrid']


def stuttgart(root='external_sources/stuttgart_official', seeds=(11, 22, 33)):
    root = Path(root)
    tab = {s: {m: [] for m in MODELS} for s in SPLITS}
    for seed in seeds:
        rep = json.loads((root / 'heldout' / f'seed{seed}' / 'multiwindow_results.json').read_text())
        assert rep['source'] == 'official_stuttgart_dataset'
        for row in rep['evaluation']:
            tab[row['split']][row['model']].append(row['rmse_observed'])
    out = {'source': 'official_stuttgart_dataset doi:10.18419/DARUS-4768 (MD5 verified)', 'seeds': list(seeds),
           'metric': 'observed noisy-output RMSE, 8 windows, horizon 20 steps', 'splits': {}}
    for s in SPLITS:
        out['splits'][s] = {m: {'mean': float(np.mean(v)), 'sd_over_seeds': float(np.std(v, ddof=1)) if len(v) > 1 else None,
                                'n_seeds': len(v)} for m, v in tab[s].items()}
    ood = [s for s in SPLITS if s != 'test']
    out['ood_macro_mean'] = {m: float(np.mean([tab[s][m] and np.mean(tab[s][m]) for s in ood])) for m in MODELS}
    out['id_test'] = {m: float(np.mean(tab['test'][m])) for m in MODELS}
    out['rank_id'] = sorted(MODELS, key=lambda m: out['id_test'][m])
    out['rank_ood_macro'] = sorted(MODELS, key=lambda m: out['ood_macro_mean'][m])
    out['claim_limits'] = ('One fixed official data release, three optimizer seeds, scalar noisy input-output series. '
                           'No clean states, so no parameter recovery claim. The physics term is a hypothesised coupled '
                           'mass-spring-damper form and is misspecified for this nonlinear system.')
    return out


def nri(root='external_bench/official_checkpoints', seeds=(2026, 11, 22), manifest='external_bench/official_nri/manifest.json'):
    """Official-code-generated NRI SpringSim data (pinned commit, no published data hash), three optimizer seeds."""
    root = Path(root)
    rows = {}
    for seed in seeds:
        for r in json.loads((root / f'seed{seed}' / 'benchmark_summary.json').read_text()):
            assert r['training_seed'] == seed
            rows.setdefault(r['variant'], []).append(r)
    out = {'source': 'NRI SpringSim code pinned at e63fcb0144bca60eb1cffed9a94489de928d6c23, data generated locally with that code',
           'caveat': 'The official data release was not downloaded and the upstream publishes no data hash. This is official-code-generated data, not the official file.',
           'seeds': list(seeds), 'split_counts': {'train': 80, 'val': 20, 'test': 20}, 'horizon_steps': 30,
           'manifest_sha256_of_splits': {k: v['sha256'] for k, v in json.loads(Path(manifest).read_text())['splits'].items()}, 'variants': {}}
    for v, rs in rows.items():
        def agg(key):
            xs = [r[key] for r in rs if r.get(key) is not None]
            return {'mean': float(np.mean(xs)), 'sd_over_seeds': float(np.std(xs, ddof=1)) if len(xs) > 1 else None, 'n': len(xs)} if xs else None
        out['variants'][v] = {'test_pos_rmse': agg('test_pos_rmse'), 'test_vel_rmse': agg('test_vel_rmse'), 'fitted_k': agg('fitted_k'), 'fitted_c': agg('fitted_c'),
                              'best_step': [r['best_step'] for r in rs]}
    out['true_spring_coefficient'] = 0.1
    out['claim_limits'] = ('Equal-mass 2D harmonic springs, fully known force law for M0, full states observed, graph given. Seeds share one dataset so spread is optimizer variability only. '
                           'Graph inference is not evaluated.')
    return out


if __name__ == '__main__':
    r = stuttgart()
    Path('external_sources/stuttgart_official/OFFICIAL_RESULTS_SUMMARY.json').write_text(json.dumps(r, indent=2))
    print(json.dumps({k: r[k] for k in ('id_test', 'ood_macro_mean', 'rank_id', 'rank_ood_macro')}, indent=2))
    n = nri()
    Path('external_bench/official_checkpoints/OFFICIAL_RESULTS_SUMMARY.json').write_text(json.dumps(n, indent=2))
    print(json.dumps({v: {k: (x or {}).get('mean') for k, x in d.items() if k != 'best_step'} for v, d in n['variants'].items()}, indent=2))
