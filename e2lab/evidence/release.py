"""Recompute and hash-audit frozen Phase 14 and Phase 15 evidence.

This verifier uses standard-library JSON/math/hashlib only and never loads
pickle or model code. It checks records and manifests, not scientific novelty.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def assert_close(actual, expected, label, tolerance=1e-9):
    if not math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance):
        raise ValueError(f'{label}: {actual} differs from {expected}')


def paired_p(deltas):
    target = abs(sum(deltas) / len(deltas))
    count = 0
    for signs in itertools.product((-1, 1), repeat=len(deltas)):
        if abs(sum(a*b for a, b in zip(deltas, signs)) / len(deltas)) >= target - 1e-12:
            count += 1
    return count / (2**len(deltas))


def check_duffing(root: Path) -> dict:
    protocol = load(root/'FROZEN_PROTOCOL.json')
    draws, seeds, models = protocol['draws'], protocol['optimizer_seeds'], protocol['models']
    audit, rows, analysis = (load(root/name) for name in
                             ('TRAINING_AUDIT.json', 'ALL_RESULTS.json', 'ANALYSIS.json'))
    if len(draws) != 10 or len(audit) != len(draws)*len(seeds)*len(models):
        raise ValueError('Duffing training matrix incomplete')
    keys = set()
    for record in audit:
        draw, seed, model = record['draw'], record['seed'], record['model']
        key = (draw, seed, model)
        if key in keys or draw not in draws or seed not in seeds or model not in models:
            raise ValueError('Duffing training matrix duplicate or invalid')
        keys.add(key)
        model_path = root/'checkpoints'/str(draw)/f'{model}_seed{seed}.pt'
        if sha(model_path) != record['checkpoint_sha256']:
            raise ValueError(f'bad Duffing checkpoint hash {key}')
        dm = load(root/'datasets'/str(draw)/'manifest.json')
        for split in ('train', 'val'):
            actual = sha(root/'datasets'/str(draw)/f'{split}.npz')
            if actual != dm['files'][f'{split}.npz'] or actual != record[f'{split}_sha256']:
                raise ValueError(f'bad Duffing {split} hash {key}')
        for split, stored in dm['files'].items():
            if sha(root/'datasets'/str(draw)/split) != stored:
                raise ValueError(f'bad Duffing dataset hash {draw}/{split}')
    if len(rows) != len(keys)*3:
        raise ValueError('Duffing evaluation matrix incomplete')
    rowkeys = {(r['draw'], r['optimizer_seed'], r['model'], r['split']) for r in rows}
    expected = {(d,s,m,sp) for d,s,m in keys for sp in ('test','ood_excitation','ood_parameters')}
    if rowkeys != expected or len(rowkeys) != len(rows):
        raise ValueError('Duffing evaluation records duplicate or missing')
    for split, published in analysis['by_split'].items():
        means = {}
        for model in models:
            draw_means = [sum(r['rmse_position'] for r in rows if
                              r['draw']==d and r['model']==model and r['split']==split)/len(seeds)
                          for d in draws]
            means[model] = draw_means
            assert_close(sum(draw_means)/len(draws), published['draw_mean_rmse_position'][model],
                         f'Duffing mean {split}/{model}')
        deltas = [a-b for a,b in zip(means['hybrid_orth'],means['hybrid'])]
        for actual, claimed in zip(deltas, published['paired_draw_differences_orth_minus_hybrid']):
            assert_close(actual,claimed,'Duffing paired difference')
        assert_close(paired_p(deltas), published['exact_two_sided_signflip_p'], 'Duffing p')
        if sum(d < 0 for d in deltas) != published['orth_wins']:
            raise ValueError('Duffing win count mismatch')
    data_audit = load(root/'DATA_AUDIT.json')
    if data_audit['verified_split_files'] != 50 or data_audit['unique_trajectories'] != 2100:
        raise ValueError('Duffing data audit incomplete')
    return {'protocol':protocol['id'], 'training_records':len(audit),
            'evaluation_records':len(rows), 'dataset_split_files':50,
            'audit_trajectories':data_audit['unique_trajectories'],
            'primary':analysis['by_split']['test']['draw_mean_rmse_position']}


def check_graph(root: Path) -> dict:
    protocol, analysis = load(root/'FROZEN_PROTOCOL.json'), load(root/'ANALYSIS.json')
    draws, splits = protocol['draw_seeds'], ('test','ood_parameters','ood_size','ood_topology')
    models, seeds = ('M0','M2','M4'), protocol['pilot_protocol']['optimizer_seeds']
    all_rows = {}
    max_solver = 0.0
    for draw in draws:
        droot = root/'draws'/str(draw)
        draw_protocol = load(droot/'FROZEN_PROTOCOL.json')
        if draw_protocol != {**protocol['pilot_protocol'],'seed':draw}:
            raise ValueError(f'graph draw protocol mismatch {draw}')
        audit, rows, data_audit = (load(droot/name) for name in
                                  ('TRAINING_AUDIT.json','ALL_RESULTS.json','DATA_AUDIT.json'))
        if len(audit) != 6 or len(rows) != 24 or data_audit['trajectories'] != 128 or len(data_audit['cross_solver_checks']) != 12:
            raise ValueError(f'graph draw incomplete {draw}')
        for rec in audit:
            path=droot/'results'/'R2'/rec['model']/f'seed_{rec["seed"]}'/'model.pt'
            if sha(path) != rec['checkpoint_sha256']:
                raise ValueError(f'bad graph checkpoint hash {draw}/{rec}')
        matrix={(r['model'],r['seed'],r['split']) for r in rows}
        if matrix != {(m,s,sp) for m in models for s in seeds for sp in splits}:
            raise ValueError(f'graph matrix missing or duplicate {draw}')
        if len(matrix) != len(rows):
            raise ValueError('graph duplicate evaluation records')
        dm=load(droot/'data'/'manifest.json')
        for split,info in dm['splits'].items():
            if sha(droot/'data'/f'R2_{split}.npz') != info['file_sha256']:
                raise ValueError(f'graph dataset hash mismatch {draw}/{split}')
        for r in rows:
            per = r['per_trajectory_position_rmse_50']
            assert_close(math.sqrt(sum(x*x for x in per)/len(per)), r['position_rmse_50'],
                         f'graph raw metric {draw}/{r["model"]}/{r["split"]}', tolerance=1e-6)
        max_solver = max(max_solver,data_audit['max_cross_solver_abs_error'])
        all_rows[draw]=rows
    for split,published in analysis['by_condition'].items():
        means={m:[sum(r['position_rmse_50'] for r in all_rows[d] if
                      r['model']==m and r['split']==split)/len(seeds) for d in draws]
               for m in models}
        for model in models:
            assert_close(sum(means[model])/len(draws),published['draw_mean_by_model'][model],
                         f'graph aggregate {split}/{model}')
        deltas=[a-b for a,b in zip(means['M2'],means['M0'])]
        for actual,claimed in zip(deltas,published['M2_minus_M0_per_draw']):
            assert_close(actual,claimed,'graph paired difference')
        assert_close(paired_p(deltas),published['paired_exact_two_sided_signflip_p'],'graph p')
        if sum(d<0 for d in deltas) != published['M2_wins_vs_M0']:
            raise ValueError('graph win count mismatch')
    return {'protocol':protocol['id'],'training_records':len(draws)*6,
            'evaluation_records':len(draws)*24,'dataset_split_files':len(draws)*6,
            'audit_trajectories':len(draws)*128,'cross_solver_checks':len(draws)*12,
            'max_cross_solver_abs_error':max_solver,
            'primary':analysis['by_condition']['test']['draw_mean_by_model']}


def build(project: Path, out: Path) -> dict:
    project=Path(project).resolve();out=Path(out).resolve()
    sources={'duffing14':project/'external_bench'/'thesis_duffing_replication14',
             'graph15':project/'external_bench'/'graph_replication15'}
    checks={'duffing14':check_duffing(sources['duffing14']),
            'graph15':check_graph(sources['graph15'])}
    prediction_root=project/'evidence_release'/'phase14_predictions_v1'
    if (prediction_root/'PREDICTION_EXPORT_MANIFEST.json').exists():
        from .duffing_predictions import verify as verify_predictions
        checks['duffing_predictions']=verify_predictions(sources['duffing14'],prediction_root)
        sources['duffing_predictions']=prediction_root
    artifacts=[]
    for label,root in sources.items():
        for path in sorted(p for p in root.rglob('*') if p.is_file()):
            artifacts.append({'experiment':label,'path':str(path.relative_to(project)),
                              'bytes':path.stat().st_size,'sha256':sha(path),
                              'role':('checkpoint' if path.suffix=='.pt' else
                                      'dataset' if path.suffix=='.npz' else 'record')})
    report={'schema_version':'1.0','status':'verified','source_scope':'local synthetic experiments only',
            'checks':checks,'artifact_count':len(artifacts),'artifacts':artifacts,
            'limitations':['Does not verify official external or physical data.',
                           'Recomputes aggregates and hashes; does not rerun model training.']}
    out.mkdir(parents=True,exist_ok=True)
    dest=out/'RESEARCH_EVIDENCE_MANIFEST.json'
    if dest.exists() and load(dest) != report:
        raise ValueError('existing release manifest differs; create a new release directory')
    if not dest.exists():dest.write_text(json.dumps(report,indent=2,sort_keys=True))
    return report


def verify(project: Path, manifest: Path) -> dict:
    project=Path(project).resolve();release=load(Path(manifest))
    for item in release['artifacts']:
        path=project/item['path']
        if not path.is_file() or sha(path)!=item['sha256'] or path.stat().st_size!=item['bytes']:
            raise ValueError(f'artifact changed or missing: {path}')
    if check_duffing(project/'external_bench'/'thesis_duffing_replication14') != release['checks']['duffing14']:
        raise ValueError('Duffing evidence no longer matches')
    if check_graph(project/'external_bench'/'graph_replication15') != release['checks']['graph15']:
        raise ValueError('graph evidence no longer matches')
    if 'duffing_predictions' in release['checks']:
        from .duffing_predictions import verify as verify_predictions
        checked=verify_predictions(project/'external_bench'/'thesis_duffing_replication14',
                                   project/'evidence_release'/'phase14_predictions_v1')
        if checked!=release['checks']['duffing_predictions']:
            raise ValueError('Duffing prediction exports no longer match')
    return {'status':'verified','artifacts':len(release['artifacts'])}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,default=Path('.'))
    parser.add_argument('--out',type=Path,default=Path('evidence_release/phase14_15_v1'))
    parser.add_argument('--verify',type=Path)
    args=parser.parse_args()
    result=verify(args.project,args.verify) if args.verify else build(args.project,args.out)
    print(json.dumps({'status':result['status'], 'artifacts':result.get('artifact_count',result.get('artifacts')),
                      'checks':result.get('checks')},indent=2))

if __name__=='__main__':main()
