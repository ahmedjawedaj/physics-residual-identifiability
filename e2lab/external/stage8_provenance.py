"""Stage 8: bind fitted checkpoints to the exact reviewed imported data revision.

This prevents *accidental* train/evaluation dataset mixing and checkpoint swapping.
The fingerprints are not a cryptographic attestation of third-party authorship:
original archive authenticity still requires the published checksum at import.
No test/OOD target array is opened by these checks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import torch
from .stage7_data_integrity import verify_prepared_data

VARIANTS = ('physics', 'neural', 'hybrid')
SCHEMA = 'ai651-e2-stage8-checkpoint-binding-v1'


def sha256_file(path):
    dig = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            dig.update(chunk)
    return dig.hexdigest()


def dataset_binding(provenance):
    splits = provenance['splits']
    for key in ('train', 'val', 'test'):
        if key not in splits or 'sha256' not in splits[key]:
            raise ValueError('Dataset provenance lacks required split hash: '+key)
    # Record only metadata and imported-file digests. Never inspect held-out arrays.
    fields = {
        'schema': SCHEMA,
        'origin': provenance['origin'],
        'archive_md5': provenance['md5'],
        'official_archive_verified': bool(provenance['official_archive_verified']),
        'split_metadata': {name: {
            'sha256': entry['sha256'],
            'trajectories': int(entry['trajectories']),
            'samples': int(entry['samples']),
            'dt': float(entry['dt']),
        } for name, entry in sorted(splits.items())},
    }
    fields['registry_digest'] = hashlib.sha256(
        json.dumps(fields, sort_keys=True, separators=(',', ':')).encode('utf-8')
    ).hexdigest()
    return fields


def verify_checkpoint_set(data_root, run_dir, *, allow_fixture=False, allow_legacy=False,source_zip=None):
    """Validate data, complete training manifest and checkpoint hashes before evaluation.

    Returns loaded checkpoint objects keyed by variant. Historical pre-Stage-8
    checkpoints require an explicit legacy opt-in and must not be claimed to be
    bound/provenance-audited.
    """
    data_root = Path(data_root)
    run_dir = Path(run_dir)
    provenance = verify_prepared_data(data_root, allow_fixture=allow_fixture,source_zip=source_zip)
    expected = dataset_binding(provenance)
    manifest_path = run_dir / 'training_only.json'
    if not manifest_path.exists():
        raise FileNotFoundError('Missing completed training manifest')
    manifest = json.loads(manifest_path.read_text())
    if isinstance(manifest, list):
        if not allow_legacy:
            raise ValueError('Legacy unbound checkpoints: explicit allow_legacy required')
        if provenance['official_archive_verified']:
            raise ValueError('Legacy unbound checkpoints cannot support a VERIFIED OFFICIAL claim')
        # Historical project analyses remain readable, but not validated by Stage 8.
        checkpoints = {}
        for name in VARIANTS:
            ck = torch.load(run_dir / f'{name}.pt', map_location='cpu', weights_only=True)
            if ck['variant'] != name:
                raise ValueError(f'Legacy checkpoint variant mismatch: {name}')
            checkpoints[name] = ck
        return provenance, checkpoints, {'legacy_unbound': True}
    if manifest.get('schema') != SCHEMA:
        raise ValueError('Unsupported or missing Stage 8 manifest schema')
    if manifest.get('dataset_binding') != expected:
        raise ValueError('Checkpoint training dataset mismatch (source/splits/fingerprints)')
    rows = manifest.get('models', [])
    by_name = {r.get('variant'): r for r in rows}
    if len(rows) != len(VARIANTS) or set(by_name) != set(VARIANTS):
        raise ValueError('Incomplete or duplicated training models in manifest')
    seeds = {int(r['seed']) for r in rows}
    if len(seeds) != 1 or seeds != {int(manifest['seed'])}:
        raise ValueError('Inconsistent model training seeds in manifest')
    checkpoints = {}
    for name in VARIANTS:
        row = by_name[name]
        file = run_dir / f'{name}.pt'
        if sha256_file(file) != row['checkpoint_sha256']:
            raise ValueError('Saved checkpoint file checksum mismatch: ' + name)
        ck = torch.load(file, map_location='cpu', weights_only=True)
        if ck.get('variant') != name or ck.get('dataset_binding') != expected:
            raise ValueError('Checkpoint embedded dataset/variant identity mismatch: ' + name)
        if int(ck.get('seed', -1)) != int(manifest['seed']):
            raise ValueError('Checkpoint seed mismatch: ' + name)
        if abs(float(ck['dt'])-expected['split_metadata']['train']['dt']) > 1e-7:
            raise ValueError('Checkpoint timestep mismatch: ' + name)
        if not isinstance(ck.get('weights'), dict) or not ck['weights']:
            raise ValueError('Checkpoint lacks model weights: ' + name)
        checkpoints[name] = ck
    return provenance, checkpoints, {'legacy_unbound': False, 'registry_digest': expected['registry_digest']}
