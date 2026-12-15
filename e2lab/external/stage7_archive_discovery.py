"""Fail-closed split discovery for the published Stuttgart 2025 ZIP.

This *proposes* an explicit mapping from filenames. It does not train, read
observations, or imply that an unverified archive came from Stuttgart.
The official source may use a different layout: a manifest must be inspected
and explicitly accepted before importing any data.
"""
from __future__ import annotations
import argparse, hashlib, json, re, zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

from .stuttgart_zip_import import checksum, EXPECTED_MD5

EXPECTED_COUNTS = {'train': 120, 'val': 20, 'test': 60}
EXPECTED_OOD_GROUPS = 10
EXPECTED_OOD_TRAJECTORIES_PER_GROUP = 50


def _safe_parts(name: str):
    if not name or name.startswith('/') or '\\' in name:
        raise ValueError(f'Unsafe ZIP member path {name!r}')
    p = PurePosixPath(name)
    if '..' in p.parts or '.' in p.parts:
        raise ValueError(f'Unsafe ZIP member path {name!r}')
    return p.parts


def is_apple_metadata(name: str) -> bool:
    """True for macOS ZIP artefacts (__MACOSX/ tree, ._ AppleDouble files, .DS_Store)."""
    parts = PurePosixPath(name).parts
    return bool(parts) and (parts[0] == '__MACOSX' or any(x.startswith('._') or x == '.DS_Store' for x in parts))


def _normsplit(token: str):
    t = token.lower().replace('-', '_')
    if t in ('train', 'training'):
        return 'train'
    if t in ('val', 'valid', 'validation'):
        return 'val'
    if t in ('test', 'testing'):
        return 'test'
    return None


def propose_mapping(archive: str | Path, *, allow_fixture=False, enforce_official_counts=True):
    archive = Path(archive)
    archive_md5 = checksum(archive)
    verified = archive_md5 == EXPECTED_MD5
    if not verified and not allow_fixture:
        raise ValueError('Archive checksum differs from official Stuttgart MD5. '
                         'Use allow_fixture=True only for labeled synthetic fixtures.')
    by_root = defaultdict(lambda: defaultdict(list))
    raw_count = 0
    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        if bad is not None:
            raise ValueError(f'Corrupt ZIP entry: {bad}')
        for item in z.infolist():
            parts = _safe_parts(item.filename)
            if item.is_dir() or not item.filename.lower().endswith('.csv'):
                continue
            if is_apple_metadata(item.filename):
                continue  # macOS resource-fork copies, not dataset files
            lower = [s.lower() for s in parts]
            if 'processed' not in lower:
                raw_count += 1
                continue
            ix = lower.index('processed')
            if ix + 2 >= len(parts):
                raise ValueError(f'Cannot classify processed CSV path: {item.filename}')
            split = _normsplit(parts[ix + 1])
            if split is None:
                raise ValueError(f'Unknown processed split in {item.filename}')
            prefix = '/'.join(parts[:ix]) or '(root)'
            by_root[prefix][split].append(item.filename)
    primary = [p for p, groups in by_root.items() if all(groups.get(s) for s in ('train', 'val', 'test'))]
    if len(primary) != 1:
        raise ValueError(f'Expected exactly one ID train/val/test root; discovered {len(primary)}: {primary}')
    primary_root = primary[0]
    groups = by_root[primary_root]
    other = {p: d for p, d in by_root.items() if p != primary_root}
    if not other:
        raise ValueError('No separate out-of-distribution roots discovered')
    if any(d.get('train') or d.get('val') or not d.get('test') for d in other.values()):
        raise ValueError('Ambiguous OOD roots: expected test-only processed CSV groups')
    ood_groups = {}
    labels = {}
    for idx, (root, group) in enumerate(sorted(other.items()), start=1):
        key = f'group_{idx:02d}'
        ood_groups[key] = sorted(group['test'])
        labels[key] = root
    result = {s: sorted(groups[s]) for s in ('train', 'val', 'test')}
    result['ood_groups'] = ood_groups
    totals = {s: len(result[s]) for s in ('train', 'val', 'test')}
    counts = {key: len(v) for key, v in ood_groups.items()}
    expected_ok = (totals == EXPECTED_COUNTS and len(ood_groups) == EXPECTED_OOD_GROUPS
                   and all(v == EXPECTED_OOD_TRAJECTORIES_PER_GROUP for v in counts.values()))
    if verified and enforce_official_counts and not expected_ok:
        raise ValueError(f'Official archive counts differ from publication: {totals} and OOD {counts}')
    result['_stage7_discovery'] = {'official_checksum_verified': verified, 'md5': archive_md5,
        'source_zip': str(archive), 'main_root': primary_root, 'ood_roots': labels,
        'counts': totals, 'ood_counts': counts, 'raw_csv_files_ignored': raw_count,
        'matches_published_counts': expected_ok,
        'status': 'PROPOSAL_ONLY_REVIEW_REQUIRED',
        'note': 'Review folder-to-split mapping before running import. Filenames alone do not prove data origin.'}
    return result


def save_plan(archive, output, *, allow_fixture=False):
    plan = propose_mapping(archive, allow_fixture=allow_fixture)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=2) + '\n')
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--allow-fixture', action='store_true')
    a = ap.parse_args()
    print(json.dumps(save_plan(a.zip, a.out, allow_fixture=a.allow_fixture)['_stage7_discovery'], indent=2))

if __name__ == '__main__':
    main()
