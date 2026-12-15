"""Integrity and duplicate audit of the independent Phase 14 synthetic draws."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .duffing import Settings, sha
from .phase14_replication import PROTOCOL, write_new

SPLITS = ("train", "val", "test", "ood_excitation", "ood_parameters")


def audit(root: Path) -> dict:
    root = Path(root)
    protocol = json.loads((root / "FROZEN_PROTOCOL.json").read_text())
    if protocol != PROTOCOL:
        raise ValueError("protocol mismatch")
    expected = Settings()
    counts = {"train": expected.train_n, "val": expected.val_n,
              "test": expected.test_n, "ood_excitation": expected.ood_n,
              "ood_parameters": expected.ood_n}
    fingerprints = set()
    rows = []
    for draw in PROTOCOL["draws"]:
        data = root / "datasets" / str(draw)
        manifest = json.loads((data / "manifest.json").read_text())
        if manifest["config"]["seed"] != draw:
            raise ValueError("dataset seed mismatch")
        if manifest["config"]["settings"] != expected.__dict__:
            raise ValueError("dataset settings mismatch")
        for split in SPLITS:
            path = data / f"{split}.npz"
            if sha(path) != manifest["files"][path.name]:
                raise ValueError(f"dataset hash mismatch: {path}")
            with np.load(path, allow_pickle=False) as z:
                observed, reference, force = z["observed"], z["reference"], z["u"]
                if observed.shape != (counts[split], expected.steps, 2):
                    raise ValueError(f"observed shape mismatch: {path}")
                if reference.shape != observed.shape or force.shape != observed.shape[:2]:
                    raise ValueError(f"target/control shape mismatch: {path}")
                if not all(np.isfinite(x).all() for x in (observed, reference, force)):
                    raise ValueError(f"nonfinite values: {path}")
                for i in range(len(force)):
                    # Exact duplicate source trajectories, including initial state and controls.
                    fingerprint = hashlib.sha256(reference[i].tobytes() + force[i].tobytes()).hexdigest()
                    if fingerprint in fingerprints:
                        raise ValueError(f"duplicate trajectory: {draw}/{split}/{i}")
                    fingerprints.add(fingerprint)
                rows.append({"draw": draw, "split": split, "count": len(force),
                             "sha256": manifest["files"][path.name],
                             "observed_min": float(observed.min()),
                             "observed_max": float(observed.max()),
                             "force_abs_max": float(np.abs(force).max())})
    report = {"protocol": PROTOCOL["id"], "draws": len(PROTOCOL["draws"]),
              "unique_trajectories": len(fingerprints), "duplicate_trajectories": 0,
              "verified_split_files": len(rows), "splits": rows,
              "scope": "Exact duplicate and integrity audit; does not establish statistical independence of physical mechanisms."}
    write_new(root / "DATA_AUDIT.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = audit(a.out)
    print(f"Verified {result['unique_trajectories']} trajectories across {result['verified_split_files']} files")
