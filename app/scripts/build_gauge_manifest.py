#!/usr/bin/env python3
"""Write the manifest of Phase 22 gauge models that PhyScope may run live (M2, M4 and the gauge-fixed M5).

Nothing is trained or changed here. The script selects saved Phase 22 models with a fixed rule, follows every hash
back to what was recorded when the file was made, and refuses to write if any link is broken:

    model.pt      equals model_sha256 in done.json (written at training time)
    fitted k      agrees in done.json, eval.json and the weights
    residual      the linear slope recomputed from the weights equals eval.json, so M5 is loaded as M5 and not as M2
    data files    equal data_files_sha256.json, whose own hash is pinned in the frozen Phase 22 protocol
    R1 and R2     equal the hash-checked gauge lab table wherever that table has the same model

The output has no timestamp, so running it twice gives the same bytes and --check can compare them.

    python app/scripts/build_gauge_manifest.py            write runs/phase22/APP_MODELS.json and .sha256
    python app/scripts/build_gauge_manifest.py --check    rebuild in memory and compare with the stored files
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from e2lab import phase22_gauge as pg  # noqa: E402

OUT = ROOT / "runs" / "phase22" / "APP_MODELS.json"
REGIMES = ("R0", "R1", "R2", "R3")
SETTINGS = {"base": {"methods": ("M2", "M4", "M5"), "k_lr_mult": 1.0},
            "tuned": {"methods": ("M2", "M5"), "k_lr_mult": 10.0}}
SEED = 11
K_INIT = 0.7
SPLITS = ("val", "test", "ood_energy", "ood_size", "ood_topology")


class ManifestError(RuntimeError):
    pass


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def need(ok: bool, message: str) -> None:
    if not ok:
        raise ManifestError(message)


def model_id(regime: str, method: str, draw: int, setting: str) -> str:
    return f"{regime}-{method}-d{draw}" + ("" if setting == "base" else "-k10")


def build_datasets(root: Path, protocol: dict) -> dict:
    out = {}
    for draw in pg.DRAWS:
        droot = pg.draw_root(root, draw)
        raw = (droot / "data_files_sha256.json").read_bytes()
        need(sha(raw) == protocol["phase21_data_pin"][str(draw)],
             f"draw {draw}: data hash list differs from the pin in the frozen Phase 22 protocol")
        listed, states = json.loads(raw), json.loads((droot / "data" / "manifest.json").read_text())["regimes"]
        rows = {}
        for regime in REGIMES:
            for split in SPLITS:
                name = f"{regime}_{split}.npz"
                data = (droot / "data" / name).read_bytes()
                need(sha(data) == listed[name], f"draw {draw}: {name} differs from its recorded hash")
                with np.load(io.BytesIO(data), allow_pickle=False) as z:
                    state = sha(z["states"].tobytes())
                need(state == states[regime][split]["state_sha256"], f"draw {draw}: {name} state array differs from the draw manifest")
                rows[f"{regime}_{split}"] = {"file_sha256": listed[name], "state_sha256": state}
        out[str(draw)] = {"path": (droot / "data").relative_to(root).as_posix(), "files": rows}
    return out


def build_model(root: Path, draw: int, regime: str, method: str, setting: str, lab: dict) -> dict:
    s = pg.spec(draw, regime, method, SEED, k_init=K_INIT, k_lr_mult=SETTINGS[setting]["k_lr_mult"])
    d, mid = pg.job_dir(root, s), model_id(regime, method, draw, setting)
    done, ev = json.loads((d / "done.json").read_text()), json.loads((d / "eval.json").read_text())
    data = (d / "model.pt").read_bytes()
    need(done["spec"] == s and ev["spec"] == s, f"{mid}: stored settings differ from the selection rule")
    need(sha(data) == done["model_sha256"], f"{mid}: model.pt differs from the hash written at training time")
    net = pg.load_model(d / "model.pt")
    need((method == "M5") == isinstance(net, pg.GaugeFixedDynamics), f"{mid}: loaded with the wrong model class")
    eff = pg.effective(net)
    need(abs(float(net.k.detach()) - ev["fitted_k"]) < 1e-6 and abs(done["fitted_k"] - ev["fitted_k"]) < 1e-6, f"{mid}: fitted k disagrees")
    need(abs(eff["residual_linear_slope"] - ev["effective"]["residual_linear_slope"]) < 1e-3, f"{mid}: residual slope disagrees")
    row = lab.get((setting, draw, regime, method))
    if row is not None:
        need(row["job"] == ev["job"] and abs(row["fitted_k"] - ev["fitted_k"]) < 1e-9, f"{mid}: gauge lab table disagrees")
    return {"id": mid, "regime": regime, "variant": method, "setting": setting, "draw": draw, "seed": SEED,
            "k_init": K_INIT, "n_train": s["n_train"], "iterations": s["hp"]["iterations"], "penalty": s["hp"]["penalty"],
            "k_lr_mult": SETTINGS[setting]["k_lr_mult"], "hidden": s["hp"]["hidden"], "job": ev["job"],
            "path": (d / "model.pt").relative_to(root).as_posix(), "sha256": done["model_sha256"],
            "fitted_k": ev["fitted_k"], "best_val_mse": done["best_validation"],
            "k_eff": ev["effective"]["k_eff"], "residual_slope": ev["effective"]["residual_linear_slope"],
            "test_position_rmse_50": ev["sets"]["test"]["pos_rmse"]["50"]}


def build(root: Path = ROOT) -> dict:
    p22 = root / "runs" / "phase22"
    raw_protocol = (p22 / "FROZEN_PROTOCOL.json").read_bytes()
    protocol = json.loads(raw_protocol)
    lab_raw = (p22 / "analysis" / "GAUGE_LAB.json").read_bytes()
    need(sha(lab_raw) == (p22 / "analysis" / "GAUGE_LAB.sha256").read_text().split()[0], "gauge lab table differs from its hash")
    lab = {(c["setting"], c["draw"], c["regime"], c["method"]): c for c in json.loads(lab_raw)["cases"] if abs(c["k_init"] - K_INIT) < 1e-9}
    models = [build_model(root, draw, regime, method, setting, lab)
              for setting, cfg in SETTINGS.items() for regime in REGIMES for method in cfg["methods"] for draw in pg.DRAWS]
    need(len({m["id"] for m in models}) == len(models) == 200, "expected 200 distinct models")
    need(len({m["iterations"] for m in models}) == 1, "training budgets differ inside the gauge lane")
    return {"id": "PHYSCOPE_GAUGE_MODELS_V1",
            "note": "Phase 22 models that PhyScope can run live. They are not part of the original 60 checkpoints. They use ten other data draws, "
                    "180 training iterations instead of 160, another loss scaling, and an M4 penalty of 0.01 instead of 0.1.",
            "selection_rule": "Every Phase 22 model with optimiser seed 11, starting k 0.7, 200 training trajectories and 180 iterations: M2, M4 "
                              "(penalty 0.01) and M5 at the base setting, M2 and M5 with the k learning rate times 10. All four regimes, all ten draws. "
                              "No model was chosen or left out because of its result.",
            "settings": {"base": "base optimiser, k learning rate x1", "tuned": "k learning rate x10, exploratory, chosen after the base results were seen"},
            "sources": {"phase22_protocol_sha256": sha(raw_protocol), "gauge_lab_sha256": sha(lab_raw)},
            "datasets": build_datasets(root, protocol), "models": models}


def encode(manifest: dict) -> bytes:
    return (json.dumps(manifest, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    try:
        manifest = build()
    except (ManifestError, OSError, KeyError) as exc:
        print(f"REFUSED: {exc!r}")
        return 1
    data, side = encode(manifest), OUT.with_suffix(".sha256")
    line = f"{sha(data)}  {OUT.name}\n"
    if a.check:
        same = OUT.is_file() and side.is_file() and OUT.read_bytes() == data and side.read_text() == line
        print(f"{len(manifest['models'])} models rebuilt. Stored manifest {'matches' if same else 'DIFFERS'}.")
        return 0 if same else 1
    OUT.write_bytes(data)
    side.write_text(line)
    print(f"wrote {OUT.relative_to(ROOT)} with {len(manifest['models'])} models, sha256 {sha(data)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
