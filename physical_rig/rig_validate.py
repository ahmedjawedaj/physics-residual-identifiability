"""Validate a physical rig dataset against the D4 evidence rules.

Usage: python physical_rig/rig_validate.py DATASET_DIR [--json OUT]

DATASET_DIR holds manifest.json and the trial CSV files it lists. The validator
checks structure, calibration, noise, coverage and the freeze-before-record rule.
It cannot prove that data came from a physical apparatus. That needs a signed
human attestation, and the validator never reports D4 as met without one.
Exit code 0 means every structural check passed, 1 means at least one failed.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

MIN_USABLE = 100
MIN_HELDOUT = 30
MIN_SPRINGS, MIN_DISP, MIN_MASSES, MIN_REPEATS = 3, 3, 2, 5
MAX_DT_JITTER = 0.02
NOISE_RATIO_LIMIT = 2.0


def ts(s):
    return datetime.fromisoformat(str(s).replace("Z", "+00:00"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_trial(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    head = rows[0]
    cols = {h: [] for h in head}
    for r in rows[1:]:
        for h, v in zip(head, r):
            cols[h].append(float(v) if v != "" else float("nan"))
    return cols


def run(dataset):
    d = Path(dataset)
    checks = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    mpath = d / "manifest.json"
    if not mpath.exists():
        add("manifest present", False, str(mpath))
        return {"checks": checks, "structural_pass": False}
    m = json.loads(mpath.read_text())
    add("manifest present", True)

    for key in ("origin", "apparatus", "sensors", "calibration", "freeze", "sessions", "trials"):
        add("manifest field " + key, key in m)
    if not all(c["pass"] for c in checks):
        return {"checks": checks, "structural_pass": False}

    # sensors
    sensors = {s["name"]: s for s in m["sensors"]}
    need = ("name", "type", "model", "resolution", "sample_rate_hz", "declared_noise_std", "unit")
    add("sensor specs complete", all(all(k in s for k in need) for s in m["sensors"]) and len(sensors) > 0)

    # calibration before and after, each with a residual
    phases = Counter(c.get("phase") for c in m["calibration"])
    add("calibration before and after", phases["before"] >= 1 and phases["after"] >= 1, dict(phases))
    add("calibration records complete", all(all(k in c for k in ("scale_m_per_unit", "timestamp_offset_s", "residual_rms", "recorded_at", "file")) for c in m["calibration"]))
    for c in m["calibration"]:
        if "file" in c and not (d / c["file"]).exists():
            add("calibration file exists " + c.get("id", "?"), False, c["file"])
    sessions = {s["id"]: s for s in m["sessions"]}
    dev_times = [ts(s["recorded_at"]) for s in m["sessions"] if s["role"] == "dev"]
    held_times = [ts(s["recorded_at"]) for s in m["sessions"] if s["role"] == "heldout"]
    before_t = [ts(c["recorded_at"]) for c in m["calibration"] if c.get("phase") == "before"]
    after_t = [ts(c["recorded_at"]) for c in m["calibration"] if c.get("phase") == "after"]
    if before_t and after_t and (dev_times or held_times):
        all_t = dev_times + held_times
        add("calibration brackets the sessions", min(before_t) <= min(all_t) and max(after_t) >= max(all_t))

    # freeze rule
    fr = m["freeze"]
    add("freeze record has model hash and time", bool(fr.get("model_manifest_sha256")) and bool(fr.get("frozen_at")))
    if fr.get("frozen_at") and held_times:
        add("held-out sessions recorded after the freeze", min(held_times) > ts(fr["frozen_at"]), "frozen %s, first held-out %s" % (fr["frozen_at"], min(held_times).isoformat()))
    else:
        add("held-out sessions recorded after the freeze", False, "no held-out session or no frozen_at")

    # trials
    tr = m["trials"]
    ids = [t["id"] for t in tr]
    add("trial ids unique", len(ids) == len(set(ids)))
    add("every trial points at a known session", all(t["session"] in sessions for t in tr))
    usable = [t for t in tr if t.get("usable", True)]
    held = [t for t in usable if sessions.get(t["session"], {}).get("role") == "heldout"]
    add("usable trials >= %d" % MIN_USABLE, len(usable) >= MIN_USABLE, str(len(usable)))
    add("held-out usable trials >= %d" % MIN_HELDOUT, len(held) >= MIN_HELDOUT, str(len(held)))
    springs = {t["spring_config"] for t in usable}
    masses = {t["mass_config"] for t in usable}
    disps = {round(float(t["displacement_m"]), 6) for t in usable}
    add("spring configs >= %d" % MIN_SPRINGS, len(springs) >= MIN_SPRINGS, str(len(springs)))
    add("displacement levels >= %d" % MIN_DISP, len(disps) >= MIN_DISP, str(len(disps)))
    add("mass configs >= %d" % MIN_MASSES, len(masses) >= MIN_MASSES, str(len(masses)))
    cell = Counter((t["spring_config"], round(float(t["displacement_m"]), 6), t["mass_config"]) for t in usable)
    thin = [k for k, v in cell.items() if v < MIN_REPEATS]
    add("every condition has >= %d usable repeats" % MIN_REPEATS, len(cell) > 0 and not thin, "thin cells: %d of %d" % (len(thin), len(cell)))

    # files, hashes, timing, noise
    bad_hash, bad_dt, bad_noise, missing = [], [], [], []
    noise_ratios = []
    declared = max((s["declared_noise_std"] for s in m["sensors"]), default=None)
    for t in tr:
        p = d / t["file"]
        if not p.exists():
            missing.append(t["id"])
            continue
        if sha256(p) != t["sha256"]:
            bad_hash.append(t["id"])
            continue
        c = read_trial(p)
        time = c["t"]
        dts = [b - a for a, b in zip(time, time[1:])]
        mean_dt = sum(dts) / len(dts)
        jitter = (max(dts) - min(dts)) / mean_dt
        if jitter > MAX_DT_JITTER or min(dts) <= 0:
            bad_dt.append(t["id"])
        i0, i1 = t.get("rest_segment", [0, 0])
        if i1 - i0 >= 20:
            pos = [k for k in c if k.startswith("x")]
            if pos:
                seg = c[pos[0]][i0:i1]
                mu = sum(seg) / len(seg)
                sd = (sum((v - mu) ** 2 for v in seg) / (len(seg) - 1)) ** 0.5
                if declared:
                    noise_ratios.append(sd / declared)
                    if not (1 / NOISE_RATIO_LIMIT <= sd / declared <= NOISE_RATIO_LIMIT):
                        bad_noise.append(t["id"])
    add("all trial files exist", not missing, str(missing[:5]))
    add("trial file hashes match manifest", not bad_hash, str(bad_hash[:5]))
    add("sampling interval steady (jitter <= %.0f%%)" % (100 * MAX_DT_JITTER), not bad_dt, str(bad_dt[:5]))
    add("measured rest noise within a factor of %g of declared" % NOISE_RATIO_LIMIT, bool(noise_ratios) and not bad_noise, "trials with a rest segment: %d, outliers: %s" % (len(noise_ratios), bad_noise[:5]))

    structural = all(c["pass"] for c in checks)
    att = m.get("attestation") or {}
    attested = all(att.get(k) for k in ("recorded_by", "date", "statement"))
    physical = m["origin"] == "physical"
    return {
        "dataset": str(d),
        "origin": m["origin"],
        "checks": checks,
        "structural_pass": structural,
        "physical_origin_declared": physical,
        "human_attestation_present": attested,
        "d4_evidence_complete": bool(structural and physical and attested),
        "note": "d4_evidence_complete means the evidence package is complete. The gate still needs the zero-shot evaluation and an independent look at the apparatus.",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--json")
    a = ap.parse_args()
    r = run(a.dataset)
    for c in r["checks"]:
        print(("PASS " if c["pass"] else "FAIL ") + c["check"] + ("  [" + str(c["detail"]) + "]" if c["detail"] != "" else ""))
    print("structural_pass=%s origin=%s d4_evidence_complete=%s" % (r["structural_pass"], r.get("origin"), r.get("d4_evidence_complete")))
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1) + "\n")
    sys.exit(0 if r["structural_pass"] else 1)


if __name__ == "__main__":
    main()
