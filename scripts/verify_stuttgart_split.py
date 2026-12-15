"""Independent check of the Stuttgart split mapping.

Reads only the official ZIP and the project's split_plan.json. Compares the plan
with the dataset authors' own split_filenames in each processed/config.json,
with the ZIP folder contents, and checks that no processed file is duplicated
across splits. It does not use any other project code.

Usage: python scripts/verify_stuttgart_split.py [ZIP] [SPLIT_PLAN] [OUT_JSON]
"""
import collections
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
DEF = HERE / "external_sources" / "stuttgart_official"
zip_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEF / "Coupled mass-spring-damper system.zip"
plan_path = Path(sys.argv[2]) if len(sys.argv) > 2 else DEF / "split_plan.json"
out_path = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / "docs" / "STUTTGART_SPLIT_VERIFICATION.json"

ROOT = "Coupled mass-spring-damper system/"
ID = ROOT + "in-distribution/coupled-msd_u-15_K-200_T-1500/"

z = zipfile.ZipFile(zip_path)
plan = json.loads(plan_path.read_text())


def real(n):
    leaf = n.split("/")[-1]
    return not n.endswith("/") and "__MACOSX" not in n and not leaf.startswith("._")


files = [n for n in z.namelist() if real(n)]
processed = [n for n in files if "/processed/" in n and n.endswith(".csv")]
folder = lambda n: "/".join(n.split("/")[:-1])
by_folder = collections.defaultdict(set)
for n in processed:
    by_folder[folder(n)].add(n)

def _hashes(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            md5.update(b); sha.update(b)
    return md5.hexdigest(), sha.hexdigest()


_zmd5, _zsha = _hashes(zip_path)
result = {"zip": zip_path.name, "zip_bytes": zip_path.stat().st_size, "zip_md5": _zmd5, "zip_sha256": _zsha,
          "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(), "checks": {}}
ok = True

# in-distribution
cfg = json.loads(z.read(ID + "processed/config.json"))
authors = cfg["split_filenames"]
for key, sub in (("train", "train"), ("val", "validation"), ("test", "test")):
    plan_names = {p.split("/")[-1] for p in plan[key]}
    auth_names = set(authors[sub])
    zip_paths = by_folder[ID + "processed/" + sub]
    row = {
        "plan": len(plan_names),
        "authors_config": len(auth_names),
        "zip_folder": len(zip_paths),
        "plan_equals_authors": plan_names == auth_names,
        "plan_equals_zip_folder": set(plan[key]) == zip_paths,
    }
    ok &= row["plan_equals_authors"] and row["plan_equals_zip_folder"]
    result["checks"]["id_" + key] = row

ids = {k: {int(re.match(r"(\d+)_", p.split("/")[-1]).group(1)) for p in plan[k]} for k in ("train", "val", "test")}
result["checks"]["id_disjoint"] = not (ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"])
result["checks"]["id_union_size"] = len(ids["train"] | ids["val"] | ids["test"])
ok &= result["checks"]["id_disjoint"] and result["checks"]["id_union_size"] == 200

# out of distribution: group number follows the input amplitude in the folder name
amp = lambda f: int(re.search(r"_u-(\d+)_", f).group(1))
ood_dirs = sorted({n.split("/processed/")[0] for n in files if "/out-of-distribution/" in n and n.endswith("/processed/config.json")}, key=lambda n: (amp(n), n))
result["id_u_max"] = json.loads(z.read(ID + "raw/config.json"))["input_generator"]["u_max"]
groups = {}
# the plan must name exactly the groups found in the ZIP, and there must be some (a layout change must fail, not pass vacuously)
ok &= len(ood_dirs) > 0 and set(plan["ood_groups"]) == {"group_%02d" % i for i in range(1, len(ood_dirs) + 1)}
result["checks"]["ood_group_count"] = {"zip": len(ood_dirs), "plan": len(plan["ood_groups"])}
for i, d in enumerate(ood_dirs, 1):
    g = "group_%02d" % i
    if g not in plan["ood_groups"]:
        continue
    c = json.loads(z.read(d + "/processed/config.json"))
    auth_names = set(c["split"]["split_filenames"]["test"])
    plan_names = {p.split("/")[-1] for p in plan["ood_groups"][g]}
    zip_paths = by_folder[d + "/processed/test"]
    row = {
        "folder": d.split("/")[-1],
        "u_max": c["input_generator"]["u_max"],
        "plan": len(plan_names),
        "authors_config": len(auth_names),
        "zip_folder": len(zip_paths),
        "plan_equals_authors": plan_names == auth_names,
        "plan_equals_zip_folder": set(plan["ood_groups"][g]) == zip_paths,
        "same_input_range_as_in_distribution": c["input_generator"]["u_max"] == result["id_u_max"],
    }
    ok &= row["plan_equals_authors"] and row["plan_equals_zip_folder"]
    groups[g] = row
result["checks"]["ood"] = groups

# content duplicates across all processed files
seen = collections.defaultdict(list)
for n in processed:
    seen[hashlib.sha256(z.read(n)).hexdigest()].append(n)
cross = [v for v in seen.values() if len({folder(x) for x in v}) > 1]
result["checks"]["processed_csv_files"] = len(processed)
result["checks"]["cross_split_duplicate_content"] = len(cross)
ok &= len(cross) == 0
result["all_checks_pass"] = bool(ok)
result["note"] = "same_input_range_as_in_distribution is informational and not gated. The ID path and the 200 trajectory total are specific to DaRUS-4768."

out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps({k: result[k] for k in ("all_checks_pass", "zip_bytes")}))
print("wrote", out_path)
sys.exit(0 if ok else 1)
