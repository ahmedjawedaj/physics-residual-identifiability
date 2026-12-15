"""Summary of the data-draw replication (TA_DRAWS_V1). Writes results/ta_draws_sweep/DRAWS_ANALYSIS.json and .sha256. Exploratory."""
import glob, hashlib, json, sys
from pathlib import Path
from scipy.stats import beta

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
SPL = ["test", "ood_energy", "ood_size", "ood_topology"]
WRONG = 0.10
proto = json.loads((root / "results/ta_draws_sweep/PROTOCOL.json").read_text())
P = proto["protocol"]
runs = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(root / "results/ta_draws_sweep/runs/*.json")))]


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return [float(lo), float(hi)]


out = {"protocol_sha256": proto["sha256"], "dataset_seeds": P["dataset_seeds"], "original_dataset_seed": P["original_dataset_seed"],
       "definitions": {"wrong": "stiffness error above %s" % WRONG, "interval": "Clopper-Pearson 95%, optimistic because models in a draw share data"}, "conditions": {}}
for cond, cfg in P["conditions"].items():
    out["conditions"][cond] = {"setup": {k: cfg[k] for k in ("hidden", "iterations", "n_train", "optimizer_seeds")}}
    for reg in P["regimes"]:
        per_draw, tot, wrong, beat, picks = {}, 0, 0, 0, {}
        for d in P["dataset_seeds"]:
            w = 0
            for s in cfg["optimizer_seeds"]:
                rr = [r for r in runs if r["draw"] == d and r["condition"] == cond and r["regime"] == reg and r["seed"] == s]
                m0 = [r for r in rr if r["variant"] == "M0"][0]
                c = [r for r in rr if r["variant"] == "M4"]
                assert len(c) == 5, (d, cond, reg, s)
                b = min(c, key=lambda r: r["validation_mse"])
                e = abs(b["fitted_k"] - 1.0)
                picks[str(b["lambda"])] = picks.get(str(b["lambda"]), 0) + 1
                w += e > WRONG
                tot += 1
                beat += all(b["splits"][sp]["q_rmse_50"] < m0["splits"][sp]["q_rmse_50"] for sp in SPL)
            per_draw[str(d)] = w
            wrong += w
        out["conditions"][cond][reg] = {"selected_models": tot, "wrong": wrong, "wrong_interval_95": cp(wrong, tot), "wrong_per_draw": per_draw,
                                         "draws_with_all_selected_wrong": sum(v == len(cfg["optimizer_seeds"]) for v in per_draw.values()),
                                         "beats_m0_all_splits": beat, "selected_by_validation_counts": picks}
text = json.dumps(out, indent=1, sort_keys=True)
dest = root / "results/ta_draws_sweep/DRAWS_ANALYSIS.json"
dest.write_text(text)
dest.with_suffix(".sha256").write_text(hashlib.sha256(text.encode()).hexdigest() + "  DRAWS_ANALYSIS.json\n")
for c in out["conditions"]:
    for r in P["regimes"]:
        x = out["conditions"][c][r]
        print(c, r, f"wrong {x['wrong']}/{x['selected_models']}", [round(v, 2) for v in x["wrong_interval_95"]], "per draw", x["wrong_per_draw"], "beats M0", x["beats_m0_all_splits"], "picks", x["selected_by_validation_counts"])
