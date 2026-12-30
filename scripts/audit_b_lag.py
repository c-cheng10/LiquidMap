"""Audit B item 6: retrain the EVIMO2 patch classifier (phase1_now recipe) with the gyro lag fixed on imo_ll.

Audit A (section 10) found the IMU lag is 0 ms on imo_ll, not the -25 ms (IMU_DT) used everywhere. This rebuilds the
phase1_v2 patch cache for the imo_ll sequences with lag 0 (imo sequences keep -25 ms, which is right for them) under
D:/datasets/liquidmap_cache/audit_b/phase1_v2_lag0/, retrains phase1_now's CfC/GRU (drop 0, same seeds), and compares
with phase1_now's saved runs (old lag). Only drop 0 is scored. Rows (patches, labels) do not depend on the gyro, so the
"moving now" labels line up; asserted.

    PYTHONPATH=src .venv/Scripts/python scripts/audit_b_lag.py build
    PYTHONPATH=src .venv/Scripts/python scripts/audit_b_lag.py train cfc 0
    PYTHONPATH=src .venv/Scripts/python scripts/audit_b_lag.py report
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from liquidmap import phase1_data_v2 as d2  # noqa: E402

LAG0 = Path("D:/datasets/liquidmap_cache/audit_b/phase1_v2_lag0")
OUT = Path("results/audit_b/lag0")
_cache_file = d2.cache_file


def cache_file(rel, rate):
    return LAG0 / _cache_file(rel, rate).name if rel.startswith("imo_ll/") else _cache_file(rel, rate)


d2.cache_file = cache_file
_build = d2.build


def build_lag0(rel, rate, seed=0):
    old = d2.IMU_DT
    d2.IMU_DT = 0.0 if rel.startswith("imo_ll/") else old
    try:
        return _build(rel, rate, seed)
    finally:
        d2.IMU_DT = old


d2.build = build_lag0
import phase1_now as pn  # noqa: E402
import phase1_lowfpr as lf  # noqa: E402

pn.TAGS, pn.DROP_RATES, lf.TAGS, lf.DROP_RATES = ["00"], (0.0,), ["00"], (0.0,)
pn.OUT = OUT
IMO_LL = [r for r in d2.MOVING_TRAIN + d2.MOVING_EVAL if r.startswith("imo_ll/")]


def build():
    for r in IMO_LL:
        z = d2.load(r, 0.0)
        old = np.load(_cache_file(r, 0.0))
        assert (z["label"] == old["label"]).all() and (z["window"] == old["window"]).all() and (z["patch"] == old["patch"]).all()
        print(r, "rows", len(z["label"]), "max |feature change|", float(np.abs(z["x"].astype(np.float32) - old["x"].astype(np.float32)).max()),
              "ctx change", float(np.abs(z["ctx"] - old["ctx"]).max()), flush=True)


def report():
    """Old lag (phase1_now's saved runs) vs lag 0, same recipe and seeds, drop 0; moving-eval pooled and per sequence."""
    ev, keep = pn.eval_now()
    val, vkeep = pn.val_now()
    out = {}
    for lab, runs_dir in (("old_lag", Path("results/phase1_now/runs")), ("lag0", OUT / "runs")):
        for arm in ("cfc", "gru"):
            seeds = [s for s in range(5) if (runs_dir / f"{arm}_s{s}.npz").exists()]
            if not seeds:
                continue
            per = {"all": [], **{n: [] for n in ev["00"]}}
            for s in seeds:
                r = dict(np.load(runs_dir / f"{arm}_s{s}.npz"))
                sc = {n: r[f"score/00/{n}"] for n in ev["00"]}
                per["all"].append(pn.now_metrics(sc, ev["00"], keep, r["val_score"], val, vkeep))
                for n in ev["00"]:
                    per[n].append(pn.now_metrics({n: sc[n]}, {n: ev["00"][n]}, keep, r["val_score"], val, vkeep))
            out[f"{lab}|{arm}"] = {k: {m: [p[m] for p in v] for m in ("within_window_auc", "roc_pooled_2", "val_pooled_2", "val_pooled_2_fpr")}
                                   for k, v in per.items()} | {"seeds": seeds}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lag0.json").write_text(json.dumps(out, indent=1))
    from scipy.stats import ttest_ind
    L = ["| arm | subset | metric | old lag (-25 ms) | lag 0 on imo_ll | diff | Welch p |", "|---|---|---|---|---|---|---|"]
    for arm in ("cfc", "gru"):
        a, b = out.get(f"old_lag|{arm}"), out.get(f"lag0|{arm}")
        if not (a and b):
            continue
        for sub in a:
            if sub == "seeds":
                continue
            for m in ("within_window_auc", "roc_pooled_2", "val_pooled_2", "val_pooled_2_fpr"):
                x, y = np.array(a[sub][m]), np.array(b[sub][m])
                p = ttest_ind(y, x, equal_var=False).pvalue if len(x) > 1 and len(y) > 1 else np.nan
                L.append(f"| {arm} | {sub} | {m} | {x.mean():.3f} ± {x.std():.3f} | {y.mean():.3f} ± {y.std():.3f} | {y.mean() - x.mean():+.3f} | {p:.2f} |")
    (OUT / "lag0.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    elif sys.argv[1] == "train":
        pn.train(sys.argv[2], int(sys.argv[3]), False)
    else:
        report()
