"""Audit batch A tasks (called through scripts/audit_a.py <task> [args]). Results -> results/audit_a/*.json."""

import itertools
import json
from pathlib import Path

import numpy as np

from audit_a import CACHE, OUT, macro, run_split

OUT.mkdir(parents=True, exist_ok=True)

FIXED = [0.25, 0.5, 1, 2, 4]
KS, KWINS, HLS = [1, 2, 3, 4, 5], [0.1, 0.25, 0.5], [0.02, 0.1, 0.25]
OLD = (3, 0.25, 0.02)                     # A6's eval-picked k3
GT_PANEL = {"gt_clean": ("gt",), **{f"gt_fa{a:g}": ("pix", "gt", 0, a, 0) for a in (0.01, 0.02, 0.05, 0.1)},
            "gt_patch": ("patch", "gt", 1.0, 0.0, "iid", 0)}
NOW_PANEL = {"now_clean": ("now",), "now_fa0.02": ("pix", "now", 0, 0.02, 0), "now_fa0.05": ("pix", "now", 0, 0.05, 0),
             "now_patch": ("patch", "now", 1.0, 0.0, "iid", 0), "now_patch_r0.5_f0.02": ("patch", "now", 0.5, 0.02, "iid", 0)}
MAX_DROP = 0.02                            # user decision: static (unseen) recall may drop <= 2 pp from no decay
W_STATIC = 3.0                             # weighted variant: static loss weighted 3x ghosts


def vname(k, kw, hl):
    return f"k{k}_w{kw:g}_hl{hl:g}"


def base_grids():
    return {"none": {}, **{f"fixed_{h:g}s": {"kind": "fixed", "half_life": h} for h in FIXED}}


def k_grids(panel, ks=KS, kwins=KWINS, hls=HLS):
    g = {}
    for (k, kw, hl), (ln, spec) in itertools.product(itertools.product(ks, kwins, hls), panel.items()):
        g[f"{vname(k, kw, hl)}|{ln}"] = {"kind": "k", "k": k, "kwin": kw, "hl": hl, "label": spec}
    return g


def summarise(res, names):
    """Macro means + the three objectives per grid. Ghost removal = 1 - ghost_moved_ratio / none's."""
    out = {}
    g0 = macro(res, "none", "ghost_moved_ratio")
    r0 = macro(res, "none", "static_recall_unseen")
    for n in names:
        gr, gm = macro(res, n, "ghost_ratio"), macro(res, n, "ghost_moved_ratio")
        rec = macro(res, n, "static_recall_unseen")
        cur = macro(res, n, "cur")
        out[n] = {"ghost_ratio": gr, "ghost_moved_ratio": gm, "recall_unseen": rec,
                  "ghost_moved_per_mover": float(np.nanmean([r[n]["ghost_moved"] / max(r[n]["cur"], 1) for r in res.values()])),
                  "ghost_per_mover": float(np.nanmean([r[n]["ghost"] / max(r[n]["cur"], 1) for r in res.values()])),
                  "removal": 1 - gm / g0 if g0 > 0 else np.nan, "drop": r0 - rec,
                  "obj_equal": rec - gr, "obj_equal_moved": rec - gm, "obj_w3": W_STATIC * rec - gm, "cur": cur}
    return out


def pick(summ, variants, panel):
    """Conservative pick: max mean ghost removal over the panel, subject to recall drop <= MAX_DROP in every
    panel member. Also returns the 3x-weighted and the equal-weight picks (mean over panel)."""
    rows = {}
    for v in variants:
        ss = [summ[f"{v}|{ln}"] for ln in panel]
        rows[v] = {"removal": np.mean([s["removal"] for s in ss]), "max_drop": max(s["drop"] for s in ss),
                   "obj_w3": np.mean([s["obj_w3"] for s in ss]), "obj_equal": np.mean([s["obj_equal"] for s in ss]),
                   "obj_equal_moved": np.mean([s["obj_equal_moved"] for s in ss])}
    ok = [v for v in variants if rows[v]["max_drop"] <= MAX_DROP]
    cons = max(ok, key=lambda v: rows[v]["removal"]) if ok else None
    return {"conservative": cons, "w3": max(variants, key=lambda v: rows[v]["obj_w3"]),
            "equal": max(variants, key=lambda v: rows[v]["obj_equal"]), "rows": rows}


def fa_tolerance(summ, v, best, key="obj_equal"):
    """A6's criterion: pixel FA rate (GT labels) where the equal-weight score falls to the best fixed one."""
    fa = [0, 0.01, 0.02, 0.05, 0.1]
    ob = [summ[f"{v}|gt_clean" if a == 0 else f"{v}|gt_fa{a:g}"][key] for a in fa]
    if ob[0] <= best:
        return 0.0
    for (a0, o0), (a1, o1) in zip(zip(fa, ob), zip(fa[1:], ob[1:])):
        if o1 <= best:
            return a0 + (a1 - a0) * (o0 - best) / (o0 - o1)
    return float("inf")


# ---------------------------------------------------------------- task 2: k re-pick on train
def ksweep(dataset="evimo", split="train"):
    panel = GT_PANEL | NOW_PANEL if dataset == "evimo" else NOW_PANEL_SIM
    hls = HLS
    kwins = KWINS if dataset == "evimo" else [0.25]   # kwin is inert at 30 Hz on EVIMO2 train; saves sim memory
    grids = base_grids() | k_grids(panel, kwins=kwins, hls=hls)
    workers = 3 if dataset == "evimo" else 1
    res = run_split(dataset, split, grids, workers=workers, tag=f"ksweep_{dataset}_{split}")
    summ = summarise(res, list(grids))
    variants = [vname(k, kw, hl) for k in KS for kw in kwins for hl in hls]
    best_fixed = max((n for n in base_grids()), key=lambda n: summ[n]["obj_equal"])
    out = {"dataset": dataset, "split": split, "summary": summ, "best_fixed": best_fixed,
           "pick_now": pick(summ, variants, [p for p in panel if p.startswith("now")])}
    if dataset == "evimo":
        tol = {v: fa_tolerance(summ, v, summ[best_fixed]["obj_equal"]) for v in variants}
        out["fa_tolerance"] = tol
        out["pick_old_criterion"] = max(variants, key=lambda v: (tol[v], summ[f"{v}|gt_clean"]["obj_equal"]))
        out["pick_gt"] = pick(summ, variants, [p for p in panel if p.startswith("gt")])
    (OUT / f"ksweep_{dataset}_{split}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("summary",)}, default=float)[:3000])


NOW_PANEL_SIM = {"now_clean": ("now",), "now_fa0.05": ("pix", "now", 0, 0.05, 0), "now_patch": ("patch", "now", 1.0, 0.0, "iid", 0),
                 "now_patch_r0.5_f0.02": ("patch", "now", 0.5, 0.02, "iid", 0)}


# ---------------------------------------------------------------- classifier patch outputs for the map
EVIMO_VAL = "D:/datasets/evimo2/npz/left_camera/imo/train/scene13_dyn_test_01_000000"
EVIMO_MOVING_EVAL = ["D:/datasets/evimo2/npz/left_camera/imo/eval/scene13_dyn_test_05_000000",
                     "D:/datasets/evimo2/npz/left_camera/imo_ll/eval/scene16_d_dyn_test_01_000001",
                     "D:/datasets/evimo2/npz/left_camera/imo_ll/eval/scene16_d_dyn_test_04_000000"]
CLS_FPRS = (0.02, 0.05, 0.1, 0.2)
SIM_ENV = {"sim": {}, "sim_v2e": {"LIQUIDSIM_ROOT": "D:/datasets/liquidsim_v2e", "LIQUIDSIM_CACHE": "D:/datasets/liquidmap_cache/sim_v2e",
                                  "LIQUIDSIM_OUT": "results/sim_v2e"}}


def platt(s, y, iters=50):
    """Logistic calibration p = sigmoid(a s + b) by Newton's method (no sklearn in the venv)."""
    a, b = 1.0, 0.0
    X = np.stack([s, np.ones_like(s)], 1)
    w = np.array([a, b])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (p - y)
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(2)
        w = w - np.linalg.solve(H, g)
    return w


def _grids_from_rows(score, window, patch, fn):
    out = {}
    for w in np.unique(window):
        m = window == w
        a = np.full(24 * 32, np.nan)
        a[patch[m]] = fn(score[m])
        out[int(w)] = a.reshape(24, 32)
    return out


def prep_cls(ds="evimo"):
    """Pickles {seq name: {"p<sd>": {window: calibrated prob [24,32]}, "b<sd>_<fpr>": {window: bool}}} for the
    classifier the earlier workstreams used in the map: phase1_now cfc_drop (EVIMO2) / the sim-val-picked arm (sim).
    Calibration and thresholds on the validation sequence only ('moving now' labels, IGNORE removed)."""
    import os
    import pickle
    import subprocess
    import sys
    if ds != "evimo":
        env = os.environ | SIM_ENV[ds] | {"PYTHONPATH": "src", "CUDA_VISIBLE_DEVICES": "-1"}
        subprocess.run([sys.executable, "scripts/audit_a.py", "prep_cls_sim", ds], env=env, check=True)
        return
    import phase1_now as pn
    import phase1_train_v2 as v2
    from liquidmap.phase1_data_v2 import MOVING_EVAL, cache_file
    rels = {Path(r).name: r for r in MOVING_EVAL + [v2.VAL]}
    vl = pn.now_label(v2.VAL)
    out = {n: {} for n in rels}
    info = {}
    for sd in range(5):
        r = np.load(Path("results/phase1_now/runs") / f"cfc_drop_s{sd}.npz")
        vs = r["val_score"]
        keep = vl != -1
        a, b = platt(vs[keep], (vl[keep] == 1).astype(float))
        thr = {f: float(np.quantile(vs[vl == 0], 1 - f)) for f in CLS_FPRS}
        info[sd] = {"platt": [float(a), float(b)], "thr": thr}
        for n, rel in rels.items():
            z = np.load(cache_file(rel, 0.0))
            sc = vs if rel == v2.VAL else r[f"score/00/{n}"]
            out[n][f"p{sd}"] = _grids_from_rows(sc, z["window"], z["patch"].astype(int), lambda s: 1 / (1 + np.exp(-(a * s + b))))
            for f, t in thr.items():
                out[n][f"b{sd}_{f:g}"] = {w: np.nan_to_num(g, nan=-np.inf) > t for w, g in
                                         _grids_from_rows(sc, z["window"], z["patch"].astype(int), lambda s: s).items()}
    CACHE.mkdir(parents=True, exist_ok=True)
    for n, d in out.items():
        pickle.dump(d, open(CACHE / f"cls_evimo_{n}.pkl", "wb"))
    (OUT / "cls_evimo_calibration.json").write_text(json.dumps(info, indent=1))
    print("ok", list(out))


def prep_cls_sim(ds):
    import os
    import pickle
    import sim_eval as se
    arm = json.loads((Path(f"results/{ds}") / "map_metrics.json").read_text())["arm"]
    vl = se.now_label(se.VAL)
    names = [se.VAL] + se.EVAL + se.SLOW
    out = {n: {} for n in names}
    info = {"arm": arm, "root": os.environ.get("LIQUIDSIM_ROOT", "default")}
    for sd in range(5):
        r = dict(np.load(se.OUT / "runs" / f"{arm}_s{sd}.npz")) | dict(np.load(se.OUT / "runs" / f"{arm}_s{sd}_test.npz"))
        vs = r["val_score"]
        keep = vl != -1
        a, b = platt(vs[keep], (vl[keep] == 1).astype(float))
        thr = {f: float(np.quantile(vs[vl == 0], 1 - f)) for f in CLS_FPRS}
        info[sd] = {"platt": [float(a), float(b)], "thr": thr}
        for n in names:
            z = se.d2.load(n, 0.0)
            sc = vs if n == se.VAL else r[f"score/00/{n}"]
            out[n][f"p{sd}"] = _grids_from_rows(sc, z["window"], z["patch"].astype(int), lambda s: 1 / (1 + np.exp(-(a * s + b))))
            for f, t in thr.items():
                out[n][f"b{sd}_{f:g}"] = {w: np.nan_to_num(g, nan=-np.inf) > t for w, g in
                                         _grids_from_rows(sc, z["window"], z["patch"].astype(int), lambda s: s).items()}
    from liquidmap.phase1_baselines import window_bounds
    for n, d in out.items():   # this dataset's own window origin (first event), which the map's window index must use
        d["_t_first"] = float(window_bounds(se.simdata.Sequence(se.simdata.path(n)))[0, 0])
        pickle.dump(d, open(CACHE / f"cls_{ds}_{n}.pkl", "wb"))
    (OUT / f"cls_{ds}_calibration.json").write_text(json.dumps(info, indent=1))
    print("ok", ds, arm, names)


def load_cls(ds, name):
    import pickle
    f = CACHE / f"cls_{ds}_{name}.pkl"
    return pickle.load(open(f, "rb")) if f.exists() else {}


# ---------------------------------------------------------------- task 6: classifier-free free-space conflict
CONFLICT_H, CONFLICT_N = [0.25, 1.0, 3.0, 1e9], [1, 3, 10]
CONFLICT_RULES = {"k1_hl0.02": (1, 0.02), "k3_hl0.25": (3, 0.25), "k3_hl0.02": (3, 0.02), "k1_hl0.25": (1, 0.25)}


def conflict_grids():
    g = {}
    for h, n, (rn, (k, hl)) in itertools.product(CONFLICT_H, CONFLICT_N, CONFLICT_RULES.items()):
        g[f"conf_h{h:g}_n{n}|{rn}"] = {"kind": "k", "k": k, "hl": hl, "label": ("conflict", h, n)}
    return g


def conflict_grids2():
    g = {}
    for n, pk, (rn, (k, hl)) in itertools.product([1, 3, 10], [0.5, 2.0, 1e9], CONFLICT_RULES.items()):
        if rn == "k3_hl0.02":
            continue
        g[f"conf2_n{n}_park{pk:g}|{rn}"] = {"kind": "k", "k": k, "hl": hl, "label": ("conflict2", n, pk)}
    return g


def conflict(dataset="evimo", split="train", v="2"):
    grids = base_grids() | (conflict_grids2() if v == "2" else conflict_grids()) | {f"now|{rn}": {"kind": "k", "k": k, "hl": hl, "label": ("now",)}
                                               for rn, (k, hl) in CONFLICT_RULES.items()}
    if dataset != "evimo":   # memory: fewer conflict settings on the 4M-cell sim grid
        grids = {n: g for n, g in grids.items() if "|k" not in n or n.endswith(("k1_hl0.02", "k3_hl0.25"))}
    res = run_split(dataset, split, grids, workers=3 if dataset == "evimo" else 1, tag=f"conflict{v}_{dataset}_{split}")
    summ = summarise(res, list(grids))
    ok = [n for n in grids if n.startswith("conf") and summ[n]["drop"] <= MAX_DROP]
    out = {"summary": summ, "pick_conservative": max(ok, key=lambda n: summ[n]["removal"]) if ok else None,
           "pick_w3": max([n for n in grids if n.startswith("conf")], key=lambda n: summ[n]["obj_w3"]),
           "pick_equal": max([n for n in grids if n.startswith("conf")], key=lambda n: summ[n]["obj_equal"])}
    (OUT / f"conflict{v}_{dataset}_{split}.json").write_text(json.dumps(out, indent=1, default=float))
    for n in sorted(grids, key=lambda n: -summ[n]["removal"]):
        s = summ[n]
        print(f"{n:28s} removal {s['removal']:.2f} drop {100 * s['drop']:.1f}pp eq {s['obj_equal']:.4f}")
    print({k: v for k, v in out.items() if k != "summary"})


# ---------------------------------------------------------------- task 3: synthetic classifier iso-curves
ISO_R = [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
ISO_F = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
ISO_RULES = {"k3_hl0.25": (3, 0.25), "k3_hl0.02": (3, 0.02), "k1_hl0.02": (1, 0.02)}


def iso_grids(rules, modes=("patch_iid", "patch_persist", "pixel"), rs=ISO_R, fs=ISO_F):
    g = {}
    for (rn, (k, hl)), m, r, f in itertools.product(rules.items(), modes, rs, fs):
        if m == "pixel":
            spec = ("pix", "now", 1 - r, f, 0)
        else:
            spec = ("patch", "now", r, f, m.split("_")[1], 0)
        g[f"{rn}|{m}|r{r:g}|f{f:g}"] = {"kind": "k", "k": k, "hl": hl, "label": spec}
    return g


def isocurve(dataset="evimo", split="train"):
    if dataset == "evimo":
        grids = base_grids() | iso_grids(ISO_RULES)
        res = run_split(dataset, split, grids, workers=3, tag=f"iso_{dataset}_{split}")
    else:   # sim: 4M-cell grids, so one rule, patch granularity, coarser grid, one process
        grids = base_grids() | iso_grids({"k3_hl0.25": (3, 0.25)}, modes=("patch_iid", "patch_persist"),
                                         rs=[0.25, 0.5, 0.75, 1.0], fs=[0.0, 0.01, 0.02, 0.05, 0.1, 0.2])
        res = run_split(dataset, split, grids, workers=1, tag=f"iso_{dataset}_{split}")
    summ = summarise(res, list(grids))
    (OUT / f"iso_{dataset}_{split}.json").write_text(json.dumps({"summary": summ}, indent=1, default=float))
    print("done", len(grids))


# ---------------------------------------------------------------- task 5: probabilistic map (tuning on the val sequence)
PROB_PRIOR, PROB_THR, PROB_HL = [0.005, 0.01, 0.02, 0.05], [0.1, 0.2, 0.3, 0.5, 0.7], [0.02, 0.1, 0.25]


def cls_grids(seeds, prob=True, binary=True, rules=(("k3_hl0.25", 3, 0.25), ("k3_hl0.02", 3, 0.02), ("k1_hl0.02", 1, 0.02)),
              prob_params=None):
    g = {}
    for sd in seeds:
        if binary:
            for f in CLS_FPRS:
                for rn, k, hl in rules:
                    g[f"bin_f{f:g}_{rn}|s{sd}"] = {"kind": "k", "k": k, "hl": hl, "label": ("cls", f"b{sd}_{f:g}")}
        if prob:
            for pr, th, hl in (prob_params or itertools.product(PROB_PRIOR, PROB_THR, PROB_HL)):
                g[f"prob_p{pr:g}_t{th:g}_hl{hl:g}|s{sd}"] = {"kind": "prob", "prior": pr, "thr": th, "hl": hl,
                                                             "label": ("prob", f"p{sd}")}
    return g


def probtune(ds="evimo"):
    """Tune binary-threshold and probabilistic-map settings on the validation sequence (val split only)."""
    import functools
    if ds == "evimo":
        grids = base_grids() | cls_grids(range(5)) | {"now|k3_hl0.25": {"kind": "k", "k": 3, "hl": 0.25, "label": ("now",)},
                                                      "now|k1_hl0.02": {"kind": "k", "k": 1, "hl": 0.02, "label": ("now",)}}
        res = run_split("evimo", None, grids, workers=1, tag="probtune_evimo", names=[EVIMO_VAL],
                        cls_fn=functools.partial(load_cls, "evimo"))
    else:
        pp = list(itertools.product([0.01, 0.02, 0.05], [0.1, 0.3, 0.5], [0.02, 0.25]))   # smaller: 4M-cell grids
        grids = base_grids() | cls_grids([0], prob_params=pp) | {"now|k3_hl0.25": {"kind": "k", "k": 3, "hl": 0.25, "label": ("now",)}}
        res = run_split("sim", None, grids, workers=1, tag=f"probtune_{ds}", names=["val_0"],
                        cls_fn=functools.partial(load_cls, ds))
    summ = summarise(res, list(grids))
    seeds = sorted({n.split("|s")[1] for n in grids if "|s" in n})
    fam = sorted({n.split("|s")[0] for n in grids if "|s" in n})
    agg = {f: {k: float(np.mean([summ[f"{f}|s{sd}"][k] for sd in seeds])) for k in ("removal", "drop", "obj_w3", "obj_equal")} for f in fam}
    pick = {}
    for kind in ("bin", "prob"):
        cand = [f for f in fam if f.startswith(kind)]
        ok = [f for f in cand if agg[f]["drop"] <= MAX_DROP]
        pick[kind] = {"conservative": max(ok, key=lambda f: agg[f]["removal"]) if ok else None,
                      "w3": max(cand, key=lambda f: agg[f]["obj_w3"]), "equal": max(cand, key=lambda f: agg[f]["obj_equal"])}
    out = {"summary": summ, "agg": agg, "pick": pick}
    (OUT / f"probtune_{ds}.json").write_text(json.dumps(out, indent=1, default=float))
    for f in sorted(agg, key=lambda f: -agg[f]["removal"])[:40]:
        print(f"{f:32s} removal {agg[f]['removal']:.2f} drop {100 * agg[f]['drop']:.1f}pp")
    for n in base_grids() | {k: 0 for k in grids if k.startswith("now")}:
        print(n, f"removal {summ[n]['removal']:.2f} drop {100 * summ[n]['drop']:.1f}")
    print(pick)


# ---------------------------------------------------------------- task 9: image-motion statistics per 50 ms
def _flow(K, depth, T_wc_i, T_wc_j, static, step=4):
    """Per-pixel GT ego-flow magnitude (px) from frame i to j for static pixels with depth, and its rotation-only
    part (same rotation, no translation). Pinhole (distortion ignored: small for EVIMO2, zero in sim)."""
    v, u = np.mgrid[step // 2:depth.shape[0]:step, step // 2:depth.shape[1]:step]
    d = depth[v, u]
    ok = (d > 0) & np.isfinite(d) & static[v, u]
    u, v, d = u[ok], v[ok], d[ok]
    if len(u) < 50:
        return None
    X = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(u))], 1) * d[:, None]
    T = np.linalg.inv(T_wc_j) @ T_wc_i
    Y = X @ T[:3, :3].T + T[:3, 3]
    R = X @ T[:3, :3].T
    def pix(P):
        z = np.where(P[:, 2] > 1e-3, P[:, 2], np.nan)
        return np.stack([K[0, 0] * P[:, 0] / z + K[0, 2], K[1, 1] * P[:, 1] / z + K[1, 2]], 1)
    p0 = np.stack([u, v], 1).astype(float)
    tot = np.linalg.norm(pix(Y) - p0, axis=1)
    rot = np.linalg.norm(pix(R) - p0, axis=1)
    return tot, rot, np.linalg.norm(T[:3, 3])


def motion():
    from liquidmap import simdata
    from liquidmap.evimo import Sequence as ESeq
    from liquidmap.phase1_data_v2 import DATA, MOVING_EVAL, MOVING_TRAIN
    res = {}

    def add(key, f):
        if f is None:
            return
        r = res.setdefault(key, {"frame_median": [], "frame_p90": [], "rot_median": [], "pix": [], "travel_m": []})
        r["frame_median"].append(float(np.nanmedian(f[0]))); r["frame_p90"].append(float(np.nanpercentile(f[0], 90)))
        r["rot_median"].append(float(np.nanmedian(f[1]))); r["travel_m"].append(f[2])
        r["pix"].append(np.random.default_rng(0).choice(f[0][np.isfinite(f[0])], min(500, np.isfinite(f[0]).sum()), replace=False))

    for rel in MOVING_TRAIN + MOVING_EVAL:
        s = ESeq(DATA / rel)
        for i in range(0, len(s.frames) - 4, 6):
            j = int(np.argmin(np.abs(s.frame_ts - (s.frame_ts[i] + 0.05))))
            if abs(s.frame_ts[j] - s.frame_ts[i] - 0.05) > 0.01:
                continue
            m = s.mask(i)
            add("EVIMO2 moving train+eval", _flow(s.K, s.depth_m(i), s.frames[i].T_wc, s.frames[j].T_wc, ~np.isin(m, list(s.movers))))
    for name in simdata.SPLITS["train"] + simdata.SPLITS["val"] + simdata.SPLITS["eval"] + simdata.SPLITS["slow"]:
        s = simdata.Sequence(simdata.path(name))
        key = "sim slow (0.3 m/s)" if name.startswith("slow") else "sim fast (4-8 m/s)"
        for i in range(0, len(s.frames) - 5, 10):
            d = s.depth_m(i)
            d[d > 50] = 0
            add(key, _flow(s.K, d, s.frames[i].T_wc, s.frames[i + 5].T_wc, s.mask(i) == 0))
    try:
        from liquidmap.m3ed import Sequence as MSeq
        s = MSeq()
        K = s.K.copy()
        K[:2] /= 2   # classifier view (2x binned, as m3ed_eval)
        for i in range(0, len(s.frame_ts) - 1, 3):
            d = s._depth["depth/prophesee/left"][i][::2, ::2]
            d = np.where(np.isfinite(d), d, 0)
            f = _flow(K, d, s.T_wc[i], s.T_wc[i + 1], np.ones(d.shape, bool), step=2)
            if f is not None:   # 10 Hz GT: flow over 100 ms, halved to 50 ms (linear motion assumed)
                add("M3ED fast_flight_1 (classifier view)", (f[0] / 2, f[1] / 2, f[2] / 2))
    except Exception as e:   # noqa: BLE001
        print("M3ED skipped:", e)
    out, lines = {}, ["| data | frames | camera travel per 50 ms (m, median) | per-frame median flow px (median / p90 over frames) | "
                      "per-frame p90 flow px (median) | rotation-only median px | all static pixels: median / p90 / p99 px |",
                      "|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        pix = np.concatenate(r["pix"])
        out[k] = {"frames": len(r["frame_median"]), "travel_m_median": float(np.median(r["travel_m"])),
                  "frame_median": [float(np.median(r["frame_median"])), float(np.percentile(r["frame_median"], 90))],
                  "frame_p90_median": float(np.median(r["frame_p90"])), "rot_median": float(np.median(r["rot_median"])),
                  "pixels": [float(np.median(pix)), float(np.percentile(pix, 90)), float(np.percentile(pix, 99))]}
        o = out[k]
        lines.append(f"| {k} | {o['frames']} | {o['travel_m_median']:.3f} | {o['frame_median'][0]:.1f} / {o['frame_median'][1]:.1f} | "
                     f"{o['frame_p90_median']:.1f} | {o['rot_median']:.1f} | {o['pixels'][0]:.1f} / {o['pixels'][1]:.1f} / {o['pixels'][2]:.1f} |")
    # independent motion of 'moving now' mover patches, from the existing caches
    import phase1_now as pn
    ev = np.concatenate([np.load(pn.indep_file(r)) for r in MOVING_TRAIN + MOVING_EVAL])
    sm = np.concatenate([np.load(Path("D:/datasets/liquidmap_cache/sim/indep_px") / f"{n}.npy")
                         for n in simdata.SPLITS["train"] + simdata.SPLITS["val"] + simdata.SPLITS["eval"]])
    lines += ["", "Independent (object) motion of mover patches, px per 50 ms window (median / p90), from the label caches:", ""]
    for k, a in (("EVIMO2 moving train+eval", ev), ("sim fast", sm)):
        a = a[np.isfinite(a)]
        out[f"indep|{k}"] = [float(np.median(a)), float(np.percentile(a, 90)), float((a >= 2).mean())]
        lines.append(f"- {k}: {np.median(a):.1f} / {np.percentile(a, 90):.1f} px; {100 * (a >= 2).mean():.0f}% of mover patches ≥ 2 px")
    (OUT / "motion.json").write_text(json.dumps(out, indent=1))
    (OUT / "motion.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------- task 7: grid knobs (train only)
RSTAR = (3, 0.25)      # task 2's conservative train pick (k3, mover half-life 0.25 s; kwin inert)


def knob_grids(lo=None):
    lo = lo or {}
    k, hl = RSTAR
    g = {"none": {}, "fixed_1s": {"kind": "fixed", "half_life": 1.0}, "fixed_2s": {"kind": "fixed", "half_life": 2.0},
         "rstar|now_clean": {"kind": "k", "k": k, "hl": hl, "label": ("now",)},
         "rstar|now_fa0.02": {"kind": "k", "k": k, "hl": hl, "label": ("pix", "now", 0, 0.02, 0)},
         "base|now_clean": {"kind": "k", "k": 1, "hl": 0.02, "label": ("now",)}}
    return {n: v | lo for n, v in g.items()}


def gridsweep(dataset="evimo", split="train"):
    """One geometry run per carving / voxel / update-rate setting; log-odds constants as extra grids in the default run;
    ghost dilation and recall window as metric variants of the default run."""
    w = 2
    runs = {"default": {}, "carve_half": {"carve": "half"}, "carve_surface": {"carve": "surface"}, "carve_off": {"carve": "off"},
            "fs1": {"frame_step": 1, "eval_every": 6}, "fs4": {"frame_step": 4, "eval_every": 2}}
    if dataset == "evimo":
        runs |= {"vox0.02": {"voxel": 0.02}, "vox0.05": {"voxel": 0.05}}
    else:
        runs = {"default": {}, "carve_surface": {"carve": "surface"}, "vox0.05": {"voxel": 0.05}, "vox0.2": {"voxel": 0.2}}
        w = 3   # 6 small grids per run, so 3 sim workers fit in memory
    out = {}
    for rn, kw in runs.items():
        grids = knob_grids()
        extra = {}
        if rn == "default":
            for lm, lc, lh in itertools.product([-0.4, -0.2, -0.1], [0.2, 0.4, 0.85], [0.85, 0.4]):
                if (lm, lc, lh) == (-0.4, 0.4, 0.85):
                    continue
                tag = f"lm{lm:g}_lo{lc:g}_lh{lh:g}"
                extra |= {f"{n}@{tag}": v for n, v in knob_grids({"l_miss": lm, "l_occ": lc, "l_hit": lh}).items()}
            if dataset != "evimo":
                extra = {}
            kw = kw | {"recall_windows": (1.0, 3.0, 10.0), "dilations": (0, 1, 2)}
        res = run_split(dataset, split, grids | extra, workers=w, tag=f"grid_{dataset}_{split}_{rn}", **kw)
        names = list(grids | extra)
        summ = {}
        for lab in [""] + sorted({n.split("@")[1] for n in names if "@" in n}):
            sub = [n for n in names if (n.split("@")[1] if "@" in n else "") == lab]
            rr = {s: {n.split("@")[0]: r[n] for n in sub} for s, r in res.items()}
            summ[lab or "a1"] = summarise(rr, [n.split("@")[0] for n in sub])
        if rn == "default":
            for sfx in ("_d0", "_d2"):
                rr = {s: {n: r[n] | {"ghost_moved_ratio": r[n]["ghost_moved" + sfx] / max(r[n]["occupied"], 1),
                                     "ghost_ratio": r[n]["ghost" + sfx] / max(r[n]["occupied"], 1), "cur": r[n]["cur" + sfx]}
                             for n in grids} for s, r in res.items()}
                summ[f"dilation{sfx}"] = summarise(rr, list(grids))
            for sfx in ("_w1", "_w10"):
                rr = {s: {n: r[n] | {"static_recall_unseen": r[n]["static_recall_unseen" + sfx]} for n in grids} for s, r in res.items()}
                summ[f"recall{sfx}"] = summarise(rr, list(grids))
        out[rn] = summ
        print(rn, {k: {n: (round(v[n]["removal"], 2), round(100 * v[n]["drop"], 1)) for n in v} for k, v in summ.items() if k in ("a1",)}, flush=True)
    (OUT / f"gridsweep_{dataset}_{split}.json").write_text(json.dumps(out, indent=1, default=float))


def conflict_diag():
    """Voxel-level TPR/FPR of the free-space-conflict flags vs the GT mover flag on 3 train sequences, A1 carving and
    carving to the surface."""
    from audit_a import evimo_paths
    P = evimo_paths("train")
    names = [P[0], P[1], P[7]]
    specs = {"conflict2 n1": ("conflict2", 1, 1e9), "conflict2 n3": ("conflict2", 3, 1e9), "conflict2 n10": ("conflict2", 10, 1e9),
             "conflict h=inf n1": ("conflict", 1e9, 1), "now oracle": ("now",), "gt oracle": ("gt",)}
    grids = {f"g_{k}": {"kind": "k", "k": 1, "hl": 0.02, "label": v} for k, v in specs.items()}
    out = {}
    for carve in ("a1", "surface"):
        res = run_split("evimo", None, grids, workers=2, tag=f"conflict_diag_{carve}", names=names, carve=carve)
        for k, spec in specs.items():
            v = sum(np.array(r["_conf"][repr(spec)]) for r in res.values())
            out[f"{carve}|{k}"] = {"voxel_tpr": v[0] / v[2], "voxel_fpr": v[1] / v[3]}
            print(carve, k, f"voxel TPR {v[0] / v[2]:.3f} FPR {v[1] / v[3]:.4f}")
    (OUT / "conflict_diag.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- task 11: AUDIT bug 1 corrected column
def eg_labels():
    """Patch TPR / FPR at event_grid's reference frames, per sequence, mean over the 5 seeds at each seed's val 2%-FPR
    threshold: old labels (what event_grid's tables used) and 'moving now' labels (the labels the phase1_now model
    was trained on). Rows: the phase1_v2 cache, as event_grid's v2 stage."""
    import phase1_now as pn
    from liquidmap.evimo import Sequence
    from liquidmap.phase1_baselines import window_bounds
    from liquidmap.phase1_data_v2 import DATA, MOVING_EVAL, cache_file
    import phase1_train_v2 as v2
    vz = np.load(cache_file(v2.VAL, 0.0))
    out, lines = {}, ["| run | sequence | patch TPR / FPR, old labels (as in the table) | patch TPR / FPR, moving-now labels | now-label movers at ref frames |",
                      "|---|---|---|---|---|"]
    for run, rd in (("event_grid round 2 (r2 cfc_drop)", "results/phase1_v2/runs"), ("phase1_now map (now-trained cfc_drop)", "results/phase1_now/runs")):
        for rel in MOVING_EVAL:
            n = v2.short(rel)
            short = n.rsplit("_", 1)[0]
            seq = Sequence(DATA / rel)
            t_first = float(window_bounds(seq)[0, 0])
            ref = sorted(int(f.stem) for f in Path(f"D:/datasets/liquidmap_cache/event_grid/{short}").glob("*.npz"))
            ws = np.array([int((seq.frames[i].ts - t_first) // 0.05) - 1 for i in ref])
            z = np.load(cache_file(rel, 0.0))
            wcount = np.array([np.sum(ws == w) for w in z["window"]])   # each ref frame counts once, like event_grid
            old, now = z["label"], pn.now_label(rel)
            res = []
            for sd in range(5):
                r = np.load(Path(rd) / f"cfc_drop_s{sd}.npz")
                thr = float(np.quantile(r["val_score"][vz["label"] == 0], 0.98))
                f = r[f"score/00/{n}"] > thr
                row = []
                for lab in (old, now):
                    p, q = (lab == 1), (lab == 0)
                    row += [float((wcount * (f & p)).sum() / max((wcount * p).sum(), 1)), float((wcount * (f & q)).sum() / max((wcount * q).sum(), 1))]
                res.append(row)
            m = np.mean(res, 0)
            out[f"{run}|{short}"] = m.tolist()
            lines.append(f"| {run} | {short} | {m[0]:.2f} / {m[1]:.3f} | {m[2]:.2f} / {m[3]:.3f} | {int((wcount * (now == 1)).sum())} |")
    (OUT / "eg_labels.json").write_text(json.dumps(out, indent=1))
    (OUT / "eg_labels.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------- final: score eval once with every train/val pick
def picks():
    """Everything chosen on train/val, read from the saved selection files."""
    ks = json.loads((OUT / "ksweep_evimo_train.json").read_text())
    p = {"rule_new": ks["pick_now"]["conservative"], "rule_w3": ks["pick_now"]["w3"], "rule_equal": ks["pick_now"]["equal"],
         "rule_oldcrit": ks["pick_old_criterion"], "fixed_equal": ks["best_fixed"]}
    c2 = json.loads((OUT / "conflict2_evimo_train.json").read_text())
    c1 = json.loads((OUT / "conflict1_evimo_train.json").read_text())
    p["conflict2"], p["conflict1"] = c2["pick_conservative"], c1["pick_conservative"]
    f = OUT / "probtune_evimo.json"
    if f.exists():
        pt = json.loads(f.read_text())["pick"]
        p["bin"], p["prob"] = pt["bin"]["conservative"] or pt["bin"]["w3"], pt["prob"]["conservative"] or pt["prob"]["w3"]
    return p


def parse_rule(v):
    k, w, hl = v.split("_")
    return int(k[1:]), float(w[1:]), float(hl[2:])


EVAL_LABELS = {"gt_clean": ("gt",), "gt_fa0.02": ("pix", "gt", 0, 0.02, 0), "gt_patch": ("patch", "gt", 1.0, 0.0, "iid", 0),
               "now_clean": ("now",), "now_fa0.02": ("pix", "now", 0, 0.02, 0), "now_fa0.05": ("pix", "now", 0, 0.05, 0),
               "now_patch": ("patch", "now", 1.0, 0.0, "iid", 0), "now_patch_r0.5_f0.02": ("patch", "now", 0.5, 0.02, "iid", 0)}


def final_grids(p, classifier_seeds=None, labels=EVAL_LABELS):
    rules = {"old_k3": "k3_w0.25_hl0.02", "new": p["rule_new"], "oldcrit": p["rule_oldcrit"], "w3": p["rule_w3"],
             "equal": p["rule_equal"], "base": "k1_w0.25_hl0.02"}
    g = base_grids()
    for rn, v in rules.items():
        k, w, hl = parse_rule(v)
        for ln, spec in labels.items():
            g[f"{rn}|{ln}"] = {"kind": "k", "k": k, "kwin": w, "hl": hl, "label": spec}
    for cn in ("conflict1", "conflict2"):
        lab, rule = p[cn].split("|")
        k, hl = CONFLICT_RULES[rule]
        if cn == "conflict2":
            n_, pk = lab.split("_")[1:]
            spec = ("conflict2", int(n_[1:]), float(pk[4:]))
        else:
            h_, n_ = lab.split("_")[1:]
            spec = ("conflict", float(h_[1:]), int(n_[1:]))
        g[cn] = {"kind": "k", "k": k, "hl": hl, "label": spec}
    if classifier_seeds is not None:
        kn, wn, hn = parse_rule(p["rule_new"])
        for sd in classifier_seeds:
            g[f"cls_old_k3_f0.02|s{sd}"] = {"kind": "k", "k": 3, "hl": 0.02, "label": ("cls", f"b{sd}_0.02")}
            g[f"cls_new_f0.02|s{sd}"] = {"kind": "k", "k": kn, "kwin": wn, "hl": hn, "label": ("cls", f"b{sd}_0.02")}
            if p.get("bin"):
                f_, rn = p["bin"].split("_", 2)[1:]
                kk, hh = {"k3_hl0.25": (3, 0.25), "k3_hl0.02": (3, 0.02), "k1_hl0.02": (1, 0.02)}[rn]
                g[f"cls_bin_valpick|s{sd}"] = {"kind": "k", "k": kk, "hl": hh, "label": ("cls", f"b{sd}_{float(f_[1:]):g}")}
            if p.get("prob"):
                pr, th, hl = (float(x[1:]) if not x.startswith("hl") else float(x[2:]) for x in p["prob"].split("_")[1:])
                g[f"cls_prob_valpick|s{sd}"] = {"kind": "prob", "prior": pr, "thr": th, "hl": hl, "label": ("prob", f"p{sd}")}
    return g


def final_eval(which="evimo"):
    import functools
    p = picks()
    print("picks:", p, flush=True)
    if which == "evimo":
        res = run_split("evimo", "eval", final_grids(p), workers=3, tag="final_evimo_eval")
    elif which == "moving":
        res = run_split("evimo", None, final_grids(p, range(5)), workers=3, tag="final_evimo_moving", names=EVIMO_MOVING_EVAL,
                        cls_fn=functools.partial(load_cls, "evimo"))
    else:   # sim / sim_v2e: same GT map, classifier scores differ; fewer labels for memory
        labels = {k: EVAL_LABELS[k] for k in ("now_clean", "now_fa0.05", "now_patch", "now_patch_r0.5_f0.02")}
        ps = json.loads((OUT / "ksweep_sim_train.json").read_text())["pick_now"] if (OUT / "ksweep_sim_train.json").exists() else None
        f = OUT / f"probtune_{which}.json"
        if f.exists():   # classifier threshold / probabilistic-map settings picked on this dataset's own val sequence
            pt = json.loads(f.read_text())["pick"]
            p = p | {"bin": pt["bin"]["conservative"] or pt["bin"]["w3"], "prob": pt["prob"]["conservative"] or pt["prob"]["w3"]}
        g = final_grids(p, range(5), labels=labels)
        g = {n: v for n, v in g.items() if not n.startswith(("w3|", "equal|", "oldcrit|"))}
        if ps:
            k, w, hl = parse_rule(ps["conservative"])
            g |= {f"simpick|{ln}": {"kind": "k", "k": k, "kwin": w, "hl": hl, "label": s} for ln, s in labels.items()}
        res = run_split("sim", None, g, workers=1, tag=f"final_{which}", names=["eval_0", "eval_1", "slow_0"],
                        cls_fn=functools.partial(load_cls, which))
    out = {"picks": p, "per_seq": res}
    (OUT / f"final_{which}.json").write_text(json.dumps(out, indent=1, default=float))
    print("done", which)


def iso_figure(dataset="evimo", rule="k3_hl0.25"):
    """Iso-curves of ghost removal (filled, % of no-decay 'moved' ghosts) and of static-recall loss (dashed: 1 and 2 pp)
    over a synthetic classifier's recall x FPR, one panel per granularity. Real classifier operating points overlaid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = json.loads((OUT / f"iso_{dataset}_train.json").read_text())["summary"]
    modes = [m for m in ("patch_iid", "patch_persist", "pixel") if any(f"{rule}|{m}|" in n for n in S)]
    rs = sorted({float(n.split("|")[2][1:]) for n in S if n.startswith(rule + "|")})
    fs = sorted({float(n.split("|")[3][1:]) for n in S if n.startswith(rule + "|")})
    fig, axes = plt.subplots(1, len(modes), figsize=(4.6 * len(modes), 4.2), sharey=True, squeeze=False)
    xs = np.arange(len(fs))
    table = {}
    for ax, m in zip(axes[0], modes):
        R = np.array([[S[f"{rule}|{m}|r{r:g}|f{f:g}"]["removal"] for f in fs] for r in rs])
        D = np.array([[S[f"{rule}|{m}|r{r:g}|f{f:g}"]["drop"] for f in fs] for r in rs])
        table[m] = {"removal": R.tolist(), "drop": D.tolist()}
        cf = ax.contourf(xs, rs, 100 * R, levels=np.arange(0, 101, 10), cmap="Blues", vmin=-20, vmax=100)
        cs = ax.contour(xs, rs, 100 * R, levels=np.arange(10, 101, 20), colors="#0f4a96", linewidths=0.8)
        ax.clabel(cs, fmt="%d%%", fontsize=7)
        cd = ax.contour(xs, rs, 100 * D, levels=[1, 2], colors="#333333", linestyles=["dotted", "dashed"], linewidths=1.4)
        ax.clabel(cd, fmt="−%g pp", fontsize=7)
        ax.set_xticks(xs); ax.set_xticklabels([f"{100 * f:g}%" for f in fs], fontsize=8)
        ax.set_xlabel("false-alarm rate (static " + ("pixels" if m == "pixel" else "patches") + ")")
        ax.set_title({"patch_iid": "20 px patches, independent false alarms", "patch_persist": "20 px patches, persistent false alarms",
                      "pixel": "pixels, independent errors"}[m], fontsize=9)
    fig.colorbar(cf, ax=axes[0].tolist(), label="ghosts removed (% of no decay)", shrink=0.9)
    fig.suptitle(f"{'EVIMO2' if dataset == 'evimo' else 'sim'} train, GT-depth map, decay rule {rule}: ghost removal (fill) and "
                 "unseen static-recall loss (dashed 2 pp, dotted 1 pp)", fontsize=10)
    fig.savefig(OUT / f"iso_{dataset}_{rule}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return table


def m3ed_lag():
    """#35: M3ED IMU-to-pose time lag. Camera-frame gyro (m3ed.Sequence: imu rotated into the camera) averaged over
    each 10 Hz pose interval vs the pose-derived body rate, for lags -100..+100 ms (EVIMO2 needed -25 ms)."""
    from scipy.spatial.transform import Rotation
    from liquidmap.m3ed import Sequence
    s = Sequence()
    ts, T = s.frame_ts, s.T_wc
    rel = np.einsum("nji,njk->nik", T[:-1, :3, :3], T[1:, :3, :3])
    w_pose = Rotation.from_matrix(rel).as_rotvec() / np.diff(ts)[:, None]   # camera frame, rad/s
    mid = 0.5 * (ts[:-1] + ts[1:])
    ok = np.diff(ts) < 0.15
    out = {}
    for lag_ms in range(-100, 101, 5):
        tq = mid + lag_ms / 1000
        g = np.stack([np.interp(tq, s.imu_ts, s.imu_gyro[:, k]) for k in range(3)], 1)
        out[lag_ms] = float(np.corrcoef(g[ok].ravel(), w_pose[ok].ravel())[0, 1])
    best = max(out, key=out.get)
    (OUT / "m3ed_lag.json").write_text(json.dumps({"corr_by_lag_ms": out, "best_lag_ms": best}, indent=1))
    print("best lag", best, "ms corr", round(out[best], 4), "corr at 0:", round(out[0], 4), "at -25:", round(out[-25], 4))


def iso_envelope(dataset="evimo"):
    """Best conservative-feasible ghost removal over the tested decay rules, per synthetic classifier (recall x FPR);
    cells that beat the train-picked fixed decay are outlined. This is the replacement for the '50% @ 2%' target."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    S = json.loads((OUT / f"iso_{dataset}_train.json").read_text())["summary"]
    rules = sorted({n.split("|")[0] for n in S if n.count("|") == 3})
    modes = [m for m in ("patch_iid", "patch_persist", "pixel") if any(f"|{m}|" in n for n in S)]
    rs = sorted({float(n.split("|")[2][1:]) for n in S if n.count("|") == 3})
    fs = sorted({float(n.split("|")[3][1:]) for n in S if n.count("|") == 3})
    fixed = {n: S[n] for n in S if n.startswith("fixed_") and S[n]["drop"] <= MAX_DROP}
    bar_name = max(fixed, key=lambda n: fixed[n]["removal"])
    bar = fixed[bar_name]["removal"]
    short = {"k1_hl0.02": "k1", "k3_hl0.02": "k3", "k3_hl0.25": "k3L"}
    fig, axes = plt.subplots(1, len(modes), figsize=(4.4 * len(modes), 3.9), sharey=True, squeeze=False)
    env = {}
    for ax, m in zip(axes[0], modes):
        E = np.full((len(rs), len(fs)), np.nan)
        lab = np.full((len(rs), len(fs)), "", dtype=object)
        for i, r in enumerate(rs):
            for j, f in enumerate(fs):
                c = [(S[f"{ru}|{m}|r{r:g}|f{f:g}"]["removal"], ru) for ru in rules if S[f"{ru}|{m}|r{r:g}|f{f:g}"]["drop"] <= MAX_DROP]
                if c:
                    E[i, j], lab[i, j] = max(c)
        env[m] = {"removal": E.tolist(), "rule": lab.tolist()}
        ax.add_patch(Rectangle((-0.5, -0.5), len(fs), len(rs), facecolor="#e6e6e6", hatch="///", edgecolor="#bbbbbb", lw=0, zorder=0))
        im = ax.imshow(100 * E, origin="lower", cmap="Blues", vmin=0, vmax=100, aspect="auto", zorder=1)
        for i in range(len(rs)):
            for j in range(len(fs)):
                if np.isnan(E[i, j]):
                    continue
                ax.text(j, i, f"{100 * E[i, j]:.0f}\n{short.get(lab[i, j], lab[i, j])}", ha="center", va="center", fontsize=6.5,
                        color="white" if E[i, j] > 0.55 else "#222222")
                if E[i, j] > bar + 0.01:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#f47230", lw=2, zorder=3))
        ax.set_xticks(range(len(fs))); ax.set_xticklabels([f"{100 * f:g}%" for f in fs], fontsize=8)
        ax.set_yticks(range(len(rs))); ax.set_yticklabels([f"{r:g}" for r in rs], fontsize=8)
        ax.set_xlabel("false-alarm rate (static " + ("pixels" if m == "pixel" else "patches") + ")", fontsize=8)
        ax.set_title({"patch_iid": "patches, independent false alarms", "patch_persist": "patches, persistent false alarms",
                      "pixel": "pixels, independent errors"}[m], fontsize=9)
    axes[0][0].set_ylabel("mover recall")
    fig.colorbar(im, ax=axes[0].tolist(), label="ghosts removed, % of no decay", shrink=0.9)
    fig.suptitle(f"{'EVIMO2' if dataset == 'evimo' else 'sim'} train: best ghost removal with ≤ 2 pp unseen-recall loss "
                 f"(hatched: none feasible). Orange outline: beats {bar_name} ({100 * bar:.0f}%). "
                 "Rule: k1 = delete at once, k3 = 3 hits / hl 0.02 s, k3L = 3 hits / hl 0.25 s", fontsize=8.5)
    fig.savefig(OUT / f"iso_{dataset}_envelope.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    (OUT / f"iso_{dataset}_envelope.json").write_text(json.dumps({"fixed_bar": [bar_name, bar], "rs": rs, "fs": fs, "env": env}, indent=1))
    return env


def r_ci_check():
    """#34: refit the IMU->camera rotation (and the gyro lag) on imo_ll train, compare with R_CI fitted on imo."""
    from scipy.spatial.transform import Rotation
    from liquidmap.evimo import Sequence
    from liquidmap.phase1_baselines import IMU_DT, R_CI
    root = Path("D:/datasets/evimo2/npz/left_camera")

    def pairs(cat, lag):
        G, W = [], []
        for p in sorted((root / cat / "train").iterdir()):
            if not p.is_dir():
                continue
            s = Sequence(p)
            if len(s.imu_ts) < 10 or len(s.frames) < 3:
                continue
            R = np.stack([f.T_wc[:3, :3] for f in s.frames])
            dt = np.diff(s.frame_ts)
            w = Rotation.from_matrix(np.einsum("nji,njk->nik", R[:-1], R[1:])).as_rotvec() / dt[:, None]
            g = s.gyro_at(0.5 * (s.frame_ts[:-1] + s.frame_ts[1:]) + lag)
            ok = (dt < 0.1) & (np.linalg.norm(w, axis=1) > 0.3)
            G.append(g[ok]); W.append(w[ok])
        return np.concatenate(G), np.concatenate(W)

    out = {}
    for cat in ("imo", "imo_ll"):
        lags = {}
        for lag_ms in range(-60, 31, 5):
            g, w = pairs(cat, lag_ms / 1000)
            lags[lag_ms] = float(np.sqrt(np.mean(np.sum((g @ R_CI.T - w) ** 2, 1))))
        best = min(lags, key=lags.get)
        g, w = pairs(cat, IMU_DT)
        Rf, _ = Rotation.align_vectors(w, g)                          # w ~ Rf g
        rf = Rf.as_matrix()
        rms = lambda R: float(np.sqrt(np.mean(np.sum((g @ R.T - w) ** 2, 1))))   # noqa: E731
        ang = float(np.degrees(np.linalg.norm(Rotation.from_matrix(rf @ R_CI.T).as_rotvec())))
        out[cat] = {"pairs": int(len(g)), "signal_rms": float(np.sqrt(np.mean(np.sum(w ** 2, 1)))), "rms_R_CI": rms(R_CI),
                    "rms_refit": rms(rf), "rms_identity": rms(np.eye(3)), "refit_vs_R_CI_deg": ang,
                    "best_lag_ms_with_R_CI": best, "rms_by_lag_ms": lags}
        print(cat, {k: v for k, v in out[cat].items() if k != "rms_by_lag_ms"}, flush=True)
    (OUT / "r_ci_check.json").write_text(json.dumps(out, indent=1))


def gridsweep_report(dataset="evimo"):
    """Markdown for item 7. Map settings (carving, update rate, log-odds) are compared on absolute numbers against the
    default map's no-decay row, so a knob that changes the static map itself is judged too: conservative pick = most
    moved-ghost reduction for rstar|now_fa0.02 with unseen recall >= default none - 2 pp. Voxel size changes the
    metric's units, and dilation / recall window are metric choices: those are sensitivity only."""
    G = json.loads((OUT / f"gridsweep_{dataset}_train.json").read_text())
    ref = G["default"]["a1"]["none"]
    rows, cand = [], {}
    rowname = "rstar|now_fa0.02"
    for rn, summ in G.items():
        for lab, S in summ.items():
            if lab.startswith(("dilation", "recall")):
                continue
            setting = rn if lab == "a1" else f"log-odds {lab}"
            s = S[rowname]
            red = 1 - s["ghost_moved_ratio"] / ref["ghost_moved_ratio"]
            drop = ref["recall_unseen"] - s["recall_unseen"]
            comparable = not rn.startswith("vox")
            if comparable and drop <= MAX_DROP:
                cand[setting] = red
            rows.append(f"| {setting} | {S['none']['ghost_moved_ratio']:.4f} / {S['none']['recall_unseen']:.3f} | "
                        f"{S['fixed_2s']['removal']:.0%} / {100 * S['fixed_2s']['drop']:.1f} | {S[rowname]['removal']:.0%} / "
                        f"{100 * S[rowname]['drop']:.1f} | {S['base|now_clean']['removal']:.0%} / {100 * S['base|now_clean']['drop']:.1f} | "
                        + (f"{red:.0%} / {100 * drop:.1f} |" if comparable else "(other units) |"))
    pick = max(cand, key=cand.get)
    sens = []
    D = G["default"]
    for lab in ("dilation_d0", "a1", "dilation_d2", "recall_w1", "recall_w10"):
        S = D[lab]
        sens.append(f"| {lab.replace('a1', 'default (1-voxel dilation, 3 s window)')} | {S['fixed_2s']['removal']:.0%} / {100 * S['fixed_2s']['drop']:.1f} | "
                    f"{S[rowname]['removal']:.0%} / {100 * S[rowname]['drop']:.1f} | {S['base|now_clean']['removal']:.0%} / {100 * S['base|now_clean']['drop']:.1f} |")
    md = ["| setting | no decay: moved-ghost ratio / unseen recall | fixed 2 s (vs own none) | k3/hl 0.25, now FA 2% (vs own none) | "
          "delete at once, now clean (vs own none) | k3/hl 0.25 now FA 2% vs DEFAULT none: ghost reduction / recall drop |",
          "|---|---|---|---|---|---|"] + rows
    md += ["", f"Conservative pick among comparable settings: **{pick}** ({cand[pick]:.0%} reduction).", "",
           "| metric variant (default map) | fixed 2 s | k3/hl 0.25, now FA 2% | delete at once, now clean |", "|---|---|---|---|"] + sens
    (OUT / f"gridsweep_{dataset}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return pick


def ksweep_rate(frame_step="1"):
    """Item 7 follow-up: the k-rule counts hits per map update, so re-pick (k, hl) at another update rate on EVIMO2
    train, on the 'now' panel, with the same conservative rule. frame_step 1 = 60 Hz updates (metrics still 10 Hz)."""
    fs = int(frame_step)
    ks, hls = [2, 3, 4, 5, 6], [0.02, 0.1, 0.25, 0.5]
    grids = base_grids() | k_grids(NOW_PANEL, ks=ks, kwins=[0.25], hls=hls)
    res = run_split("evimo", "train", grids, workers=3, tag=f"ksweep_rate_fs{fs}", frame_step=fs, eval_every=6 // fs)
    summ = summarise(res, list(grids))
    variants = [vname(k, 0.25, hl) for k in ks for hl in hls]
    out = {"frame_step": fs, "summary": summ, "pick_now": pick(summ, variants, list(NOW_PANEL))}
    (OUT / f"ksweep_rate_fs{fs}.json").write_text(json.dumps(out, indent=1, default=float))
    for v in variants:
        print(v, " ".join(f"{summ[f'{v}|{p}']['removal']:.2f}/{100 * summ[f'{v}|{p}']['drop']:.1f}" for p in NOW_PANEL))
    print({k: v for k, v in out["pick_now"].items() if k != "rows"})


LO_PICK = {"l_miss": -0.2, "l_occ": 0.85, "l_hit": 0.85}   # gridsweep_report's conservative pick on EVIMO2 train


def final_eval_lo(which="evimo"):
    """Score the train-picked log-odds constants on eval once, beside the default-map rows in the same run, so every
    row can be compared with the DEFAULT no-decay map."""
    import functools
    p = picks()
    kn, wn, hn = parse_rule(p["rule_new"])
    labels = {k: EVAL_LABELS[k] for k in ("now_clean", "now_fa0.02", "now_fa0.05", "now_patch", "now_patch_r0.5_f0.02")}
    g = {"none": {}, "fixed_2s": {"kind": "fixed", "half_life": 2.0}}
    g |= {f"old_k3|{ln}": {"kind": "k", "k": 3, "kwin": 0.25, "hl": 0.02, "label": s} for ln, s in labels.items()}
    g |= {f"new|{ln}": {"kind": "k", "k": kn, "kwin": wn, "hl": hn, "label": s} for ln, s in labels.items()}
    lo = {"none@lo": {}, "fixed_2s@lo": {"kind": "fixed", "half_life": 2.0},
          "conflict2@lo": {"kind": "k", "k": 1, "hl": 0.02, "label": ("conflict2", 10, 0.5)}}
    lo |= {f"new|{ln}@lo": {"kind": "k", "k": kn, "kwin": wn, "hl": hn, "label": s} for ln, s in labels.items()}
    kw = {}
    if which == "moving":
        for sd in range(5):
            lo[f"cls_new_f0.02|s{sd}@lo"] = {"kind": "k", "k": kn, "kwin": wn, "hl": hn, "label": ("cls", f"b{sd}_0.02")}
        kw = {"names": EVIMO_MOVING_EVAL, "cls_fn": functools.partial(load_cls, "evimo")}
    g |= {n: v | LO_PICK for n, v in lo.items()}
    res = run_split("evimo", None if which == "moving" else "eval", g, workers=3, tag=f"final_lo_{which}", **kw)
    (OUT / f"final_lo_{which}.json").write_text(json.dumps({"lo": LO_PICK, "per_seq": res}, indent=1, default=float))
    S = summarise(res, list(g))
    for n in g:
        print(f"{n:34s} {S[n]['removal']:.2f} / {100 * S[n]['drop']:.1f}")
