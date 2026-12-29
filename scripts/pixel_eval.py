"""G1 evaluation: segmentation metrics, the voxel map with learned per-pixel decay, H1, transfer, figure.

    PYTHONPATH=src .venv/Scripts/python scripts/pixel_eval.py seg [--drops 0,50,90]   # per-run score histograms
    PYTHONPATH=src .venv/Scripts/python scripts/pixel_eval.py geom             # map geometry cache (GT depth/poses)
    PYTHONPATH=src .venv/Scripts/python scripts/pixel_eval.py mapval [--workers 6]   # rule x threshold sweep on val_0
    PYTHONPATH=src .venv/Scripts/python scripts/pixel_eval.py mapeval [--workers 6]  # val-picked configs on eval
    PYTHONPATH=src .venv/Scripts/python scripts/pixel_eval.py buildtransfer    # EVIMO2 + M3ED window caches
    PYTHONPATH=src .venv/Scripts/python scripts/pixel_eval.py transfer         # transfer metrics (no retraining)
    PYTHONPATH=src .venv/Scripts/python scripts/pixel_eval.py report           # tables.md, metrics.json
    PYTHONPATH=src .venv/Scripts/python scripts/pixel_eval.py figure

Scoring rules (user decisions 2026-12-28): movers are objects moving now (paused = static), in labels, in the map's
GT and in its metrics. Decay rules and thresholds are picked on val_0 only: the most ghost removal with unseen
static recall at most 2 points below no decay. Equal-weight numbers (unseen static recall - ghost ratio) are
reported too.
"""

import argparse
import json
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "sim"))
import pixel_train as pt  # noqa: E402
from liquidmap import pixelnet as pn  # noqa: E402

OUT, CACHE = pt.OUT, pt.CACHE
RUNS = OUT / "runs"
FAS = (0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.2)     # val static-pixel false-alarm rates offered to the map
GROUPS = {"fast": ["eval_0", "eval_1"], "slow": ["slow_0"]}


def runs():
    return sorted(p.stem for p in RUNS.glob("*.json") if not p.stem.endswith(("_seg", "_map", "_transfer")))


def preds(run, sim, name, drop=0):
    sfx = "" if drop == 0 else f"_drop{drop}"
    return np.load(CACHE / "preds" / run / f"{sim}_{name}{sfx}.npy", mmap_mode="r")


# ---------------------------------------------------------------- segmentation (score histograms, 256 levels)
def dense_mask(sim, name, tag):
    """Moving-now GT mask at half resolution for each window (nearest 100 Hz GT frame to the window middle; a 2x2
    block is mover if >= 2 of its pixels are). Cached."""
    f = pt.cdir(sim, name, tag) / "M.npy"
    if f.exists():
        return np.load(f, mmap_mode="r")
    s = pt.seq_obj(sim, name)
    tab = pt.now_table(s, sim)
    c = pt.Cached(sim, name, tag)
    fi = np.abs(s.frame_ts[None, :] - (0.5 * (c.t0 + c.t1))[:, None]).argmin(1)
    M = np.zeros((c.n,) + pt.SHAPE, np.uint8)
    memo = {}
    for k, i in enumerate(fi):
        if i not in memo:
            m = s.mask(i)
            mv = (tab[i] == 1)[np.clip(m, 0, tab.shape[1] - 1)] & (m > 0)
            memo = {i: (mv.reshape(240, 2, 320, 2).sum((1, 3)) >= 2).astype(np.uint8)}
        M[k] = memo[i]
    np.save(f, M)
    return M


def hists(P, Y, M=None):
    """Score histograms: event pixels (pos, neg) and, with the dense mask M, all pixels (pos, neg)."""
    out = {}
    ev = Y != pn.IGNORE
    out["ev_pos"] = np.bincount(P[ev & (Y == 1)], minlength=256)
    out["ev_neg"] = np.bincount(P[ev & (Y == 0)], minlength=256)
    if M is not None:
        out["all_pos"] = np.bincount(P[M == 1], minlength=256)
        out["all_neg"] = np.bincount(P[M == 0], minlength=256)
    return out


def run_hists(run, drops=(0,)):
    f = RUNS / f"{run}_seg.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    tag = run.split("_")[1]
    for drop in drops:
        for sim, name in [("v2e", pt.VAL)] + pt.TEST:
            key = f"{sim}_{name}" + ("" if drop == 0 else f"_drop{drop}")
            if key in res:
                continue
            pf = CACHE / "preds" / run / f"{key}.npy"
            if not pf.exists():
                continue
            c = pt.Cached(sim, name, tag, drop / 100)
            P, Y = np.asarray(preds(run, sim, name, drop)), np.asarray(c.Y)
            M = np.asarray(dense_mask(sim, name, tag)) if drop == 0 else None
            res[key] = {k: v.tolist() for k, v in hists(P, Y, M).items()}
    f.write_text(json.dumps(res))
    return res


def seg_metrics(h, hv):
    """h: test histograms, hv: val histograms (thresholds). Thresholds are uint8 levels: flag = score >= thr."""
    pos, neg = np.asarray(h["ev_pos"], float), np.asarray(h["ev_neg"], float)
    vp, vn = np.asarray(hv["ev_pos"], float), np.asarray(hv["ev_neg"], float)
    tp = pos[::-1].cumsum()[::-1]          # tp[k] = # pos with score >= k
    fp = neg[::-1].cumsum()[::-1]
    P, N = pos.sum(), neg.sum()
    vtp, vfp = vp[::-1].cumsum()[::-1], vn[::-1].cumsum()[::-1]
    vf1 = 2 * vtp / (vtp + vfp + vp.sum() + 1e-9)
    thr = int(np.argmax(vf1[1:]) + 1)
    out = {"thr_f1": thr, "iou": tp[thr] / (P + fp[thr] + 1e-9), "f1": 2 * tp[thr] / (tp[thr] + fp[thr] + P + 1e-9),
           "recall_at_thr": tp[thr] / max(P, 1), "fa_at_thr": fp[thr] / max(N, 1), "n_pos": P, "n_neg": N}
    fpr, tpr = fp / max(N, 1), tp / max(P, 1)
    for a in (0.02, 0.05):   # ROC point on the test set, interpolated between levels
        out[f"recall@{a:g}"] = float(np.interp(a, fpr[::-1], tpr[::-1]))
        vt = int(np.argmax(vfp / max(vn.sum(), 1) <= a))   # val threshold at <= a static FA
        out[f"val{a:g}_recall"], out[f"val{a:g}_fa"] = tp[vt] / max(P, 1), fp[vt] / max(N, 1)
    prec = tp / np.maximum(tp + fp, 1)
    out["ap"] = float(np.sum(prec * pos) / max(P, 1))
    out["auc"] = float(-np.trapezoid(np.r_[tpr, 0], np.r_[fpr, 0]))
    if "all_pos" in h:
        ap_, an = np.asarray(h["all_pos"], float), np.asarray(h["all_neg"], float)
        atp, afp = ap_[::-1].cumsum()[::-1], an[::-1].cumsum()[::-1]
        out["all_iou"] = atp[thr] / (ap_.sum() + afp[thr] + 1e-9)
        out["all_f1"] = 2 * atp[thr] / (atp[thr] + afp[thr] + ap_.sum() + 1e-9)
        out["all_recall"], out["all_fa"] = atp[thr] / max(ap_.sum(), 1), afp[thr] / max(an.sum(), 1)
    return {k: float(v) for k, v in out.items()}


def merge(hs):
    return {k: np.sum([np.asarray(h[k]) for h in hs], 0) for k in hs[0]}


def run_seg(run, res=None, drop=0):
    res = res or json.loads((RUNS / f"{run}_seg.json").read_text())
    sfx = "" if drop == 0 else f"_drop{drop}"
    hv = res[f"v2e_{pt.VAL}"]
    out = {}
    for sim in ("v2e", "inhouse"):
        for g, names in GROUPS.items():
            ks = [f"{sim}_{n}{sfx}" for n in names]
            if all(k in res for k in ks):
                out[f"{sim}_{g}"] = seg_metrics(merge([res[k] for k in ks]), hv)
    return out


def seg(drops=(0,)):
    for r in runs():
        run_hists(r, drops)
        print(r, {k: round(v["ap"], 3) for k, v in run_seg(r).items()}, flush=True)


# ---------------------------------------------------------------- map geometry (same setup as sim_eval's map stage)
VOXEL, STRIDE, FRAME_STEP, EVAL_EVERY, MAX_DEPTH = 0.1, 4, 3, 2, 20.0
MAP_SEQS = ["val_0", "eval_0", "eval_1", "slow_0"]
FIXED_HLS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
UNION_S = 0.03            # rules a/b: OR of the windows ending in the last map period (else the latest window)


def lattice():
    v, u = np.mgrid[STRIDE // 2:480:STRIDE, STRIDE // 2:640:STRIDE]
    return u.ravel(), v.ravel()


def bounds():
    import scene as S
    return np.array([-S.W / 2 - 0.5, -S.H / 2 - 0.5, -0.3]), np.array([S.W / 2 + 0.5, S.H / 2 + 0.5, S.WALL_H + 0.5])


def geom(name):
    """Per map frame: GT geometry with the moving-now mover mask. Cached as a pickle on D:."""
    f = CACHE / "geom" / f"{name}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    import grid_noisy_oracle as gn
    from liquidmap.grid import VoxelGrid, frame_voxels, neighbours, pixel_rays
    s = pt.seq_obj("v2e", name)
    tab = pt.now_table(s, "v2e")
    rays, u, v = pixel_rays(s.K, None, s.width, s.height, STRIDE)
    assert np.array_equal((u, v), lattice())
    full = pixel_rays(s.K, None, s.width, s.height, 1)
    lo, hi = bounds()
    g0 = VoxelGrid(lo, hi, VOXEL)
    frames = []
    for k, i in enumerate(range(0, len(s.frames), FRAME_STEP)):
        depth = s.depth_m(i)
        depth[depth > MAX_DEPTH] = 0
        m = s.mask(i)
        mover = (tab[i] == 1)[np.clip(m, 0, tab.shape[1] - 1)] & (m > 0)
        allm = m > 0
        T = s.frames[i].T_wc
        fv = frame_voxels(g0, depth, mover, T, rays, u, v, full_rays=full)
        h, inv, sel = gn.lattice_hits(g0, depth, T, rays, u, v)
        assert np.array_equal(h, fv["hit"])
        cur = neighbours(g0, fv["cur_mover"]) if k % EVAL_EVERY == 0 else None
        frames.append({"ts": float(s.frame_ts[i]), "i": i, "hit": h.astype(np.int32), "hit_mover": fv["hit_mover"],
                       "free": fv["free"].astype(np.int32), "cur": None if cur is None else cur.astype(np.int32),
                       "inv": inv.astype(np.int32), "sel": sel.astype(np.int32), "gl": mover[v, u], "gl_all": allm[v, u]})
    P = np.array([fr.T_wc[:3, 3] for fr in s.frames])
    out = {"frames": frames, "shape": g0.shape, "traj": P}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out, protocol=4))
    return out


def geom_all(workers=4):
    with Pool(workers) as p:
        list(p.imap_unordered(geom, MAP_SEQS))


# ---------------------------------------------------------------- map grids
def make_grids(lo, hi):
    import grid_noisy_oracle as gn
    from liquidmap.grid import VoxelGrid

    class LooksGrid(gn.NoisyOracleGrid):
        """Rule (c): fade after k flagged *looks*, where every prediction window is one look (so short windows
        give several looks per map update), each look within gn.K_WINDOW of the previous, none unflagged between."""

        def integrate_looks(self, t, fv, cnt, any_new):
            VoxelGrid.integrate(self, t, fv)
            if not any_new:
                return
            h = fv["hit"]
            f = cnt > 0
            self.pred[h] = f
            mh = h[f]
            self.mcount[mh] = np.where(t - self.last_mhit[mh] <= gn.K_WINDOW, self.mcount[mh] + cnt[f], cnt[f])
            self.last_mhit[mh] = t
            self.mcount[h[~f]] = 0

    def build(kind, **kw):
        if kind == "plain":
            return VoxelGrid(lo, hi, VOXEL, **kw)
        if kind == "looks":
            return LooksGrid(lo, hi, VOXEL, k=3)
        return gn.NoisyOracleGrid(lo, hi, VOXEL, k={"single": 1, "k3": 3}[kind])
    return build


def window_index(t1, ts_list):
    """Per map frame: (windows for the union rule, new windows since the previous map frame)."""
    out, prev = [], -np.inf
    for ts in ts_list:
        a, b = np.searchsorted(t1, ts - UNION_S, "right"), np.searchsorted(t1, ts, "right")
        uni = np.arange(a, b) if b > a else np.arange(max(b - 1, 0), b)
        new = np.arange(np.searchsorted(t1, prev, "right"), b)
        out.append((uni, new))
        prev = ts
    return out


def lattice_flags(name, tag, run=None, thr=None, sim="v2e"):
    """[n_windows, n_lattice] bool: learned flags (score >= thr and an event within 1 half-res px) or, with run None,
    the event oracle (pixel label == mover)."""
    u, v = lattice()
    c = pt.Cached(sim, name, tag)
    if run is None:
        return np.asarray(c.Y)[:, v // 2, u // 2] == 1, c.t1
    ev = (np.asarray(c.X[:, 0]) > 0) | (np.asarray(c.X[:, 1]) > 0)
    near = ev.copy()
    near[:, 1:] |= ev[:, :-1]
    near[:, :-1] |= ev[:, 1:]
    ev = near.copy()
    near[:, :, 1:] |= ev[:, :, :-1]
    near[:, :, :-1] |= ev[:, :, 1:]
    P = np.asarray(preds(run, sim, name))[:, v // 2, u // 2]
    return {t: (P >= t) & near[:, v // 2, u // 2] for t in np.atleast_1d(thr)}, c.t1


def patch_gt(fr):
    """Perfect 20 px patches on the lattice: a patch is mover if >= 50% of its valid-depth lattice pixels are
    (5x5 lattice pixels per patch; A6's rule, evaluated on the stride-4 lattice)."""
    valid = np.zeros(len(fr["gl"]), bool)
    valid[fr["sel"]] = True
    nv = valid.reshape(24, 5, 32, 5).sum((1, 3))
    nm = (valid & fr["gl"]).reshape(24, 5, 32, 5).sum((1, 3))
    pm = (nm >= 0.5 * nv) & (nv > 0)
    return np.kron(pm, np.ones((5, 5), bool)).ravel()


def old_patch_flags(name, seed, fas):
    """The sim_v2e patch classifier (its validation-picked arm, CfC, 20 px / 50 ms) as a map source, thresholds at
    `fas` static moving-now patch false alarms on val_0 (as sim_eval.patch_flags does). -> ({fa: F [n_win, n_lat]}, t1)."""
    import os
    os.environ.update(LIQUIDSIM_ROOT=pt.SIMS["v2e"], LIQUIDSIM_CACHE="D:/datasets/liquidmap_cache/sim_v2e", LIQUIDSIM_OUT="results/sim_v2e")
    import sim_eval as se
    from liquidmap.phase1_baselines import window_bounds
    arm = se.best_arm()
    r = dict(np.load(se.OUT / "runs" / f"{arm}_s{seed}.npz")) | dict(np.load(se.OUT / "runs" / f"{arm}_s{seed}_test.npz"))
    vs, vl = r["val_score"], se.now_label(se.VAL)
    z = se.d2.load(name, 0.0)
    sc = vs if name == se.VAL else r[f"score/00/{name}"]
    wb = window_bounds(pt.seq_obj("v2e", name))
    u, v = lattice()
    lat_patch = (v // 20) * 32 + u // 20
    out = {}
    for fa in fas:
        thr = float(np.quantile(vs[vl == 0], 1 - fa))
        F = np.zeros((len(wb), 24 * 32), bool)
        keep = sc > thr
        F[z["window"][keep], z["patch"][keep]] = True
        out[fa] = F[:, lat_patch]
    return out, wb[:, 1]


def run_map(name, configs, keep=()):
    """configs: {key: (kind, params, source)}; source None (no flags), 'gt' (pixel oracle), 'patchgt', or
    (flags [N, L], t1). Returns {key: summary} (and the final grids named in keep, plus the geometry)."""
    import grid_noisy_oracle as gn
    from liquidmap.grid import metrics
    G = geom(name)
    lo, hi = bounds()
    build = make_grids(lo, hi)
    grids = {k: build(kind, **prm) for k, (kind, prm, src) in configs.items()}
    ts_list = [fr["ts"] for fr in G["frames"]]
    widx = {id(src[0]): window_index(src[1], ts_list) for _, _, src in configs.values() if isinstance(src, tuple)}
    series = {k: [] for k in configs}
    for j, fr in enumerate(G["frames"]):
        fv = {"hit": fr["hit"].astype(np.int64), "hit_mover": fr["hit_mover"], "free": fr["free"].astype(np.int64)}
        inv, sel = fr["inv"], fr["sel"]
        for k, (kind, prm, src) in configs.items():
            g = grids[k]
            if kind == "plain":
                g.integrate(fr["ts"], fv)
            elif isinstance(src, str) and src == "gt":
                g.integrate(fr["ts"], fv, gn.hit_flags(len(fv["hit"]), inv, sel, fr["gl"]))
            elif isinstance(src, str) and src == "patchgt":
                g.integrate(fr["ts"], fv, gn.hit_flags(len(fv["hit"]), inv, sel, patch_gt(fr)))
            else:
                F, _ = src
                uni, new = widx[id(F)][j]
                if kind == "looks":
                    cnt_l = F[new].sum(0)
                    cnt = np.zeros(len(fv["hit"]), np.int16)
                    np.maximum.at(cnt, inv, cnt_l[sel].astype(np.int16))
                    g.integrate_looks(fr["ts"], fv, cnt, len(new) > 0)
                else:
                    g.integrate(fr["ts"], fv, gn.hit_flags(len(fv["hit"]), inv, sel, F[uni].any(0)))
            if fr["cur"] is not None:
                series[k].append(metrics(g, fv, fr["ts"], fr["cur"].astype(np.int64)) | {"cur": len(fr["cur"])})
    out = {}
    for k, ss in series.items():
        m = {mm: float(np.nanmean([s[mm] for s in ss])) for mm in ("ghost_ratio", "ghost", "cur", "static_recall_unseen", "static_recall", "occupied")}
        m["ghost_per_mover"] = m["ghost"] / max(m["cur"], 1)
        m["objective"] = m["static_recall_unseen"] - m["ghost_ratio"]
        out[k] = m
    if keep:
        return out, {k: grids[k] for k in keep}, G
    return out


def base_configs(name, oracle_event_tags=()):
    cfg = {"none": ("plain", {}, None)} | {f"fixed_{h:g}s": ("plain", {"half_life": h}, None) for h in FIXED_HLS}
    cfg |= {f"oracle_{r}": (r, {}, "gt") for r in ("single", "k3")}
    cfg |= {f"patchoracle_{r}": (r, {}, "patchgt") for r in ("single", "k3")}
    for tag in oracle_event_tags:
        src = lattice_flags(name, tag)
        cfg |= {f"evoracle_{tag}_{r}": (r, {}, src) for r in ("single", "k3", "looks")}
    return cfg


def val_thresholds(run):
    """uint8 levels giving each FAS static-pixel false-alarm rate on val (event pixels)."""
    h = json.loads((RUNS / f"{run}_seg.json").read_text())[f"v2e_{pt.VAL}"]
    vn = np.asarray(h["ev_neg"], float)
    fa = vn[::-1].cumsum()[::-1] / vn.sum()
    return {a: int(np.argmax(fa <= a)) for a in FAS}


def _map_job(a):
    name, kind, payload = a
    tic = time.time()
    if kind == "base":
        res = run_map(name, base_configs(name, payload))
        key = f"base_{name}"
    elif kind == "patch":   # payload: (seed, [(rule, fa)])
        seed, sel = payload
        Fs, t1 = old_patch_flags(name, seed, sorted({fa for _, fa in sel}))
        res = run_map(name, {f"{rule}@{fa:g}": (rule, {}, (Fs[fa], t1)) for rule, fa in sel})
        key = f"patchcls_s{seed}_{name}"
    else:   # payload: (run, {(rule, fa): thr})
        run, sel = payload
        tag = run.split("_")[1]
        thrs = sorted(set(sel.values()))
        Fs, t1 = lattice_flags(name, tag, run, thrs)
        cfg = {f"{rule}@{fa:g}": (rule, {}, (Fs[t], t1)) for (rule, fa), t in sel.items()}
        res = run_map(name, cfg)
        key = f"{run}_{name}"
    (OUT / "map" / f"{key}.json").write_text(json.dumps(res, indent=1))
    print(key, f"{time.time() - tic:.0f}s", flush=True)
    return key


RULES = ("single", "k3", "looks")
PATCH_FAS = (0.02, 0.05, 0.1, 0.2)
ARMS, TAGS = ("gru", "cfc", "ff"), ("w5", "w10", "w20", "w50", "n")


def map_jobs(name, sel_fn, done_ok=True):
    jobs = []
    for r in runs():
        if (OUT / "map" / f"{r}_{name}.json").exists() and done_ok:
            continue
        if not (RUNS / f"{r}_seg.json").exists():
            continue
        sel = sel_fn(r)
        if sel:
            jobs.append((name, "run", (r, sel)))
    return jobs


def mapval(workers):
    (OUT / "map").mkdir(parents=True, exist_ok=True)
    jobs = [] if (OUT / "map" / "base_val_0.json").exists() else [("val_0", "base", TAGS)]

    def sel(r):
        th = val_thresholds(r)
        return {(rule, fa): th[fa] for rule in RULES for fa in FAS}
    jobs += map_jobs("val_0", sel)
    jobs += [("val_0", "patch", (sd, [(rule, fa) for rule in RULES for fa in PATCH_FAS])) for sd in range(5)
             if not (OUT / "map" / f"patchcls_s{sd}_val_0.json").exists()]
    with Pool(workers) as p:
        list(p.imap_unordered(_map_job, jobs))


def ok_static(m, none, tol=0.02):
    return none["static_recall_unseen"] - m["static_recall_unseen"] <= tol


def removal(m, none):
    return 1 - m["ghost_per_mover"] / max(none["ghost_per_mover"], 1e-9)


def pick(res, none, keys):
    """Most ghost removal among keys with static recall <= 2 points below no decay; None if none qualifies."""
    okk = [k for k in keys if ok_static(res[k], none)]
    return max(okk, key=lambda k: removal(res[k], none)) if okk else None


def val_picks(run):
    """{'best': key, rule: key} picked on val_0 (rule@fa keys). run may be 'patchcls_s<seed>'."""
    res = json.loads((OUT / "map" / f"{run}_val_0.json").read_text())
    none = json.loads((OUT / "map" / "base_val_0.json").read_text())["none"]
    out = {rule: pick(res, none, [k for k in res if k.startswith(rule + "@")]) for rule in RULES}
    out["best"] = pick(res, none, list(res))
    return out


def mapeval(workers, names=("eval_0", "eval_1")):
    jobs = [(n, "base", TAGS) for n in names if not (OUT / "map" / f"base_{n}.json").exists()]

    def sel(r):
        if not (OUT / "map" / f"{r}_val_0.json").exists():
            return None
        th = val_thresholds(r)
        pk = val_picks(r)
        return {(k.split("@")[0], float(k.split("@")[1])): th[float(k.split("@")[1])] for k in set(v for v in pk.values() if v)}
    for n in names:
        jobs += map_jobs(n, sel)
        for sd in range(5):
            if (OUT / "map" / f"patchcls_s{sd}_val_0.json").exists() and not (OUT / "map" / f"patchcls_s{sd}_{n}.json").exists():
                pk = val_picks(f"patchcls_s{sd}")
                jobs.append((n, "patch", (sd, sorted({(k.split("@")[0], float(k.split("@")[1])) for k in pk.values() if k}))))
    with Pool(workers) as p:
        list(p.imap_unordered(_map_job, jobs))


# ---------------------------------------------------------------- transfer: EVIMO2 moving-eval, M3ED fast_flight_1
EV_D = "D:/datasets/evimo2/npz/left_camera"
EVIMO = {"scene13_dyn_test_05": f"{EV_D}/imo/eval/scene13_dyn_test_05_000000",
         "scene16_d_dyn_test_01": f"{EV_D}/imo_ll/eval/scene16_d_dyn_test_01_000001",
         "scene16_d_dyn_test_04": f"{EV_D}/imo_ll/eval/scene16_d_dyn_test_04_000000"}
EVIMO_VAL = {"scene13_dyn_test_01": f"{EV_D}/imo/train/scene13_dyn_test_01_000000"}   # phase1_now's val sequence


def write_generic(d, bounds, get, shape, bin_, G, patch=None):
    """get(i) -> (t, x, y, p, lab) for window i. patch: optional (rows, cols) of 20 px patches -> also stores per-window
    patch counts (labelled, mover-now) for the patch-equivalent protocol."""
    import os
    d.mkdir(parents=True, exist_ok=True)
    N = len(bounds)
    X = np.lib.format.open_memmap(d / "X.tmp.npy", "w+", np.float16, (N, 4) + shape)
    Y = np.lib.format.open_memmap(d / "Y.tmp.npy", "w+", np.uint8, (N,) + shape)
    nev = np.zeros(N, np.int64)
    pc = np.zeros((N, 2, patch[0] * patch[1]), np.int32) if patch else None
    for i, (t0, t1) in enumerate(bounds):
        t, x, y, p, lab = get(i)
        X[i], Y[i] = pn.window_features(t, x, y, p, t0, t1, shape, bin_, lab)
        nev[i] = len(t)
        if patch:
            pid = (y // 20) * patch[1] + x // 20
            pc[i, 0] = np.bincount(pid[lab >= 0], minlength=pc.shape[2])
            pc[i, 1] = np.bincount(pid[lab == 1], minlength=pc.shape[2])
    X.flush(), Y.flush()
    del X, Y
    np.savez(d / "meta.npz", t0=bounds[:, 0], t1=bounds[:, 1], g=G, nev=nev, **({"patch": pc} if patch else {}))
    os.replace(d / "X.tmp.npy", d / "X.npy")
    os.replace(d / "Y.tmp.npy", d / "Y.npy")


def evimo_build(a):
    """EVIMO2 window caches with "moving now" per-event labels: mover-object events are 1 if the object moves >= 2 px
    on its own over the 50 ms centred on the nearest GT frame, 0 if it is paused, -1 if unknown or > 25 ms from a GT
    frame; all other events 0."""
    name, path, tags = a
    from liquidmap.evimo import Sequence
    from liquidmap.moving_now import NOW_PX, object_indep_px
    from liquidmap.phase1_baselines import IMU_DT, R_CI, events, undistort_lut
    s = Sequence(path)
    lut = undistort_lut(s)
    near = lambda tq: int(np.argmin(np.abs(s.frame_ts - tq)))  # noqa: E731
    nowc = {}

    def now_ids(fi):
        if fi not in nowc:
            ts = s.frame_ts[fi]
            nowc[fi] = {o: v >= NOW_PX for o, (v, _) in object_indep_px(s, fi, near(ts - 0.025), near(ts + 0.025), lut).items()}
        return nowc[fi]
    t_first, t_last = float(s.t[0]), float(s.t[-1])
    for tag in tags:
        d = CACHE / "evimo" / name / tag
        if (d / "Y.npy").exists():
            continue
        w = pt.WINDOWS[tag]
        t0 = t_first + w * np.arange(int((t_last - t_first) // w))
        bounds = np.stack([t0, t0 + w], 1)

        def get(i):
            t, x, y, p = events(s, *bounds[i])
            fi = int(np.clip(np.searchsorted(s.frame_ts, bounds[i].mean()), 1, len(s.frame_ts) - 1))
            fi = fi - 1 if abs(s.frame_ts[fi - 1] - bounds[i].mean()) < abs(s.frame_ts[fi] - bounds[i].mean()) else fi
            lab = np.zeros(len(t), np.int8)
            if abs(s.frame_ts[fi] - bounds[i].mean()) > 0.025:
                lab[:] = -1
            else:
                oid = s.mask(fi)[y, x]
                nw = now_ids(fi)
                for o in s.movers:
                    lab[oid == o] = (1 if nw[o] else 0) if o in nw else -1
            return t, x, y, p, lab
        G = pn.global_features(s.gyro_at(bounds.mean(1) + IMU_DT) @ R_CI.T, bounds[:, 1] - bounds[:, 0], s.K[0, 0], s.K[1, 1])
        write_generic(d, bounds, get, pt.SHAPE, 2, G, patch=(24, 32))
        print("evimo", name, tag, flush=True)


M3ED_BIN = 4                # 1280x720 -> 320x180 (results/m3ed bins 2x to 640x360; this is half of that)


def m3ed_target_density(tag):
    """Median events per half-res pixel per window on v2e train (the rate-matching target)."""
    nev = np.concatenate([pt.Cached("v2e", n, tag).nev for n in pt.TRAIN])
    return float(np.median(nev)) / (pt.SHAPE[0] * pt.SHAPE[1])


def m3ed_build(tag, variant):
    from liquidmap.m3ed import Sequence
    s = Sequence()
    d = CACHE / "m3ed" / variant / tag
    if (d / "Y.npy").exists():
        return
    w = pt.WINDOWS[tag]
    first = int(np.searchsorted(s.frame_ts, max(s.frame_ts[0], s.sem_ts[0]) + 0.05))   # results/m3ed's windows
    t1 = s.frame_ts[first:]
    bounds = np.stack([t1 - w, t1], 1)
    shape = (s.height // M3ED_BIN, s.width // M3ED_BIN)
    target = m3ed_target_density(tag) * shape[0] * shape[1]

    def get(i):
        t, x, y, p = s.events(*bounds[i])
        lab = s.candidate_mask(bounds[i].mean())[y, x]
        if variant == "matched" and len(t) > target:   # label-free thinning to the sim train event density
            k = np.random.default_rng(i).random(len(t)) < target / len(t)
            t, x, y, p, lab = t[k], x[k], y[k], p[k], lab[k]
        return t, x, y, p, lab
    G = pn.global_features(s.gyro_at(bounds.mean(1)), bounds[:, 1] - bounds[:, 0], s.K[0, 0], s.K[1, 1], M3ED_BIN)
    write_generic(d, bounds, get, shape, M3ED_BIN, G)
    print("m3ed", variant, tag, flush=True)


def build_transfer(tags, workers=4, m3ed=True):
    jobs = [(n, p, tags) for n, p in (EVIMO | EVIMO_VAL).items()]
    with Pool(workers) as pool:
        list(pool.imap_unordered(evimo_build, jobs))
    if m3ed:
        for tag in tags:
            for var in ("raw", "matched"):
                m3ed_build(tag, var)


def _level_hist(P, Y):
    ev = Y != pn.IGNORE
    return np.bincount(P[ev & (Y == 1)], minlength=256).astype(float), np.bincount(P[ev & (Y == 0)], minlength=256).astype(float)


def _roc(pos, neg):
    tp, fp = pos[::-1].cumsum()[::-1], neg[::-1].cumsum()[::-1]
    return tp, fp, tp / max(pos.sum(), 1), fp / max(neg.sum(), 1)


def window_auc(score, label, window):
    """Mean over windows (with both classes) of the AUC among that window's patches (ties count half)."""
    from scipy.stats import rankdata
    out = []
    for w in np.unique(window):
        m = window == w
        y, s = label[m], score[m]
        npos, nneg = (y == 1).sum(), (y == 0).sum()
        if npos and nneg:
            r = rankdata(s)
            out.append((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    return float(np.mean(out)) if out else np.nan


def evimo_patches(run, name, tag):
    """Patch-equivalent protocol: 20 px patches per 50 ms window; score = mean probability over the patch's event
    pixels, averaged over the model windows inside the 50 ms; label from per-event moving-now counts (>= 20 labelled
    events, >= 50% movers). -> (score, label, window)."""
    c = pt.Cached("evimo", name, tag)
    pc = np.load(pt.cdir("evimo", name, tag) / "meta.npz")["patch"]
    P = (np.asarray(preds(run, "evimo", name)).astype(np.float32) / 255) ** 2
    ev = ((np.asarray(c.X[:, 0]) > 0) | (np.asarray(c.X[:, 1]) > 0)).astype(np.float32)
    num = (P * ev).reshape(c.n, 24, 10, 32, 10).sum((2, 4)).reshape(c.n, -1)
    den = ev.reshape(c.n, 24, 10, 32, 10).sum((2, 4)).reshape(c.n, -1)
    k = ((c.t0 - c.t0[0]) // 0.05 + 1e-9).astype(int)
    nw = k.max() + 1
    S, D, NL, NM = (np.zeros((nw, 768)) for _ in range(4))
    for a, b, dst in ((num, None, S), (den, None, D)):
        np.add.at(dst, k, a)
    np.add.at(NL, k, pc[:, 0])
    np.add.at(NM, k, pc[:, 1])
    keep = NL >= 20
    score = np.where(D > 0, S / np.maximum(D, 1), 0)
    lab = (NM >= 0.5 * NL).astype(int)
    win = np.repeat(np.arange(nw)[:, None], 768, 1)
    return score[keep], lab[keep], win[keep]


def transfer(runs_list):
    """EVIMO2 moving-eval and M3ED fast_flight_1, no retraining. Writes runs/<run>_transfer.json."""
    for run in runs_list:
        f = RUNS / f"{run}_transfer.json"
        if f.exists():
            continue
        tag = run.split("_")[1]
        which = [("evimo", n) for n in list(EVIMO) + list(EVIMO_VAL)] + [("m3ed", v) for v in ("raw", "matched")
                                                                         if (pt.cdir("m3ed", v, tag) / "Y.npy").exists()]
        missing = [w for w in which if not (CACHE / "preds" / run / f"{w[0]}_{w[1]}.npy").exists()]
        if missing:
            pt.predict_all(pt.load_model(run), run, tag, "cuda", 0.0, missing)
        seg = json.loads((RUNS / f"{run}_seg.json").read_text())
        sim_thr = run_seg(run, seg)["v2e_fast"]
        hv = seg[f"v2e_{pt.VAL}"]
        vn = np.asarray(hv["ev_neg"], float)
        vfa = vn[::-1].cumsum()[::-1] / vn.sum()
        thrs = {"sim_f1": int(sim_thr["thr_f1"]), "sim_fa2": int(np.argmax(vfa <= 0.02)), "sim_fa5": int(np.argmax(vfa <= 0.05))}
        res = {"thr": thrs}
        # EVIMO2
        H = {}
        for name in list(EVIMO) + list(EVIMO_VAL):
            c = pt.Cached("evimo", name, tag)
            H[name] = _level_hist(np.asarray(preds(run, "evimo", name)), np.asarray(c.Y))
        vp, vneg = H[list(EVIMO_VAL)[0]]
        vtp, vfp, _, _ = _roc(vp, vneg)
        thrs_ev = dict(thrs, evimo_f1=int(np.argmax((2 * vtp / (vtp + vfp + vp.sum() + 1e-9))[1:]) + 1))
        pos = np.sum([H[n][0] for n in EVIMO], 0)
        neg = np.sum([H[n][1] for n in EVIMO], 0)
        tp, fp, tpr, fpr = _roc(pos, neg)
        ev = {"n_pos": pos.sum(), "n_neg": neg.sum(), "auc": float(-np.trapezoid(np.r_[tpr, 0], np.r_[fpr, 0])),
              "ap": float(np.sum(tp / np.maximum(tp + fp, 1) * pos) / max(pos.sum(), 1)),
              "recall@0.02": float(np.interp(0.02, fpr[::-1], tpr[::-1])), "iou_best_thr_on_eval": float(np.max(tp / (pos.sum() + fp + 1e-9)))}
        for k, t in thrs_ev.items():
            ev[f"iou@{k}"] = float(tp[t] / (pos.sum() + fp[t] + 1e-9))
            ev[f"recall@{k}"], ev[f"fa@{k}"] = float(tpr[t]), float(fpr[t])
        sc, lb, wn = zip(*[evimo_patches(run, n, tag) for n in EVIMO])
        off = np.cumsum([0] + [w.max() + 1 for w in wn[:-1]])
        sc, lb, wn = np.concatenate(sc), np.concatenate(lb), np.concatenate([w + o for w, o in zip(wn, off)])
        ev["patch_window_auc"] = window_auc(sc, lb, wn)
        pp, pn_ = sc[lb == 1], sc[lb == 0]
        ev["patch_recall@0.02"] = float((pp > np.quantile(pn_, 0.98)).mean()) if len(pp) else np.nan
        ev["patch_n_pos"], ev["patch_n_neg"] = int(len(pp)), int(len(pn_))
        res["evimo"] = ev
        # M3ED
        for var in ("raw", "matched"):
            pf = CACHE / "preds" / run / f"m3ed_{var}.npy"
            if not pf.exists():
                continue
            c = pt.Cached("m3ed", var, tag)
            P, Y = np.asarray(preds(run, "m3ed", var)), np.asarray(c.Y)
            cand, stat = _level_hist(P, Y)
            _, _, ctpr, sfpr = _roc(cand, stat)
            res[f"m3ed_{var}"] = {"n_static": stat.sum(), "n_cand": cand.sum(), "auc_cand_vs_static": float(-np.trapezoid(np.r_[ctpr, 0], np.r_[sfpr, 0]))} \
                | {f"static_fa@{k}": float(sfpr[t]) for k, t in thrs.items()} | {f"cand_flag@{k}": float(ctpr[t]) for k, t in thrs.items()} \
                | {f"sim_eval_fa@{k}": v for k, v in (("sim_f1", sim_thr["fa_at_thr"]), ("sim_fa2", sim_thr["val0.02_fa"]), ("sim_fa5", sim_thr["val0.05_fa"]))}
        f.write_text(json.dumps(res, indent=1))
        print("transfer", run, json.dumps({k: {a: round(b, 3) for a, b in v.items() if isinstance(b, float)} for k, v in res.items() if k != "thr"}), flush=True)


def transfer_table(tag):
    L = [f"## Transfer (window {tag}, no retraining; mean ± seed std)", ""]
    R = {}
    for arm in ARMS:
        rs = [json.loads((RUNS / f"{r}_transfer.json").read_text()) for r in runs() if r.startswith(f"{arm}_{tag}_s") and (RUNS / f"{r}_transfer.json").exists()]
        if rs:
            R[arm] = rs
    cols = [("auc", "event-pixel AUC"), ("ap", "AP"), ("recall@0.02", "recall@2% FA"), ("iou@sim_f1", "IoU @ sim-val thr"),
            ("iou@evimo_f1", "IoU @ EVIMO2-val thr"), ("iou_best_thr_on_eval", "IoU @ best eval thr (oracle)"),
            ("patch_window_auc", "patch within-window AUC"), ("patch_recall@0.02", "patch recall@2%")]
    L += ["**EVIMO2 moving-eval** (3 sequences, moving-now labels, paused movers = static)", "",
          "| arm | seeds | " + " | ".join(c[1] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for arm, rs in R.items():
        L.append(f"| {ARM_NAME[arm]} | {len(rs)} | " + " | ".join(ms([r["evimo"][c] for r in rs]) for c, _ in cols) + " |")
    for var in ("raw", "matched"):
        cols = [("static_fa@sim_f1", "static FA @ sim-val F1 thr"), ("sim_eval_fa@sim_f1", "sim eval FA @ same"), ("static_fa@sim_fa2", "static FA @ sim-val 2%"),
                ("sim_eval_fa@sim_fa2", "sim eval FA @ same"), ("static_fa@sim_fa5", "static FA @ sim-val 5%"), ("sim_eval_fa@sim_fa5", "sim eval FA @ same"),
                ("cand_flag@sim_fa5", "candidate px flagged @ 5%"), ("auc_cand_vs_static", "AUC candidate vs static")]
        rows = [(arm, rs) for arm, rs in R.items() if f"m3ed_{var}" in rs[0]]
        if rows:
            L += ["", f"**M3ED fast_flight_1, {var} events** (static event pixels = not car/person)", "",
                  "| arm | seeds | " + " | ".join(c[1] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
            for arm, rs in rows:
                L.append(f"| {ARM_NAME[arm]} | {len(rs)} | " + " | ".join(ms([r[f"m3ed_{var}"][c] for r in rs]) for c, _ in cols) + " |")
    (OUT / "transfer.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L).encode("ascii", "replace").decode())


# ---------------------------------------------------------------- headline pick (val only) and figure
def val_removal(run):
    """Ghost removal on val_0 of the run's val-picked config (0 if nothing meets the static constraint)."""
    k = val_picks(run)["best"]
    if k is None:
        return 0.0
    none = load_map("base_val_0")["none"]
    return removal(load_map(f"{run}_val_0")[k], none)


def headline():
    """(arm, tag) with the best mean val_0 ghost removal under the static constraint; also the best tag per arm."""
    score = {}
    for r in runs():
        if load_map(f"{r}_val_0") is not None:
            arm, tag, _ = r.split("_")
            score.setdefault((arm, tag), []).append(val_removal(r))
    mean = {k: float(np.mean(v)) for k, v in score.items()}
    return max(mean, key=mean.get), mean


def figure(run=None, name="eval_0"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if run is None:
        (arm, tag), _ = headline()
        cands = [r for r in runs() if r.startswith(f"{arm}_{tag}_s") and load_map(f"{r}_val_0")]
        run = max(cands, key=val_removal)
    tag = run.split("_")[1]
    key = val_picks(run)["best"]
    rule, fa = key.split("@")
    thr = val_thresholds(run)[float(fa)]
    c = pt.Cached("v2e", name, tag)
    Y = np.asarray(c.Y)
    i = int(np.argmax((Y == 1).sum((1, 2))))
    P = np.asarray(preds(run, "v2e", name)[i])
    X = np.asarray(c.X[i]).astype(np.float32)
    Fs, t1 = lattice_flags(name, tag, run, [thr])
    res, grids, G = run_map(name, {"none": ("plain", {}, None), "oracle_k3": ("k3", {}, "gt"),
                                   "learned": (rule, {}, (Fs[thr], t1))}, keep=("none", "oracle_k3", "learned"))
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    ev = np.expm1(X[0]) + np.expm1(X[1])
    ax[0, 0].imshow(np.log1p(ev), cmap="gray")
    ax[0, 0].set_title(f"{name}: {tag} window at t = {c.t1[i]:.3f} s, log event count")
    lab = np.full(Y[i].shape + (3,), 1.0)
    lab[Y[i] == 0] = (0.6, 0.6, 0.6)
    lab[Y[i] == 1] = (0.85, 0.1, 0.1)
    ax[0, 1].imshow(lab)
    ax[0, 1].set_title("GT per-pixel label (red moving now, grey static events)")
    pm = (P >= thr) & (Y[i] != pn.IGNORE)
    im = np.full(Y[i].shape + (3,), 1.0)
    im[(Y[i] != pn.IGNORE)] = (0.8, 0.8, 0.8)
    im[pm & (Y[i] == 1)] = (0.1, 0.6, 0.1)
    im[pm & (Y[i] == 0)] = (0.9, 0.5, 0.0)
    im[~pm & (Y[i] == 1)] = (0.85, 0.1, 0.1)
    ax[0, 2].imshow(im)
    ax[0, 2].set_title(f"{run} at val {float(fa):.0%} FA thr: green hit, orange FA, red miss")
    fr = G["frames"][-1] if G["frames"][-1]["cur"] is not None else G["frames"][-2]
    cur = np.zeros(int(np.prod(G["shape"])), bool)
    cur[fr["cur"]] = True
    for a, (k, lab_) in zip(ax[1], [("none", "no decay"), ("oracle_k3", "oracle pixel k3"), ("learned", f"learned {rule}")]):
        g = grids[k]
        occ = g.occupied().reshape(G["shape"])
        ghost = (g.occupied() & g.mover & ~cur).reshape(G["shape"])
        z0, z1 = int((0.3 + 0.3) / VOXEL), int((2.5 + 0.3) / VOXEL)
        o2, g2 = occ[:, :, z0:z1].any(2).T, ghost[:, :, z0:z1].any(2).T
        img = np.ones(o2.shape + (3,))
        img[o2] = (0.55, 0.55, 0.55)
        img[g2] = (0.9, 0.1, 0.1)
        lo, hi = bounds()
        a.imshow(img, origin="lower", extent=(lo[0], hi[0], lo[1], hi[1]))
        a.plot(G["traj"][:, 0], G["traj"][:, 1], "k-", lw=0.8)
        r = res[k]
        a.set_title(f"{lab_}: {r['ghost_per_mover']:.2f} ghosts/mover voxel, unseen static recall {r['static_recall_unseen']:.3f}")
    fig.tight_layout()
    fig.savefig(OUT / "figure.png", dpi=110)
    print("figure", run, key, i, {k: round(v["ghost_per_mover"], 3) for k, v in res.items()})


# ---------------------------------------------------------------- report
ARM_NAME = {"gru": "ConvGRU", "cfc": "ConvCfC", "ff": "no recurrence"}


def welch(x, y, rng=None, n_boot=10000):
    from scipy.stats import t as tdist
    rng = rng or np.random.default_rng(0)
    x, y = np.asarray(x, float), np.asarray(y, float)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    t = (x.mean() - y.mean()) / np.sqrt(vx + vy + 1e-30)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1) + 1e-30)
    boot = rng.choice(x, (n_boot, len(x))).mean(1) - rng.choice(y, (n_boot, len(y))).mean(1)
    return {"diff": float(x.mean() - y.mean()), "p": float(2 * tdist.sf(abs(t), df)),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def ms(v, f="{:.3f}"):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return "–"
    return (f + " ± " + f).format(np.mean(v), np.std(v)) if len(v) > 1 else f.format(v[0])


def collect_seg(drop=0):
    out = {}
    for r in runs():
        f = RUNS / f"{r}_seg.json"
        if not f.exists():
            continue
        res = json.loads(f.read_text())
        if drop and f"v2e_eval_0_drop{drop}" not in res:
            continue
        arm, tag, sd = r.split("_")
        out.setdefault((arm, tag), {})[int(sd[1:])] = run_seg(r, res, drop)
    return out


def seg_table(S, group, cols):
    lines = ["| arm | window | seeds | " + " | ".join(c[1] for c in cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for tag in TAGS:
        for arm in ARMS:
            if (arm, tag) not in S:
                continue
            per = [v[group] for v in S[(arm, tag)].values() if group in v]
            lines.append(f"| {ARM_NAME[arm]} | {tag} | {len(per)} | " + " | ".join(ms([p[c[0]] for p in per]) for c in cols) + " |")
    return lines


def load_map(key):
    f = OUT / "map" / f"{key}.json"
    return json.loads(f.read_text()) if f.exists() else None


def map_rows(names=("eval_0", "eval_1")):
    """Rows: (label, {name: [(removal, static drop, objective delta, ghost/mover, unseen recall)] over seeds}, picks)."""
    base = {n: load_map(f"base_{n}") for n in tuple(names) + ("val_0",)}
    rows = []

    def cell(m, none):
        return (removal(m, none), none["static_recall_unseen"] - m["static_recall_unseen"], m["objective"] - none["objective"],
                m["ghost_per_mover"], m["static_recall_unseen"])
    bv = base["val_0"]
    fixed_pick = pick(bv, bv["none"], [k for k in bv if k.startswith("fixed_")])
    fixed = [("none", "no decay"), ("fixed_2s", "fixed 2 s (results/sim's pick)")]
    if fixed_pick:
        fixed.append((fixed_pick, f"fixed, val-picked ({fixed_pick})"))
    for k, lab in fixed + [("oracle_single", "oracle pixel, single-hit"), ("oracle_k3", "oracle pixel, k3"),
                           ("patchoracle_single", "perfect 20 px patches, single-hit"), ("patchoracle_k3", "perfect 20 px patches, k3")]:
        rows.append((lab, {n: [cell(base[n][k], base[n]["none"])] for n in names}, None))
    for tag in TAGS:
        for rule in RULES:
            k = f"evoracle_{tag}_{rule}"
            if k in base[names[0]]:
                rows.append((f"event oracle {tag}, {rule}", {n: [cell(base[n][k], base[n]["none"])] for n in names}, None))

    def picked(prefixes, label):
        for which in ("best",) + RULES:
            vals, picks = {n: [] for n in names}, []
            for pre in prefixes:
                if load_map(f"{pre}_val_0") is None:
                    continue
                k = val_picks(pre)[which]
                picks.append(k)
                for n in names:
                    m = load_map(f"{pre}_{n}")
                    if k is None:
                        vals[n].append(cell(base[n]["none"], base[n]["none"]))
                    elif m is not None and k in m:
                        vals[n].append(cell(m[k], base[n]["none"]))
            if picks:
                rows.append((f"{label}, {'val-picked rule' if which == 'best' else which}", vals, picks))
    picked([f"patchcls_s{sd}" for sd in range(5)], "patch classifier (sim_v2e CfC, 20 px / 50 ms)")
    for tag in TAGS:
        for arm in ARMS:
            rs = [r for r in runs() if r.startswith(f"{arm}_{tag}_s")]
            if rs:
                picked(rs, f"{ARM_NAME[arm]} {tag}")
    return rows


def map_table(rows, names=("eval_0", "eval_1")):
    from collections import Counter
    lines = ["| decay | " + " | ".join(f"{n}: ghosts removed / static drop (pts) / ghosts per mover" for n in names)
             + " | equal-weight Δ (mean) | val picks |", "|---|" + "---|" * (len(names) + 2)]
    for lab, vals, picks in rows:
        cells = []
        for n in names:
            if not vals[n]:
                cells.append("–")
                continue
            v = np.array(vals[n])
            sd = f" ± {np.std(v[:, 0]) * 100:.0f}" if len(v) > 1 else ""
            cells.append(f"{np.mean(v[:, 0]) * 100:.0f}%{sd} / {np.mean(v[:, 1]) * 100:+.1f} / {np.mean(v[:, 3]):.3f}")
        have = [n for n in names if vals[n]]
        eq = np.mean([np.mean(np.array(vals[n])[:, 2]) for n in have]) if have else np.nan
        pk = ", ".join(f"{k}×{c}" for k, c in Counter(str(p) for p in picks).most_common()) if picks else ""
        lines.append(f"| {lab} | " + " | ".join(cells) + f" | {eq:+.4f} | {pk} |")
    return lines


def report():
    S = collect_seg()
    L = ["# G1 tables (generated by `scripts/pixel_eval.py report`)", ""]
    cols = [("ap", "AP"), ("auc", "AUC"), ("iou", "IoU"), ("f1", "F1"), ("recall@0.02", "recall@2% FA"), ("recall@0.05", "recall@5% FA"),
            ("val0.05_recall", "recall at val 5% thr"), ("val0.05_fa", "FA at val 5% thr"), ("all_iou", "all-pixel IoU"), ("all_recall", "all-pixel recall")]
    for g in ("v2e_fast", "v2e_slow", "inhouse_fast", "inhouse_slow"):
        L += [f"## Segmentation, {g} (event pixels; IoU/F1 at the val-F1 threshold)", ""] + seg_table(S, g, cols) + [""]
    L += ["## Arm comparisons, v2e fast (Welch t, seed-bootstrap 95% CI)", "", "| window | pair | metric | diff | p | 95% CI | n |", "|---|---|---|---|---|---|---|"]
    tests = {}

    def compare(Sx, pre):
        for tag in TAGS:
            for a, b in (("cfc", "gru"), ("cfc", "ff"), ("gru", "ff")):
                if (a, tag) in Sx and (b, tag) in Sx:
                    for met in ("ap", "recall@0.02", "iou"):
                        x = [v["v2e_fast"][met] for v in Sx[(a, tag)].values()]
                        y = [v["v2e_fast"][met] for v in Sx[(b, tag)].values()]
                        if len(x) > 1 and len(y) > 1:
                            t = welch(x, y)
                            tests[f"{pre}{tag}|{a}-{b}|{met}"] = t
                            L.append(f"| {tag} | {a} − {b} | {met} | {t['diff']:+.4f} | {t['p']:.3f} | [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] | {len(x)} vs {len(y)} |")
    compare(S, "")
    L.append("")
    for drop in (50, 90):
        Sd = collect_seg(drop)
        if Sd:
            L += [f"## Test-time event drop {drop}% (v2e fast)", ""] + seg_table(Sd, "v2e_fast", cols[:6]) + [""]
            L += ["| window | pair | metric | diff | p | 95% CI | n |", "|---|---|---|---|---|---|---|"]
            compare(Sd, f"drop{drop}|")
            L.append("")
    if load_map("base_eval_0") and load_map("base_val_0"):
        L += ["## Map (GT depth + poses, moving-now GT): share of ghosts (per current mover voxel) removed vs no decay", "",
              "Learned and patch rows: mean ± seed std; rule and threshold picked per run on val_0 (max ghost removal with unseen "
              "static recall ≥ no decay − 2 pts). Static drop = no-decay unseen static recall − this row's (points, + = worse). "
              "Equal-weight Δ = change in (unseen static recall − ghost ratio) vs no decay.", ""]
        L += map_table(map_rows()) + [""]
        if load_map("base_slow_0"):
            L += ["## Map, slow_0 (0.3 m/s control)", ""] + map_table(map_rows(("slow_0",)), ("slow_0",)) + [""]
        L += ["## Map, val_0 (selection split)", ""] + map_table(map_rows(("val_0",)), ("val_0",)) + [""]
    tf = OUT / "transfer.md"
    if tf.exists():
        L += [tf.read_text(encoding="utf-8")]
    (OUT / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUT / "metrics.json").write_text(json.dumps({"seg": {f"{a}|{t}": v for (a, t), v in S.items()}, "tests": tests}, indent=1), encoding="utf-8")
    print("\n".join(L).encode("ascii", "replace").decode())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--drops", default="0")
    ap.add_argument("--tags", default="w5,w10,w20,w50")
    ap.add_argument("--no_m3ed", action="store_true")
    ap.add_argument("--tag", default="w10")
    ap.add_argument("--names", default="eval_0,eval_1")
    a = ap.parse_args()
    if a.cmd == "seg":
        seg(tuple(int(x) for x in a.drops.split(",")))
    elif a.cmd == "geom":
        geom_all(a.workers)
    elif a.cmd == "mapval":
        mapval(a.workers)
    elif a.cmd == "mapeval":
        mapeval(a.workers, tuple(a.names.split(",")))
    elif a.cmd == "transfer":
        transfer([r for r in runs() if r.split("_")[1] == a.tag and (RUNS / f"{r}_seg.json").exists()])
        transfer_table(a.tag)
    elif a.cmd == "figure":
        figure()
    elif a.cmd == "report":
        report()
    elif a.cmd == "buildtransfer":
        build_transfer(a.tags.split(","), a.workers, not a.no_m3ed)
    else:
        raise SystemExit(a.cmd)
