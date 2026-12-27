"""PRIVILEGED upper bound: does a geometric ego-motion residual find movers at low false-alarm rates?

Per 50 ms window: dense ego-flow from GT camera poses (window start/end, interpolated between Vicon
frames) and GT depth of the frame nearest the window centre. Two per-event residuals:
  (a) dens:  warp each event to the window centre with the ego-flow; score = -log density of the
             image of warped events (IWE) at the warped location. ratio: same, minus the -log density
             of the unwarped image (how much the warp failed to sharpen this event's neighbourhood).
  (b) plane: local plane fit t = a x + b y + c to the per-pixel mean event time (5x5 or 7x7). A static
             edge moving with ego-flow f satisfies g . f = 1 (g = time gradient); score = |1 - g . f|.
Patch scores (common unit: 20 px, 50 ms, iter_patch_labels rules) are the mean or 90th percentile of
event scores. Settings are chosen on one moving-train sequence, scored once on moving-eval.

    PYTHONPATH=src .venv/Scripts/python scripts/flow_residual.py check
    PYTHONPATH=src .venv/Scripts/python scripts/flow_residual.py run       # caches per-sequence npz
    PYTHONPATH=src .venv/Scripts/python scripts/flow_residual.py report    # metrics.json, table.md
    PYTHONPATH=src .venv/Scripts/python scripts/flow_residual.py figure
"""
import functools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import correlate, distance_transform_edt, gaussian_filter
from scipy.spatial.transform import Rotation, Slerp

from liquidmap.evimo import Sequence
from liquidmap.phase1_baselines import (PATCH, MIN_EVENTS, events, patch_labels, patch_sharpness, roc_auc,
                                        undistort_lut, window_bounds)
from liquidmap.phase1_data_v2 import DATA, MOVING_EVAL

OUT = Path("results/flow_residual")
CACHE = Path("D:/datasets/liquidmap_cache/flow_residual")
TRAIN = "imo/train/scene13_dyn_test_01_000000"  # round 2/3's validation sequence
TRAIN_STRIDE = 2
SIGMAS = (0.5, 1.0, 2.0)
RADII = (2, 3)
EV_PER_WIN = 5000  # labelled events kept per window for event-level metrics
FPRS = (0.02, 0.05)


# ---------------------------------------------------------------- geometry
class Poses:
    """Camera -> world pose at any time: lerp translation, slerp rotation between Vicon frames."""

    def __init__(self, seq):
        T = np.array([f.T_wc for f in seq.frames])
        self.ts, self.p = seq.frame_ts, T[:, :3, 3]
        self.slerp = Slerp(self.ts, Rotation.from_matrix(T[:, :3, :3]))

    def __call__(self, t):
        t = float(np.clip(t, self.ts[0], self.ts[-1]))
        out = np.eye(4)
        out[:3, :3] = self.slerp([t]).as_matrix()[0]
        out[:3, 3] = [np.interp(t, self.ts, self.p[:, k]) for k in range(3)]
        return out


def distort_to_pix(xn, K, D):
    """Normalised undistorted coords [..., 2] -> distorted pixels (radtan k1 k2 p1 p2, same model as A3)."""
    k1, k2, p1, p2 = np.r_[D.ravel(), np.zeros(4)][:4]
    x, y = xn[..., 0], xn[..., 1]
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]], -1)


def filled_depth(seq, fi):
    """GT depth of frame fi with holes filled by the nearest valid pixel, and the valid mask."""
    d = seq.depth_m(fi)
    valid = d > 0
    if not valid.any():
        return np.ones_like(d), valid
    idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return d[idx[0], idx[1]], valid


def ego_flow(seq, poses, t0, t1):
    """[H, W, 2] px/s flow of static scene points over [t0, t1] (distorted pixel space) + depth-valid mask."""
    tc = 0.5 * (t0 + t1)
    fi = int(np.argmin(np.abs(seq.frame_ts - tc)))
    d, valid = filled_depth(seq, fi)
    lut = undistort_lut(seq)
    X = np.concatenate([lut, np.ones(lut.shape[:2] + (1,))], -1) * d[..., None]  # z-depth along the ray
    Tc = poses(seq.frame_ts[fi])
    uv = []
    for t in (t0, t1):
        T = np.linalg.inv(poses(t)) @ Tc  # frame-fi camera -> camera at t
        Y = X @ T[:3, :3].T + T[:3, 3]
        uv.append(distort_to_pix(Y[..., :2] / Y[..., 2:3], seq.K, seq.D))
    return (uv[1] - uv[0]) / (t1 - t0), valid


def splat(u, v, W, H):
    """Bilinear image of events at float pixel coords."""
    img = np.zeros(H * W)
    u0, v0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    fu, fv = u - u0, v - v0
    for du, dv, w in ((0, 0, (1 - fu) * (1 - fv)), (1, 0, fu * (1 - fv)), (0, 1, (1 - fu) * fv), (1, 1, fu * fv)):
        uu, vv = u0 + du, v0 + dv
        ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        img += np.bincount(vv[ok] * W + uu[ok], weights=w[ok], minlength=H * W)
    return img.reshape(H, W)


def self_weight(u, v, s):
    """An event's own contribution to splat() + gaussian_filter(sigma=s) read back by lookup() at its location."""
    r = int(4 * s + 0.5)
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * s * s))
    k /= k.sum()
    g1 = lambda d: np.where(np.abs(d) <= r, k[np.clip(d + r, 0, 2 * r)], 0.0)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = u - u0, v - v0
    ru, rv = np.round(u).astype(int), np.round(v).astype(int)
    out = 0.0
    for du, dv, w in ((0, 0, (1 - fu) * (1 - fv)), (1, 0, fu * (1 - fv)), (0, 1, (1 - fu) * fv), (1, 1, fu * fv)):
        out = out + w * g1(u0 + du - ru) * g1(v0 + dv - rv)
    return out


def patch_gain(ev, n_pat, rng, cap=300):
    """Per patch: log sharpness gain of the best residual translation on top of the GT ego-flow warp
    (9x9 grid over +-400 px/s, then 5x5 at 25 px/s around the best). High = local motion != ego-motion."""
    pid_all = (ev["y"] // PATCH) * (640 // PATCH) + ev["x"] // PATCH
    perm = rng.permutation(len(pid_all))
    o = perm[np.argsort(pid_all[perm], kind="stable")]
    first = np.searchsorted(pid_all[o], pid_all[o])
    keep = np.sort(o[np.arange(len(o)) - first < cap])
    pe, dt = pid_all[keep], ev["dt"][keep][:, None]
    uv = np.stack([ev["uw"][keep], ev["vw"][keep]], 1)
    s0 = patch_sharpness(uv, pe, n_pat)
    best, bf = s0.copy(), np.zeros((n_pat, 2))
    g = np.arange(-400, 401, 100.0)
    for grid, centre in ((g, None), (np.arange(-50, 51, 25.0), True)):
        cand = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
        base = bf.copy()
        for d in cand:
            f = base + d if centre else np.broadcast_to(d, bf.shape)
            sh = patch_sharpness(uv + dt * f[pe], pe, n_pat)
            better = sh > best
            best[better], bf[better] = sh[better], f[better]
    return np.log(best / s0), np.linalg.norm(bf, axis=1)


def lookup(img, u, v):
    H, W = img.shape
    return img[np.clip(np.round(v).astype(int), 0, H - 1), np.clip(np.round(u).astype(int), 0, W - 1)]


def plane_gradient(t, x, y, W, H, r):
    """Per-pixel time gradient (a, b) in s/px from a weighted LSQ plane fit to the mean event time per pixel
    over a (2r+1)^2 neighbourhood; nan where fewer than 6 neighbours fired or the fit is degenerate."""
    n = np.bincount(y * W + x, minlength=H * W).reshape(H, W).astype(np.float64)
    m = (n > 0).astype(np.float64)
    tm = np.bincount(y * W + x, weights=t, minlength=H * W).reshape(H, W) / np.maximum(n, 1)
    o = np.arange(-r, r + 1, dtype=np.float64)
    dy, dx = np.meshgrid(o, o, indexing="ij")
    c = lambda f, k: correlate(f, k, mode="constant")
    s1, sx, sy = c(m, np.ones_like(dx)), c(m, dx), c(m, dy)
    sxx, sxy, syy = c(m, dx * dx), c(m, dx * dy), c(m, dy * dy)
    mt = m * tm
    st, sxt, syt = c(mt, np.ones_like(dx)), c(mt, dx), c(mt, dy)
    A = np.stack([np.stack([sxx, sxy, sx], -1), np.stack([sxy, syy, sy], -1), np.stack([sx, sy, s1], -1)], -2)
    rhs = np.stack([sxt, syt, st], -1)
    ok = (s1 >= 6) & (np.abs(np.linalg.det(A)) > 1e-6)
    g = np.full((H, W, 2), np.nan)
    g[ok] = np.linalg.solve(A[ok], rhs[ok][..., None])[..., :2, 0]
    return g


LOW = -1e6  # dn_ score of events the noise filter rejects (= "not a mover")


def support(t, x, y, W, H, slice_s=0.005):
    """Background-activity filter: an event is supported if another event fired in its 3x3 neighbourhood
    (own pixel excluded) in the same or an adjacent 5 ms slice. shortcut: slices, not exact +-5 ms."""
    sl = ((t - t[0]) // slice_s).astype(int) if len(t) else np.zeros(0, int)
    ns = sl.max() + 1 if len(t) else 0
    out = np.zeros(len(t), bool)
    imgs = [np.bincount(y[sl == i] * W + x[sl == i], minlength=H * W).reshape(H, W) for i in range(ns)]
    for i in range(ns):
        tot = sum(imgs[j] for j in (i - 1, i, i + 1) if 0 <= j < ns)
        nb = correlate(tot, np.ones((3, 3), int), mode="constant") - tot  # neighbours only
        m = sl == i
        out[m] = nb[y[m], x[m]] > 0
    return out


def residuals(t, x, y, f, tc, W, H):
    """Per-event residual scores against the ego-flow f [N, 2] (px/s); also the warped coords."""
    uw, vw = x - f[:, 0] * (t - tc), y - f[:, 1] * (t - tc)  # warp to the window centre
    raw, wrp = splat(x.astype(float), y.astype(float), W, H), splat(uw, vw, W, H)
    ev = {"uw": uw, "vw": vw, "dt": t - tc, "raw": raw, "wrp": wrp}
    for s in SIGMAS:
        # density of the OTHER events: subtract each event's own kernel weight (else isolated noise
        # events score "sharp" in the raw image and the ratio is biased)
        dw = -np.log(np.maximum(lookup(gaussian_filter(wrp, s), uw, vw) - self_weight(uw, vw, s), 0) + 1e-2)
        dr = -np.log(np.maximum(lookup(gaussian_filter(raw, s), x, y) - self_weight(x, y, s), 0) + 1e-2)
        ev[f"dens_s{s}"], ev[f"ratio_s{s}"] = dw, dw - dr
    for r in RADII:
        g = plane_gradient(t - tc, x, y, W, H, r)[y, x]
        res = np.abs(1 - (g * f).sum(1))
        # no plane (isolated pixel / degenerate fit): neutral 1 = "no agreement with ego-flow"
        ev[f"plane_r{r}"] = np.minimum(np.nan_to_num(res, nan=1.0), 5.0)
    return ev


def window_scores(seq, poses, t0, t1, keep_maps=False):
    """Per-event scores for one window, on all events and (dn_*) on noise-filtered events only."""
    W, H = seq.width, seq.height
    t, x, y, _ = events(seq, t0, t1)
    tc = 0.5 * (t0 + t1)
    flow, valid = ego_flow(seq, poses, t0, t1)
    f = flow[y, x]
    ev = residuals(t, x, y, f, tc, W, H)
    ev.update(x=x, y=y, lab=seq.event_labels(t, x, y), valid=valid[y, x], sup=support(t, x, y, W, H))
    sup = ev["sup"]
    dn = residuals(t[sup], x[sup], y[sup], f[sup], tc, W, H)
    for n in score_names(False):
        ev["dn_" + n] = np.full(len(t), LOW)
        ev["dn_" + n][sup] = dn[n]
    if keep_maps:
        ev.update(flow=flow)
    else:
        del ev["raw"], ev["wrp"]
    return ev


# ---------------------------------------------------------------- per-sequence run
def score_names(with_dn=True):
    base = [f"dens_s{s}" for s in SIGMAS] + [f"ratio_s{s}" for s in SIGMAS] + [f"plane_r{r}" for r in RADII]
    return base + ["dn_" + n for n in base] if with_dn else base


def group_quantile(score, gid, q):
    o = np.lexsort((score, gid))
    g, s = gid[o], score[o]
    cnt = np.bincount(g)
    first = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ids = g[first]
    pick = first + np.floor(q * (cnt[ids] - 1)).astype(int)
    out = np.full(cnt.size, np.nan)
    out[ids] = s[pick]
    return out


def run_sequence(rel, stride=1):
    out_f = CACHE / (rel.replace("/", "__") + ".npz")
    if out_f.exists():
        return
    seq, rng = Sequence(DATA / rel), np.random.default_rng(0)
    poses = Poses(seq)
    nc, n_pat = seq.width // PATCH, (seq.width // PATCH) * (seq.height // PATCH)
    lut = undistort_lut(seq)
    P = {k: [] for k in ["win", "pid", "label", "count", "gain", "gain_flow", "dn_gain", "dn_gain_flow", "indep_px"] + [f"{n}_{a}" for n in score_names() for a in ("mean", "q90")]}
    E = {k: [] for k in ["win", "lab", "valid", "indep_px"] + score_names()}
    wb = window_bounds(seq)
    for k in range(0, len(wb), stride):
        t0, t1 = wb[k]
        ev = window_scores(seq, poses, t0, t1)
        pid, label, _ = patch_labels(ev["x"], ev["y"], ev["lab"], PATCH, MIN_EVENTS, seq.width, seq.height)
        gid = (ev["y"] // PATCH) * nc + ev["x"] // PATCH
        cnt = np.bincount(gid, minlength=n_pat)
        sup = ev["sup"]
        cs = np.bincount(gid[sup], minlength=n_pat)
        P["win"].append(np.full(len(pid), k)); P["pid"].append(pid); P["label"].append(label)
        P["count"].append(cnt[pid].astype(float))
        # independent motion of each mover object over this window; events/patches inherit their object's
        near = lambda tq: int(np.argmin(np.abs(seq.frame_ts - tq)))
        fi = near(0.5 * (t0 + t1))
        ip = object_indep_px(seq, fi, near(t0), near(t1), lut)
        oid = seq.mask(fi)[ev["y"], ev["x"]]
        ev_ip = np.array([ip.get(o, (np.nan,))[0] for o in range(oid.max() + 1)])[oid] if len(oid) else np.zeros(0)
        ev_ip[oid == 0] = np.nan
        ev["indep_px"] = np.where(ev["lab"] == 1, ev_ip, np.nan)
        mv = ev["lab"] == 1
        # patch: median independent motion over its mover events (nan if none / unknown)
        pi = np.full(n_pat, np.nan)
        for q in np.unique(gid[mv]):
            vals = ev["indep_px"][mv & (gid == q)]
            if np.isfinite(vals).any():
                pi[q] = np.nanmedian(vals)
        P["indep_px"].append(pi[pid])
        gain, gflow = patch_gain(ev, n_pat, rng)
        P["gain"].append(gain[pid]); P["gain_flow"].append(gflow[pid])
        gain, gflow = patch_gain({k: ev[k][sup] for k in ("x", "y", "dt", "uw", "vw")}, n_pat, rng)
        P["dn_gain"].append(np.where(cs > 0, gain, LOW)[pid]); P["dn_gain_flow"].append(np.where(cs > 0, gflow, LOW)[pid])
        for n in score_names():
            m = sup if n.startswith("dn_") else np.ones(len(gid), bool)  # dn_: aggregate supported events only
            c = cs if n.startswith("dn_") else cnt
            mean = np.where(c > 0, np.bincount(gid[m], weights=ev[n][m], minlength=n_pat) / np.maximum(c, 1), LOW)
            q90 = np.full(n_pat, LOW)
            if m.any():
                qq = group_quantile(ev[n][m], gid[m], 0.9)
                q90[:len(qq)] = np.nan_to_num(qq, nan=LOW)
            P[f"{n}_mean"].append(mean[pid]); P[f"{n}_q90"].append(q90[pid])
        li = np.flatnonzero(ev["lab"] >= 0)
        li = np.sort(rng.choice(li, min(EV_PER_WIN, len(li)), replace=False))
        E["win"].append(np.full(len(li), k))
        for n in ["lab", "valid", "indep_px"] + score_names():
            E[n].append(ev[n][li])
        print(rel, k, len(ev["x"]), len(pid), flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(out_f, **{f"p_{k}": np.concatenate(v) for k, v in P.items()},
             **{f"e_{k}": np.concatenate(v) for k, v in E.items()})


@functools.lru_cache(maxsize=None)  # report() reads each file hundreds of times
def load(rel):
    z = np.load(CACHE / (rel.replace("/", "__") + ".npz"))
    return {k[2:]: z[k] for k in z.files if k.startswith("p_")}, {k[2:]: z[k] for k in z.files if k.startswith("e_")}


# ---------------------------------------------------------------- metrics
def window_auc(score, label, group):
    out = [roc_auc(score[group == g], label[group == g]) for g in np.unique(group)
           if 0 < label[group == g].sum() < (group == g).sum()]
    return float(np.mean(out)) if out else float("nan")


def thr_at(score, label, fpr):
    return float(np.quantile(score[~label.astype(bool)], 1 - fpr))


def recall_at(score, label, thr):
    lab = label.astype(bool)
    return float((score[lab] > thr).mean()), float((score[~lab] > thr).mean())


def window_rank(score, group):
    out = np.empty(len(score))
    for g in np.unique(group):
        m = np.flatnonzero(group == g)
        out[m] = (np.argsort(np.argsort(score[m], kind="stable"), kind="stable") + 1) / len(m)
    return out


def metrics(s, l, g, train_s=None, train_l=None):
    """s, l, g: score, 0/1 label, group id (unique per sequence x window)."""
    r = window_rank(s, g)
    out = {"pooled_auc": roc_auc(s, l), "within_window_auc": window_auc(s, l, g), "pos_rate": float(l.mean()), "n": int(len(l))}
    for f in FPRS:
        k = int(f * 100)
        out[f"recall{k}_pooled"] = recall_at(s, l, thr_at(s, l, f))[0]
        out[f"recall{k}_window"] = recall_at(r, l, thr_at(r, l, f))[0]
        if train_s is not None:
            out[f"recall{k}_trainthr"], out[f"fpr{k}_trainthr"] = recall_at(s, l, thr_at(train_s, train_l, f))
    return out


NOW_PX = 2.0  # "moving now": the object's independent motion over the 50 ms window is at least this many px


def gather(rels, level, name, proto="all"):
    """proto "all": the protocol label (object moves at some point in the sequence). proto "now": positives are
    mover patches/events whose object moves >= NOW_PX in this window; momentarily still movers are dropped."""
    s, l, g = [], [], []
    for i, rel in enumerate(rels):
        P, E = load(rel)
        D = P if level == "patch" else E
        lab = D["label"] if level == "patch" else D["lab"]
        m = lab >= 0
        if proto == "now":
            m &= (lab == 0) | (np.nan_to_num(D["indep_px"], nan=-1) >= NOW_PX)
        s.append(D[name][m]); l.append(lab[m]); g.append(i * 100000 + D["win"][m])
    return np.concatenate(s), np.concatenate(l).astype(int), np.concatenate(g)


COLS = ["pooled_auc", "within_window_auc", "recall2_pooled", "recall2_window", "recall5_pooled", "recall5_window",
        "recall2_trainthr", "fpr2_trainthr"]


def report():
    names_p = ["count", "gain", "gain_flow", "dn_gain", "dn_gain_flow"] + [f"{n}_{a}" for n in score_names() for a in ("mean", "q90")]
    fams = {"dens": "dens_", "ratio": "ratio_", "plane": "plane_", "gain": "gain",
            "dn_dens": "dn_dens_", "dn_ratio": "dn_ratio_", "dn_plane": "dn_plane_", "dn_gain": "dn_gain"}
    res, lines = {}, []
    for proto in ("all", "now"):
        R = res[proto] = {"train": {}, "eval": {}, "per_sequence": {}}
        for level, names in (("patch", names_p), ("event", score_names())):
            for n in names:
                ts, tl, tg = gather([TRAIN], level, n, proto)
                R["train"][f"{level}/{n}"] = metrics(ts, tl, tg)
                R["eval"][f"{level}/{n}"] = metrics(*gather(MOVING_EVAL, level, n, proto), ts, tl)
                R["per_sequence"][f"{level}/{n}"] = {rel.split("/")[-1]: metrics(*gather([rel], level, n, proto))
                                                     for rel in MOVING_EVAL}
        # one setting per family, chosen on TRAIN by patch recall@2% (pooled)
        chosen = {f: max([k for k in R["train"] if k.startswith("patch/" + pre)], key=lambda k: R["train"][k]["recall2_pooled"])
                  for f, pre in fams.items()}
        R["chosen_on_train"] = chosen
        ev_keys = [f"event/{k.split('/')[1].rsplit('_', 1)[0]}" for f, k in chosen.items() if not f.endswith("gain")]
        e0 = R["eval"]["patch/count"]
        hdr = (f"labels = **{proto}** ({'object moves at some point in the sequence (protocol label)' if proto == 'all' else f'positives only where the object moves >= {NOW_PX:g} px in the window; still movers dropped'}); "
               f"eval patches n = {e0['n']}, mover share {e0['pos_rate']:.3f}")
        for title, keys in (("Chosen on train, patch level", ["patch/count"] + list(chosen.values())), ("Event level", ev_keys),
                            ("All patch-level settings", ["patch/" + n for n in names_p]),
                            ("All event-level settings", ["event/" + n for n in score_names()])):
            lines += [f"**{title}**, {hdr}", "", "| score | train recall@2% | " + " | ".join(COLS) + " |", "|" + "---|" * (len(COLS) + 2)]
            for k in keys:
                e = R["eval"][k]
                lines.append(f"| {k} | {R['train'][k]['recall2_pooled']:.3f} | " + " | ".join(f"{e[c]:.3f}" for c in COLS) + " |")
            lines.append("")
        lines += [f"**Per sequence, labels = {proto}**", "", "| score | sequence | n | mover share | pooled AUC | recall@2% |", "|---|---|---|---|---|---|"]
        for k in ["patch/count"] + list(chosen.values()):
            for sq, m in R["per_sequence"][k].items():
                lines.append(f"| {k} | {sq} | {m['n']} | {m['pos_rate']:.3f} | {m['pooled_auc']:.3f} | {m['recall2_pooled']:.3f} |")
        lines.append("")
    # recall at the 2% static-FPR threshold (eval ROC point), split by how fast the mover moves on its own
    bins = [(0, NOW_PX), (NOW_PX, 5), (5, 10), (10, 20), (20, np.inf)]
    res["recall_by_speed"] = {}
    lines += ["**Recall at 2% static FPR by the mover's own motion in the window** (eval, patch level; threshold = 98th "
              "percentile of static patches, pooled / within-window rank)", "",
              "| score | " + " | ".join(f"{a:g}-{b:g} px" for a, b in bins) + " |", "|---|" + "---|" * len(bins),
              "| n mover patches | " + " | ".join(str(int(((lambda ip: (ip >= a) & (ip < b))(np.concatenate([np.nan_to_num(load(r)[0]["indep_px"][load(r)[0]["label"] == 1], nan=-1) for r in MOVING_EVAL]))).sum())) for a, b in bins) + " |"]
    for k in ["count"] + [v.split("/")[1] for v in res["now"]["chosen_on_train"].values()]:
        sc, lab, ip, g = [], [], [], []
        for i, rel in enumerate(MOVING_EVAL):
            P, _ = load(rel)
            sc.append(P[k]); lab.append(P["label"]); ip.append(np.nan_to_num(P["indep_px"], nan=-1)); g.append(i * 100000 + P["win"])
        sc, lab, ip, g = map(np.concatenate, (sc, lab, ip, g))
        rk = window_rank(sc, g)
        cells = []
        for a, b in bins:
            m = (lab == 1) & (ip >= a) & (ip < b)
            cells.append(f"{(sc[m] > thr_at(sc, lab, 0.02)).mean():.3f} / {(rk[m] > thr_at(rk, lab, 0.02)).mean():.3f}")
        res["recall_by_speed"][k] = cells
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines.append("")
    # how many protocol-mover patches are actually moving in their window
    for rel in [TRAIN] + MOVING_EVAL:
        P, _ = load(rel)
        ip = P["indep_px"][P["label"] == 1]
        lines.append(f"- {rel.split('/')[-1]}: {len(ip)} mover patches; independent motion >= {NOW_PX:g} px in "
                     f"{(np.nan_to_num(ip, nan=-1) >= NOW_PX).mean():.1%}, median {np.nanmedian(ip):.2f} px, unknown {np.isnan(ip).mean():.1%}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------- figure / check
def figure(rel=MOVING_EVAL[0], k=9, names=("ratio_s2.0", "plane_r2")):
    """Window 9 of scene13_05: the eval window with the most mover patches moving >= 20 px on their own."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seq = Sequence(DATA / rel)
    t0, t1 = window_bounds(seq)[k]
    ev = window_scores(seq, Poses(seq), t0, t1, keep_maps=True)
    W, H = seq.width, seq.height
    fi = int(np.argmin(np.abs(seq.frame_ts - 0.5 * (t0 + t1))))
    near = lambda tq: int(np.argmin(np.abs(seq.frame_ts - tq)))
    ip = object_indep_px(seq, fi, near(t0), near(t1), undistort_lut(seq))
    n = np.bincount(ev["y"] * W + ev["x"], minlength=H * W)
    fig, ax = plt.subplots(1, 3 + len(names), figsize=(5 * (3 + len(names)), 4.4))
    ax[0].imshow(np.log1p(ev["raw"]), cmap="gray"); ax[0].set_title("events (log count)")
    ax[1].imshow(np.log1p(ev["wrp"]), cmap="gray"); ax[1].set_title("IWE after GT ego-flow warp")
    for a, name in zip(ax[2:], names):
        s = np.bincount(ev["y"] * W + ev["x"], weights=ev[name], minlength=H * W)
        heat = np.where(n > 0, s / np.maximum(n, 1), np.nan).reshape(H, W)
        lo, hi = np.nanpercentile(heat, [2, 98])
        im = a.imshow(heat, cmap="magma", vmin=lo, vmax=hi); a.set_title(f"residual {name} (per-pixel mean)")
        fig.colorbar(im, ax=a, fraction=0.035)
    ax[-1].imshow(seq.mover_mask(fi), cmap="gray")
    ax[-1].set_title("GT mover mask; own motion " + ", ".join(f"obj {o}: {v[0]:.0f} px" for o, v in ip.items()))
    for a in ax:
        a.axis("off")
    fig.suptitle(f"{rel.split('/')[-1]}, window {k} (PRIVILEGED: GT poses + GT depth)")
    fig.tight_layout()
    fig.savefig(OUT / "example_window.png", dpi=100)


def check():
    # group_quantile on a toy
    q = group_quantile(np.array([3., 1, 2, 10, 20]), np.array([0, 0, 0, 2, 2]), 0.9)
    assert q[0] == 2 and np.isnan(q[1]) and q[2] == 10, q
    # self_weight matches what one event contributes to its own density reading
    for u, v, sg in ((10.3, 20.7, 1.0), (50.5, 60.2, 0.5), (100.0, 100.0, 2.0)):
        img = gaussian_filter(splat(np.array([u]), np.array([v]), 640, 480), sg)
        assert np.isclose(lookup(img, np.array([u]), np.array([v]))[0], self_weight(np.array([u]), np.array([v]), sg)[0], rtol=1e-3)
    # noise filter: an isolated event is rejected, a pair of neighbours 1 ms apart is kept
    sp = support(np.array([0.0, 0.001, 0.002, 0.03]), np.array([10, 11, 300, 10]), np.array([10, 10, 300, 10]), 640, 480)
    assert list(sp) == [True, True, False, False], sp
    # plane fit recovers a moving edge: t = x / 200 px/s -> g = (1/200, 0)
    yy, xx = np.mgrid[100:120, 100:140]
    g = plane_gradient((xx.ravel() - 100) / 200.0, xx.ravel(), yy.ravel(), 640, 480, 2)
    assert np.allclose(g[110, 120], [1 / 200, 0], atol=1e-9), g[110, 120]
    # the GT ego-flow warp must sharpen static events, and more than the reversed warp
    seq = Sequence(DATA / TRAIN)
    poses = Poses(seq)
    for k in (30, 60, 90):
        t0, t1 = window_bounds(seq)[k]
        t, x, y, _ = events(seq, t0, t1)
        st = seq.event_labels(t, x, y) == 0
        t, x, y = t[st], x[st], y[st]
        f = ego_flow(seq, poses, t0, t1)[0][y, x]
        tc = 0.5 * (t0 + t1)
        var = [gaussian_filter(splat(x - sgn * f[:, 0] * (t - tc), y - sgn * f[:, 1] * (t - tc), 640, 480), 1).var()
               for sgn in (1, 0, -1)]
        print("window", k, "IWE var warp / none / reversed", np.round(var, 3), "median |flow| px/s", np.median(np.linalg.norm(f, axis=1)).round(1))
        assert var[0] > var[1] > var[2], var
    print("ok")


def object_indep_px(seq, fi, i0, i1, lut):
    """{object id: median px of independent motion between frames i0 and i1} for movers visible (with GT
    depth) in frame fi: displacement from GT object + camera poses minus what ego-motion alone gives."""
    m, d = seq.mask(fi), seq.depth_m(fi)
    out = {}
    for obj in seq.movers:
        key = str(obj)
        if not all(key in seq.frames[i].T_co for i in (fi, i0, i1)):
            continue
        yy, xx = np.nonzero((m == obj) & (d > 0))
        if len(yy) < 20:
            continue
        X = np.concatenate([lut[yy, xx], np.ones((len(yy), 1))], 1) * d[yy, xx, None]
        Xo = X @ np.linalg.inv(seq.frames[fi].T_co[key])[:3, :3].T + np.linalg.inv(seq.frames[fi].T_co[key])[:3, 3]
        Xw = X @ seq.frames[fi].T_wc[:3, :3].T + seq.frames[fi].T_wc[:3, 3]

        def proj(T, P):
            Y = P @ T[:3, :3].T + T[:3, 3]
            return distort_to_pix(Y[:, :2] / Y[:, 2:], seq.K, seq.D)
        true = proj(seq.frames[i1].T_co[key], Xo) - proj(seq.frames[i0].T_co[key], Xo)
        ego = proj(np.linalg.inv(seq.frames[i1].T_wc), Xw) - proj(np.linalg.inv(seq.frames[i0].T_wc), Xw)
        out[obj] = (float(np.median(np.linalg.norm(true - ego, axis=1))), float(np.median(np.linalg.norm(ego, axis=1))))
    return out


def motion(step=3, gap=3):
    """How big is the movers' independent motion? For mover pixels with GT depth, the 50 ms (gap frames)
    displacement from GT object + camera poses, minus the displacement ego-motion alone would give."""
    res = {}
    for rel in [TRAIN] + MOVING_EVAL:
        seq = Sequence(DATA / rel)
        lut = undistort_lut(seq)
        ind, ego = [], []
        for i in range(0, len(seq.frames) - gap, step):
            for v_ind, v_ego in object_indep_px(seq, i, i, i + gap, lut).values():
                ind.append(v_ind); ego.append(v_ego)
        ind, ego = np.array(ind), np.array(ego)
        dt_ms = 1000 * gap * np.median(np.diff(seq.frame_ts))
        res[rel.split("/")[-1]] = {"n_object_frames": int(len(ind)), "span_ms": float(dt_ms),
                                   "independent_px_median": float(np.median(ind)), "independent_px_p25": float(np.percentile(ind, 25)),
                                   "independent_px_p75": float(np.percentile(ind, 75)), "ego_px_median": float(np.median(ego)),
                                   "frac_independent_below_2px": float((ind < 2).mean()), "frac_independent_below_ego": float((ind < ego).mean())}
        print(rel, res[rel.split("/")[-1]], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "independent_motion.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check":
        check()
    elif mode == "run":
        run_sequence(TRAIN, TRAIN_STRIDE)
        for rel in MOVING_EVAL:
            run_sequence(rel)
    elif mode == "motion":
        motion()
    elif mode == "report":
        report()
    elif mode == "figure":
        figure(*sys.argv[2:3])
