"""Audit batch A (docs/AUDIT.md): one lean map engine for every GT-depth map sweep, on EVIMO2 and sim.

A single pass per sequence computes the frame geometry once (A1's frame_voxels / A6's lattice_hits) and
feeds many grids that differ in decay rule, label source or log-odds constants. State that depends only on
geometry and GT (the GT mover flag, last static hit, which object hit a voxel and where it sat in that
object's frame, free-space carving history) is shared; each grid keeps only its own log-odds and decay
state. The engine reproduces A1/A6 (checked by `selfcheck`).

Metrics per eval frame (A1's, plus):
- ghost (A1): occupied, last hit by a GT mover pixel, not hit by a current mover pixel (1-voxel dilation).
- ghost_moved ("moving right now", the user's mover definition): an A1 ghost whose object has actually left
  the voxel, i.e. the voxel centre, carried along with the object's current GT pose, moved > 2 voxels.
  A parked or occluded object that is still there is memory, not a ghost.
- cur: current mover voxels (dilated), for ghosts per mover voxel.

    PYTHONPATH=src .venv/Scripts/python scripts/audit_a.py selfcheck
    PYTHONPATH=src .venv/Scripts/python scripts/audit_a.py <task> ...   (see main())
"""

import json
import os
import zlib
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from liquidmap.grid import frame_voxels, neighbours, pixel_rays  # noqa: E402

OUT = Path("results/audit_a")
CACHE = Path("D:/datasets/liquidmap_cache/audit")
PATCH, WIN = 20, 0.05
MOVED_VOX = 2.0          # ghost_moved: object moved > 2 voxels away from where it hit the voxel


# ---------------------------------------------------------------- frame sources
class Geom:
    """Grid descriptor (index/centres only) used for geometry; same bounds rule as A1 / sim_eval."""
    def __init__(self, lo, hi, voxel):
        self.lo = np.asarray(lo, np.float64)
        self.voxel = float(voxel)
        self.shape = tuple(int(n) for n in np.ceil((np.asarray(hi) - self.lo) / voxel))
        self.n = int(np.prod(self.shape))

    def index(self, pts):
        ijk = np.floor((pts - self.lo) / self.voxel).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < self.shape), axis=1)
        return np.ravel_multi_index(ijk[ok].T, self.shape)

    def centers(self, idx):
        return (np.stack(np.unravel_index(idx, self.shape), 1) + 0.5) * self.voxel + self.lo


def evimo_source(path, frame_step=2, voxel=0.03):
    """EVIMO2 GT depth/mask frames exactly as A1/A6 (gt_frames, load, bounds)."""
    from gt_grid import bounds, gt_frames
    from liquidmap.evimo import Sequence
    seq = Sequence(path)
    frames, _ = gt_frames(seq)
    lo, hi = bounds(seq, frames, *pixel_rays(seq.K, seq.D, seq.width, seq.height, 8))
    t0 = seq.frames[frames[0][0]].ts

    def it():
        for i, dk, mk in frames[::frame_step]:
            depth = seq._depth[dk].astype(np.float32) / 1000.0
            ids = (seq._mask[mk] // 1000).astype(np.int32)
            yield i, seq.frames[i].ts - t0, depth, ids
    return seq, lo, hi, it, voxel


def sim_source(name, frame_step=3, voxel=0.1):
    """Sim GT frames exactly as sim_eval.run_map (arena bounds, depth clipped at 20 m)."""
    sys.path.insert(0, str(Path(__file__).parent / "sim"))
    import scene as S
    from liquidmap import simdata
    seq = simdata.Sequence(simdata.path(name))
    lo = np.array([-S.W / 2 - 0.5, -S.H / 2 - 0.5, -0.3])
    hi = np.array([S.W / 2 + 0.5, S.H / 2 + 0.5, S.WALL_H + 0.5])

    def it():
        for i in range(0, len(seq.frames), frame_step):
            depth = seq.depth_m(i)
            depth[depth > 20.0] = 0
            yield i, seq.frame_ts[i], depth, seq.mask(i).astype(np.int32)
    return seq, lo, hi, it, voxel


# ---------------------------------------------------------------- label sources (per lattice pixel or per hit voxel)
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class Labels:
    """Per frame: computes, once per label spec, a bool flag (or probability) per hit voxel.

    Specs (tuples):
      ("gt",)                          GT mover pixels (A1 oracle)
      ("now",)                         GT mover pixels of objects moving >= 2 px over the centred 50 ms (D1)
      ("pix", src, miss, fa, seed)     iid pixel noise on src (A6)
      ("patch", src, r, f, mode, seed) synthetic 20 px patch classifier on src patch labels: each patch flagged
                                       with prob r if labelled mover else f; one draw per 50 ms window.
                                       mode "iid" (fresh draws per window) or "persist" (each patch keeps its
                                       draw with prob 0.9 per window: temporally persistent false alarms)
      ("cls", key)                     classifier patch flags {window: bool [24,32]} from self.cls[key]
      ("prob", key)                    classifier patch probabilities {window: float [24,32], NaN unscored}
      ("conflict", horizon_s, n_min)   classifier-free: hit voxel carved free within the last horizon_s,
                                       and carved >= n_min times in total (crude)
      ("conflict2", n_min, park_s)     classifier-free, Dynablox-like ever-free: a hit on a voxel carved >= n_min
                                       times since its last hit opens a dynamic episode; hits within park_s of
                                       its start are flagged (longer stays count as parked, i.e. static)
    """
    def __init__(self, seq, cls=None):
        self.seq, self.cls = seq, cls or {}
        self.rngs, self.draws = {}, {}

    def frame(self, k, i, t, w, depth, ids, movers, now_ids, lat, shared, fv):
        self.c = dict(k=k, i=i, t=t, w=w, depth=depth, ids=ids, lat=lat, shared=shared, fv=fv)
        u, v = lat["u"], lat["v"]
        self.mover = np.isin(ids, list(movers)) if movers else np.zeros(ids.shape, bool)
        self.now = self.mover & np.isin(ids, list(now_ids))
        self.memo = {}
        self.vd = depth > 0

    def pmask(self, src):
        key = ("plab", src)
        if key not in self.memo:
            m = self.mover if src == "gt" else self.now
            vd = self.vd
            n = vd.reshape(24, PATCH, 32, PATCH).sum((1, 3))
            self.memo[key] = ((m & vd).reshape(24, PATCH, 32, PATCH).sum((1, 3)) >= 0.5 * n) & (n > 0)
        return self.memo[key]

    def hit(self, spec):
        """(bool flags per hit voxel) or (prob per hit voxel, NaN = no information)."""
        if spec in self.memo:
            return self.memo[spec]
        c, lat = self.c, self.c["lat"]
        u, v, inv, sel, nh = lat["u"], lat["v"], lat["inv"], lat["sel"], lat["nh"]
        kind = spec[0]
        if kind == "conflict":
            sh = c["shared"]
            h = c["fv"]["hit"]
            out = (sh.last_free[h] >= c["t"] - spec[1]) & (sh.n_free[h] >= spec[2])
        elif kind == "conflict2":
            # ever-free entry: a hit on a voxel carved >= n_min times since its last hit starts a dynamic episode;
            # hits stay flagged for park_s after the entry, then the object counts as parked (static)
            _, n_min, park = spec
            sh = c["shared"]
            h = c["fv"]["hit"]
            dyn = sh.dyn.setdefault(n_min, np.full(len(sh.n_fsh), -np.inf, np.float32))
            entry = sh.n_fsh[h] >= n_min
            dyn[h[entry]] = c["t"]
            out = c["t"] - dyn[h] <= park
        elif kind == "prob":
            pw = self.cls[spec[1]].get(c["w"])
            if pw is None:
                out = np.full(nh, np.nan)
            else:
                p = np.kron(pw, np.ones((PATCH, PATCH)))[v, u][sel]
                ok = np.isfinite(p)
                s = np.bincount(inv[ok], weights=p[ok], minlength=nh)
                n = np.bincount(inv[ok], minlength=nh)
                with np.errstate(invalid="ignore"):
                    out = s / n   # mean probability of the lattice pixels hitting the voxel
        else:
            lab = self.lattice(spec)
            out = np.zeros(nh, bool)
            out[inv[lab[sel]]] = True     # A1/A6 rule: any lattice pixel labelled mover flags the voxel
        self.memo[spec] = out
        return out

    def lattice(self, spec):
        c, lat = self.c, self.c["lat"]
        u, v = lat["u"], lat["v"]
        kind = spec[0]
        if kind == "gt":
            return self.mover[v, u]
        if kind == "now":
            return self.now[v, u]
        if kind == "pix":
            _, src, miss, fa, seed = spec
            rng = self.rngs.setdefault(spec, np.random.default_rng([seed, 7, zlib.crc32(repr(spec).encode())]))
            g = self.lattice((src,))
            r = rng.random(len(u))
            return np.where(g, r >= miss, r < fa)
        if kind == "patch":
            _, src, r, f, mode, seed = spec
            key = ("draw", src, mode, seed)
            rng = self.rngs.setdefault(key, np.random.default_rng([seed, 11]))
            prev = self.draws.get(key)
            if prev is None or prev[0] != c["w"]:
                d = rng.random((24, 32))
                if mode == "persist" and prev is not None:
                    keep = rng.random((24, 32)) < 0.9
                    d = np.where(keep, prev[1], d)
                self.draws[key] = prev = (c["w"], d)
            pm = np.where(self.pmask(src), prev[1] < r, prev[1] < f)
            return np.kron(pm, np.ones((PATCH, PATCH), bool))[v, u]
        if kind == "cls":
            pm = self.cls[spec[1]].get(c["w"], np.zeros((24, 32), bool))
            return np.kron(pm, np.ones((PATCH, PATCH), bool))[v, u]
        raise ValueError(spec)


# ---------------------------------------------------------------- grids
class Shared:
    """Geometry/GT state common to all grids (A1's GT mover flag and last static hit, + ours)."""
    def __init__(self, n):
        self.mover = np.zeros(n, bool)
        self.last_static_hit = np.full(n, -np.inf)
        self.obj = np.zeros(n, np.int16)                 # object that last hit the voxel (mover hits)
        self.p_obj = np.zeros((n, 3), np.float32)        # voxel centre in that object's frame at the hit
        self.last_free = np.full(n, -np.inf, np.float32)
        self.n_free = np.zeros(n, np.int32)
        self.n_fsh = np.zeros(n, np.int32)               # times carved since the last hit
        self.dyn = {}                                    # conflict2: n_min -> dynamic-episode start time


class Grid:
    """One map. kind: none | fixed (half_life) | k (k, kwin, hl, label) | prob (label, prior, thr, hl, dmin, dmax).
    Log-odds constants default to A1's (OctoMap) values. The k-rule matches NoisyOracleGrid exactly
    (k=0: A1 oracle rule; k3 = A6's k3)."""
    def __init__(self, n, kind="none", label=None, half_life=None, k=0, kwin=0.25, hl=0.02, prior=0.05, thr=0.5,
                 dmin=-4.0, dmax=4.0, l_hit=0.85, l_miss=-0.4, l_min=-2.0, l_max=3.5, l_occ=0.4):
        self.kind, self.label = kind, label
        self.L = np.zeros(n, np.float32)
        self.half_life, self.k, self.kwin, self.hl = half_life, k, kwin, hl
        self.l_hit, self.l_miss, self.l_min, self.l_max, self.l_occ = l_hit, l_miss, l_min, l_max, l_occ
        self.t = None
        if kind == "k":
            self.pred = np.zeros(n, bool)
            self.mcount = np.zeros(n, np.int16)
            self.last_mhit = np.full(n, -np.inf, np.float32)
        if kind == "prob":
            self.D = np.zeros(n, np.float32)            # dynamic log-odds, relative to the prior
            self.lp = np.log(prior / (1 - prior))
            self.dthr = np.log(thr / (1 - thr)) - self.lp
            self.dmin, self.dmax = dmin, dmax

    def decay(self, t):
        dt = 0.0 if self.t is None else t - self.t
        self.t = t
        if dt <= 0:
            return
        if self.kind == "fixed":
            self.L *= np.float32(0.5 ** (dt / self.half_life))
        elif self.kind == "k":
            idx = np.flatnonzero(self.pred & (self.mcount >= self.k))
            self.L[idx] *= np.float32(0.5) ** np.float32(dt / self.hl)
        elif self.kind == "prob":
            idx = np.flatnonzero(self.D > self.dthr)
            self.L[idx] *= np.float32(0.5) ** np.float32(dt / self.hl)

    def integrate(self, t, fv, flags):
        self.decay(t)
        L, f, h = self.L, fv["free"], fv["hit"]
        L[f] = np.maximum(L[f] + self.l_miss, self.l_min)
        L[h] = np.minimum(L[h] + self.l_hit, self.l_max)
        if self.kind == "k":
            self.pred[h] = flags
            mh = h[flags]
            self.mcount[mh] = np.where(t - self.last_mhit[mh] <= self.kwin, self.mcount[mh] + 1, 1)
            self.last_mhit[mh] = t
            self.mcount[h[~flags]] = 0
        elif self.kind == "prob":
            ok = np.isfinite(flags)
            p = np.clip(flags[ok], 1e-4, 1 - 1e-4)
            hh = h[ok]
            self.D[hh] = np.clip(self.D[hh] + np.log(p / (1 - p)) - self.lp, self.dmin, self.dmax)

    def occupied(self):
        return self.L > self.l_occ


# ---------------------------------------------------------------- engine
def run(source, grids, eval_every=3, carve="a1", labels_cls=None, now=True, recall_windows=(3.0,), dilations=(1,),
        stride=4, max_frames=None):
    """source: (seq, lo, hi, iterator fn, voxel); grids: {name: Grid kwargs}. Returns per-grid mean metrics,
    plus per-frame series of the shared counts. carve: 'a1' (A1: stops one voxel short), 'half' (0.5 voxel short),
    'surface' (to the surface voxel), 'off' (no carving)."""
    from grid_noisy_oracle import lattice_hits
    from liquidmap.moving_now import NOW_PX, object_indep_px
    from liquidmap.phase1_baselines import undistort_lut, window_bounds
    seq, lo, hi, it, voxel = source
    g0 = Geom(lo, hi, voxel)
    sh = Shared(g0.n)
    G = {n: Grid(g0.n, **kw) for n, kw in grids.items()}
    rays, u, v = pixel_rays(seq.K, seq.D, seq.width, seq.height, stride)
    full = pixel_rays(seq.K, seq.D, seq.width, seq.height, 1)
    lab = Labels(seq, labels_cls)
    lut = undistort_lut(seq) if now else None
    t_first = float((labels_cls or {}).get("_t_first", window_bounds(seq)[0, 0]))
    movers = seq.movers
    near = lambda tq: int(np.argmin(np.abs(seq.frame_ts - tq)))  # noqa: E731
    acc = {n: [] for n in G}
    conf = {}
    for k, (i, t, depth, ids) in enumerate(it()):
        if max_frames and k >= max_frames:
            break
        mover = np.isin(ids, list(movers)) if movers else np.zeros(ids.shape, bool)
        T = seq.frames[i].T_wc
        fv = frame_voxels(g0, depth, mover, T, rays, u, v, full_rays=full)
        if carve != "a1":
            fv["free"] = carve_free(g0, depth, T, rays, u, v, fv["hit"], carve)
        hi_, inv, sel = lattice_hits(g0, depth, T, rays, u, v)
        assert np.array_equal(hi_, fv["hit"])
        h = fv["hit"]
        nh = len(h)
        now_ids = set()
        if now:
            ts = seq.frame_ts[i]
            try:
                ip = object_indep_px(seq, i, near(ts - 0.025), near(ts + 0.025), lut)
                now_ids = {o for o, (vv, _) in ip.items() if vv >= NOW_PX}
            except KeyError:
                pass
        w = int((seq.frame_ts[i] - t_first) // WIN) - 1   # causal: last full 50 ms window before the frame
        lat = {"u": u, "v": v, "inv": inv, "sel": sel, "nh": nh}
        lab.frame(k, i, t, w, depth, ids, movers, now_ids, lat, sh, fv)
        flags = {}
        for n, g in G.items():
            if g.label is not None and g.label not in flags:
                flags[g.label] = lab.hit(g.label)
        for spec, fl in flags.items():   # voxel-level confusion of every label source vs the GT mover flag
            c = conf.setdefault(repr(spec), np.zeros(4))
            hm = fv["hit_mover"]
            f_ = fl > 0.5 if fl.dtype != bool else fl
            c += [(f_ & hm).sum(), (f_ & ~hm).sum(), hm.sum(), (~hm).sum()]
        for n, g in G.items():
            g.integrate(t, fv, flags.get(g.label))
        # shared GT state (after the grids, so 'conflict' sees carving history up to the previous frame)
        sh.mover[h] = fv["hit_mover"]
        sh.last_static_hit[h[~fv["hit_mover"]]] = t
        sh.last_free[fv["free"]] = t
        sh.n_free[fv["free"]] += 1
        sh.n_fsh[h] = 0
        sh.n_fsh[fv["free"]] += 1
        mh = h[fv["hit_mover"]]
        if len(mh):
            oid = np.zeros(nh, np.int32)
            lid = ids[v, u][sel]          # lattice points that hit, aligned with inv
            okm = np.isin(lid, list(movers))
            np.maximum.at(oid, inv[okm], lid[okm])
            oh = oid[fv["hit_mover"]]
            sh.obj[mh] = oh
            cw = g0.centers(mh)
            for o in np.unique(oh):
                Two = T_wo(seq, i, o)
                m = oh == o
                if Two is None:
                    sh.obj[mh[m]] = -1
                    continue
                Ti = np.linalg.inv(Two)
                sh.p_obj[mh[m]] = cw[m] @ Ti[:3, :3].T + Ti[:3, 3]
        if k % eval_every:
            continue
        curs = {r: neighbours(g0, fv["cur_mover"], r) if r else fv["cur_mover"] for r in dilations}
        mv_idx = np.flatnonzero(sh.mover)
        moved = np.zeros(g0.n, bool)
        if len(mv_idx):
            oo = sh.obj[mv_idx]
            mvd = np.ones(len(mv_idx), bool)
            cw = g0.centers(mv_idx)
            for o in np.unique(oo):
                m = oo == o
                Two = T_wo(seq, i, o) if o > 0 else None
                if Two is None:
                    continue   # pose unknown: count as moved (A1's behaviour)
                p = sh.p_obj[mv_idx[m]] @ Two[:3, :3].T + Two[:3, 3]
                mvd[m] = np.linalg.norm(p - cw[m], axis=1) > MOVED_VOX * voxel
            moved[mv_idx] = mvd
        hit_now = np.zeros(g0.n, bool)
        hit_now[h] = True
        recent = {rw: sh.last_static_hit >= t - rw for rw in recall_windows}
        curm = {}
        for r, c in curs.items():
            cm = np.zeros(g0.n, bool)
            cm[c] = True
            curm[r] = cm
        for n, g in G.items():
            occ = g.occupied()
            no = int(occ.sum())
            row = {"t": t, "occupied": no}
            for r in dilations:
                gh = occ & sh.mover & ~curm[r]
                sfx = "" if r == 1 else f"_d{r}"
                row["ghost" + sfx] = int(gh.sum())
                row["ghost_moved" + sfx] = int((gh & moved).sum())
                row["cur" + sfx] = len(curs[r])
            for rw in recall_windows:
                sfx = "" if rw == 3.0 else f"_w{rw:g}"
                mem = recent[rw] & ~hit_now
                row["static_recall" + sfx] = float(occ[recent[rw]].mean()) if recent[rw].any() else np.nan
                row["static_recall_unseen" + sfx] = float(occ[mem].mean()) if mem.any() else np.nan
            row["ghost_ratio"] = row["ghost"] / max(no, 1)
            row["ghost_moved_ratio"] = row["ghost_moved"] / max(no, 1)
            acc[n].append(row)
    out = {}
    for n, rows in acc.items():
        keys = rows[0].keys()
        out[n] = {kk: float(np.nanmean([r[kk] for r in rows])) for kk in keys if kk != "t"}
    out["_conf"] = {k: v.tolist() for k, v in conf.items()}
    return out


def T_wo(seq, i, o):
    T_co = seq.frames[i].T_co.get(str(int(o)))
    return None if T_co is None else seq.frames[i].T_wc @ T_co


def carve_free(g, depth, T_wc, rays, u, v, hit, mode, near=0.1):
    """frame_voxels' carving with a different stopping point (mode 'half': 0.5 voxel short, 'surface': up to
    the surface, 'off': none)."""
    if mode == "off":
        return np.zeros(0, np.int64)
    R, c = T_wc[:3, :3], T_wc[:3, 3]
    d = depth[v, u]
    ok = d > 0
    dirs = rays[ok] @ R.T
    d = d[ok]
    rng = d * np.linalg.norm(dirs, axis=1)
    unit = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    step = g.voxel / 2
    s = near + step * np.arange(int(np.ceil(max(rng.max(initial=0) - near, 0) / step)) + 1)
    short = {"half": 0.5 * g.voxel, "surface": 0.0}[mode]
    keep = s[None, :] < (rng[:, None] - short)
    ri, si = np.nonzero(keep)
    return np.setdiff1d(np.unique(g.index(c + unit[ri] * s[si, None])), hit, assume_unique=True)


# ---------------------------------------------------------------- sequence lists
def evimo_paths(split):
    from liquidmap.evimo import list_sequences
    return list_sequences(split)


def run_split(dataset, split, grids, workers=3, tag=None, names=None, **kw):
    """Runs `grids` on every sequence of a split, or on `names` (full EVIMO2 paths / sim names), in a process
    pool; caches per-sequence JSON under CACHE/tag."""
    from concurrent.futures import ProcessPoolExecutor
    workers = min(workers, int(os.environ.get("AUDIT_WORKERS", workers)))   # cap so G1's data loading isn't starved
    if names is not None:
        names = [str(n) for n in names]
    elif dataset == "evimo":
        names = [str(p) for p in evimo_paths(split)]
    else:
        from liquidmap import simdata
        names = simdata.SPLITS[split]
    res = {}
    jobs = []
    with ProcessPoolExecutor(workers) as ex:
        for nm in names:
            f = CACHE / tag / f"{Path(nm).name}.json" if tag else None
            if f is not None and f.exists():
                res[Path(nm).name] = json.loads(f.read_text())
                continue
            jobs.append((nm, f, ex.submit(_run_one, dataset, nm, grids, kw)))
        for nm, f, fut in jobs:
            r = fut.result()
            res[Path(nm).name] = r
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(r))
            print(f"  {tag} {Path(nm).name} done", flush=True)
    return res


def _run_one(dataset, nm, grids, kw):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    kw = dict(kw)
    fs = kw.pop("frame_step", None)
    vox = kw.pop("voxel", None)
    cls_fn = kw.pop("cls_fn", None)
    os.environ.update(kw.pop("env", {}))     # e.g. LIQUIDSIM_ROOT for sim_v2e (read by simdata at import)
    tic = time.time()
    if dataset == "evimo":
        src = evimo_source(nm, fs or 2, vox or 0.03)
    else:
        src = sim_source(nm, fs or 3, vox or 0.1)
    if cls_fn is not None:
        kw["labels_cls"] = cls_fn(Path(nm).name)
    r = run(src, grids, **kw)
    r["_info"] = {"seconds": time.time() - tic}
    return r


def macro(res, name, key):
    return float(np.nanmean([r[name][key] for r in res.values() if name in r]))


# ---------------------------------------------------------------- self-check: reproduce A1 / A6 on eval
def selfcheck():
    grids = {"none": {}, "fixed_2s": {"kind": "fixed", "half_life": 2.0},
             "base": {"kind": "k", "k": 0, "label": ("gt",)}, "k3": {"kind": "k", "k": 3, "label": ("gt",)},
             "k3_fa0.02": {"kind": "k", "k": 3, "label": ("pix", "gt", 0, 0.02, 0)}}
    res = run_split("evimo", "eval", grids, tag="selfcheck")
    ref = json.load(open("results/grid_noise/variants.json"))["per_sequence"]
    for n, key in [("none", "none"), ("fixed_2s", "fixed_2s"), ("base", "('px_miss0_fa0', 0, 'base')"), ("k3", "('px_miss0_fa0', 0, 'k3')")]:
        ours = [res[s][n]["static_recall_unseen"] - res[s][n]["ghost_ratio"] for s in ref]
        theirs = [ref[s][key]["static_recall_unseen"] - ref[s][key]["ghost_ratio"] for s in ref]
        print(n, f"ours {np.nanmean(ours):.4f} A6 {np.nanmean(theirs):.4f} max |diff| {np.nanmax(np.abs(np.subtract(ours, theirs))):.2e}")
    print("k3 fa0.02 (A6 0.782 ± 0.00x, different noise draw):",
          f"{np.nanmean([res[s]['k3_fa0.02']['static_recall_unseen'] - res[s]['k3_fa0.02']['ghost_ratio'] for s in ref]):.4f}")


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "selfcheck":
        selfcheck()
    elif task == "prep_cls_sim":
        import audit_tasks
        audit_tasks.prep_cls_sim(sys.argv[2])
    else:
        import audit_tasks
        getattr(audit_tasks, task)(*sys.argv[2:])
