"""A6: how good must the Phase 1 mover classifier be before classifier-driven decay beats fixed decay?

Re-runs A1's GT voxel grid (scripts/gt_grid.py, src/liquidmap/grid.py) on the eval split, but the
oracle's decay uses a *degraded* mover mask. The ghost / static-recall metrics still use the GT mask.
Degradations: pixel miss/false-alarm grid, and 20x20 px patch labels over 50 ms windows (+ flip noise).
Writes results/grid_noise/{metrics.json, table.md, iou_sweep.png}. Usage:
    PYTHONPATH=src .venv/Scripts/python scripts/grid_noisy_oracle.py [--quick] [--frame-step N]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from gt_grid import EVAL_EVERY, STRIDE, VOXEL, bounds, gt_frames, load  # noqa: E402  (A1, not edited)
from liquidmap.evimo import Sequence, list_sequences  # noqa: E402
from liquidmap.grid import VoxelGrid, frame_voxels, metrics, neighbours, pixel_rays  # noqa: E402

OUT = Path("results/grid_noise")
MOVER_HL = 0.02                      # A1's picked oracle half-life
RATES = [0, 0.1, 0.25, 0.5]
PATCH_FLIPS = [0, 0.1, 0.25]
FINE_FA = [0.002, 0.005, 0.01, 0.02, 0.05]
SEEDS = [0, 1, 2]
PATCH, WINDOW = 20, 0.05
BASELINES = {"none": {}, **{f"fixed_{h:g}s": {"half_life": h} for h in [0.05, 0.1, 0.25, 0.5, 1, 2]}}
METRICS = ["ghost_ratio", "static_recall", "static_recall_unseen"]


# Decay variants for false-alarm tolerance (--variants). Static cells never decay in any of them.
VARIANTS = {
    "base": {},                                   # A1 oracle rule: last hit mover -> 0.02 s half-life
    "hl0.1": {"hl": 0.1}, "hl0.25": {"hl": 0.25}, "hl0.5": {"hl": 0.5},
    "inview": {"view": True},                     # fast decay only where the current view can confirm
    "k2": {"k": 2}, "k3": {"k": 3},               # k mover hits within K_WINDOW before fast decay
    "ema0.3": {"ema": 0.3},                       # soft mover probability scales the decay rate
    "inview+k2": {"view": True, "k": 2},
}
K_WINDOW = 0.25


class NoisyOracleGrid(VoxelGrid):
    """Oracle decay driven by predicted mover flags (`pred`); `mover`/`last_static_hit` stay GT so
    A1's `metrics()` scores against ground truth unchanged.

    hl: mover half-life. view: fast decay only for cells inside the current frustum at or in front of
    the measured depth (else no decay). k: fast decay only after k mover hits, each within K_WINDOW
    of the previous, with no static hit since. ema: p <- (1-a) p + a * label on every hit; decay
    rate = p / hl (continuous)."""

    def __init__(self, lo, hi, voxel, hl=MOVER_HL, view=False, k=0, ema=None):
        super().__init__(lo, hi, voxel, mover_half_life=hl)
        n = len(self.L)
        self.hl, self.view, self.k, self.ema = hl, view, k, ema
        self.pred = np.zeros(n, bool)
        self.mcount = np.zeros(n, np.int16)
        self.last_mhit = np.full(n, -np.inf)
        self.p = np.zeros(n, np.float32) if ema else None
        self.cam = None

    def decay(self, t):
        dt = 0.0 if self.t is None else t - self.t
        self.t = t
        if dt <= 0:
            return
        if self.ema:
            idx = np.flatnonzero(self.p > 1e-3)
        else:
            idx = np.flatnonzero(self.pred & (self.mcount >= self.k))
        if self.view and len(idx):
            idx = idx[self.in_view(idx)]
        rate = self.p[idx] if self.ema else 1.0
        self.L[idx] *= np.float32(0.5) ** np.float32(dt * rate / self.hl)

    def in_view(self, idx):
        """Cell centre projects into the current image with valid depth, at most one voxel behind it.
        shortcut: pinhole projection ignores lens distortion (D is small for EVIMO2)."""
        T_wc, K, depth = self.cam
        pc = (self.centers(idx) - T_wc[:3, 3]) @ T_wc[:3, :3]
        z = pc[:, 2]
        zs = np.where(z > 0.05, z, 1.0)
        uu = np.round(K[0, 0] * pc[:, 0] / zs + K[0, 2]).astype(np.int64)
        vv = np.round(K[1, 1] * pc[:, 1] / zs + K[1, 2]).astype(np.int64)
        ok = (z > 0.05) & (uu >= 0) & (uu < depth.shape[1]) & (vv >= 0) & (vv < depth.shape[0])
        d = np.zeros(len(idx), np.float32)
        d[ok] = depth[vv[ok], uu[ok]]
        return ok & (d > 0) & (z <= d + self.voxel)

    def integrate(self, t, fv, hit_pred, cam=None):
        self.cam = cam
        super().integrate(t, fv)          # decay (ours), then GT flags, carving, hits
        h = fv["hit"]
        self.pred[h] = hit_pred
        mh = h[hit_pred]
        self.mcount[mh] = np.where(t - self.last_mhit[mh] <= K_WINDOW, self.mcount[mh] + 1, 1)
        self.last_mhit[mh] = t
        self.mcount[h[~hit_pred]] = 0
        if self.ema:
            self.p[h] = (1 - self.ema) * self.p[h] + self.ema * hit_pred


def settings():
    """name -> (kind, params, seeds). Noise-free settings are deterministic: one run."""
    s = {}
    for m in RATES:
        for a in RATES:
            s[f"px_miss{m:g}_fa{a:g}"] = ("pixel", (m, a), [0] if m == a == 0 else SEEDS)
    for m in [0, 0.25]:   # finer false-alarm sweep: the coarse grid jumps straight past the threshold
        for a in FINE_FA:
            s[f"px_miss{m:g}_fa{a:g}"] = ("pixel", (m, a), SEEDS)
    for f in PATCH_FLIPS:
        s[f"patch_flip{f:g}"] = ("patch", f, [0] if f == 0 else SEEDS)
    return s


VARIANT_FA = [0.01, 0.02, 0.05, 0.1, 0.25]


def variant_settings():
    s = {"px_miss0_fa0": ("pixel", (0, 0), [0]), "patch_flip0": ("patch", 0, [0]),
         "patch_flip0.1": ("patch", 0.1, SEEDS)}
    s.update({f"px_miss0_fa{a:g}": ("pixel", (0, a), SEEDS) for a in VARIANT_FA})
    return s


def lattice_hits(grid, depth, T_wc, rays, u, v):
    """Same hit voxels as frame_voxels (sorted unique) plus, per valid lattice point, its hit index."""
    d = depth[v, u]
    ok = d > 0
    pts = T_wc[:3, 3] + (rays[ok] @ T_wc[:3, :3].T) * d[ok, None]
    ijk = np.floor((pts - grid.lo) / grid.voxel).astype(np.int64)
    inb = np.all((ijk >= 0) & (ijk < grid.shape), axis=1)
    hi, inv = np.unique(np.ravel_multi_index(ijk[inb].T, grid.shape), return_inverse=True)
    sel = np.flatnonzero(ok)[inb]   # lattice point -> inv
    return hi, inv, sel


def hit_flags(n_hit, inv, sel, lab):
    """Voxel flagged mover if any lattice pixel hitting it is labelled mover (A1's tie rule)."""
    hm = np.zeros(n_hit, bool)
    hm[inv[lab[sel]]] = True
    return hm


def patch_mask(win_frames, seq, h, w):
    """GT -> 20x20 patch labels pooled over the 50 ms window: mover if >= 50% of valid-depth pixels
    in the window are movers. Returns (patch label [24,32], patch has-depth [24,32])."""
    mv = np.zeros((h // PATCH, w // PATCH))
    n = np.zeros_like(mv)
    for dk, mk in win_frames:
        depth, mover = load(seq, dk, mk)
        valid = depth > 0
        n += valid.reshape(h // PATCH, PATCH, w // PATCH, PATCH).sum((1, 3))
        mv += (mover & valid).reshape(h // PATCH, PATCH, w // PATCH, PATCH).sum((1, 3))
    return (mv >= 0.5 * n) & (n > 0), n > 0


def run_sequence(path, sets, frame_step, seq_idx, variants, oracle=None):
    """oracle: optional fn(seq, frame index, mask key, GT mover mask) -> mask that replaces the GT mover mask as the
    clean label the pixel noise degrades (D1's 'moving now' oracle). Metrics stay on the GT mask."""
    seq = Sequence(path)
    frames, _ = gt_frames(seq)
    rays, u, v = pixel_rays(seq.K, seq.D, seq.width, seq.height, STRIDE)
    full = pixel_rays(seq.K, seq.D, seq.width, seq.height, 1)
    lo, hi = bounds(seq, frames, *pixel_rays(seq.K, seq.D, seq.width, seq.height, 8))
    t0 = seq.frames[frames[0][0]].ts
    win_of = lambda i: int((seq.frames[i].ts - t0) // WINDOW)  # noqa: E731
    windows = {}
    for i, dk, mk in frames:
        windows.setdefault(win_of(i), []).append((dk, mk))
    pu, pv = u // PATCH, v // PATCH

    runs = {n: VoxelGrid(lo, hi, VOXEL, **kw) for n, kw in BASELINES.items()}
    runs["oracle_clean"] = VoxelGrid(lo, hi, VOXEL, mover_half_life=MOVER_HL)
    masks = [(n, s) for n, (_, _, seeds) in sets.items() for s in seeds]
    # noise depends only on (mask, seed), so every variant sees the same degraded labels (paired)
    rngs = {(n, s): np.random.default_rng([s, list(sets).index(n), seq_idx]) for n, s in masks}
    noisy = {(n, s, vn): NoisyOracleGrid(lo, hi, VOXEL, **vk) for n, s in masks for vn, vk in variants.items()}
    g0 = runs["none"]
    series = {n: [] for n in runs} | {k: [] for k in noisy}
    conf = {k: np.zeros(3) for k in masks}   # intersection, |pred|, |gt| over valid lattice pixels
    patch_cache, flips = {}, {}
    for k, (i, dk, mk) in enumerate(frames[::frame_step]):
        depth, mover = load(seq, dk, mk)
        T = seq.frames[i].T_wc
        fv = frame_voxels(g0, depth, mover, T, rays, u, v, full_rays=full)
        hi_, inv, sel = lattice_hits(g0, depth, T, rays, u, v)
        assert np.array_equal(hi_, fv["hit"]), "lattice_hits must reproduce frame_voxels' hit set"
        gt_lat = (mover if oracle is None else oracle(seq, i, mk, mover))[v, u]
        valid = depth[v, u] > 0
        t = seq.frames[i].ts - t0
        w = win_of(i)
        if w not in patch_cache:
            patch_cache = {w: patch_mask(windows[w], seq, seq.height, seq.width)}
        plab, phas = patch_cache[w]
        is_eval = k % EVAL_EVERY == 0
        cur = neighbours(g0, fv["cur_mover"]) if is_eval else None
        for n, g in runs.items():
            g.integrate(t, fv)
            if is_eval:
                series[n].append(metrics(g, fv, t, cur))
        cam = (T, seq.K, depth)
        for key in masks:
            kind, p, _ = sets[key[0]]
            rng = rngs[key]
            if kind == "pixel":
                m, a = p
                r = rng.random(len(u))
                lab = np.where(gt_lat, r >= m, r < a)
            else:
                if flips.get(key, (None,))[0] != w:   # one flip draw per 50 ms window, like a classifier output
                    flips[key] = (w, (rng.random(plab.shape) < p) & phas)
                lab = (plab ^ flips[key][1])[pv, pu]
            conf[key] += [(lab & gt_lat & valid).sum(), (lab & valid).sum(), (gt_lat & valid).sum()]
            hp = hit_flags(len(hi_), inv, sel, lab)
            for vn in variants:
                g = noisy[key + (vn,)]
                g.integrate(t, fv, hp, cam)
                if is_eval:
                    series[key + (vn,)].append(metrics(g, fv, t, cur))
    summ = {n: {m: float(np.nanmean([s[m] for s in ss])) for m in METRICS} for n, ss in series.items()}
    return summ, conf


def frontier(pts, g):
    """Unseen static recall of the fixed-decay curve at ghost ratio g (linear interpolation between
    swept half-lives; -inf below the lowest ghost ratio any swept fixed half-life reaches)."""
    g_, r_ = np.array(sorted(pts)).T
    return -np.inf if g < g_[0] else float(np.interp(g, g_, np.maximum.accumulate(r_)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 eval sequences, smoke test")
    ap.add_argument("--frame-step", type=int, default=2, help="A1 uses 2 (30 Hz)")
    ap.add_argument("--variants", action="store_true", help="decay-variant sweep (false-alarm tolerance)")
    ap.add_argument("--replot", action="store_true", help="redraw variants.png from variants.json")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.replot:   # redraw variants.png from variants.json without re-running
        d = json.load(open(OUT / "variants.json"))
        res = {tuple(k.split("|")): v for k, v in d["results"].items()}
        cols = ["px_miss0_fa0", "patch_flip0", "patch_flip0.1"] + [f"px_miss0_fa{a:g}" for a in VARIANT_FA]
        heads = ["clean oracle", "perfect patch", "patch flip 0.1"] + [f"FA {a:g}" for a in VARIANT_FA]
        return figure_variants(res, d["best_fixed_objective"], cols, heads)
    if args.variants:
        return main_variants(args)
    sets = settings()
    paths = list_sequences("eval")[: 2 if args.quick else None]
    per_seq, conf_tot = {}, {}
    for si, p in enumerate(paths):
        t1 = time.time()
        summ, conf = run_sequence(p, sets, args.frame_step, si, {"base": {}})
        per_seq[p.name] = summ
        for k, c in conf.items():
            conf_tot[k] = conf_tot.get(k, 0) + c
        print(f"{p.name}: {time.time() - t1:.0f}s  oracle_clean g={summ['oracle_clean']['ghost_ratio']:.3f} "
              f"none g={summ['none']['ghost_ratio']:.3f}", flush=True)

    def macro(key, m):
        return float(np.nanmean([r[key][m] for r in per_seq.values()]))

    rows = {}
    for n in list(BASELINES) + ["oracle_clean"]:
        rows[n] = {m: (macro(n, m), 0.0) for m in METRICS} | {"iou": (np.nan, 0.0), "kind": "ref"}
    for n, (kind, p, seeds) in sets.items():
        vals = {m: np.array([macro((n, s, "base"), m) for s in seeds]) for m in METRICS}
        ious = []
        for s in seeds:
            inter, npred, ngt = conf_tot[(n, s)]
            ious.append(inter / max(npred + ngt - inter, 1))
        rows[n] = {m: (v.mean(), v.std()) for m, v in vals.items()} | {
            "iou": (np.mean(ious), np.std(ious)), "kind": kind, "params": p}
    if "px_miss0_fa0" in rows:   # self-check: zero noise == clean oracle
        assert abs(rows["px_miss0_fa0"]["ghost_ratio"][0] - rows["oracle_clean"]["ghost_ratio"][0]) < 1e-9

    fixed_pts = [(rows[n]["ghost_ratio"][0], rows[n]["static_recall_unseen"][0]) for n in BASELINES]
    best_obj = max(r - g for g, r in fixed_pts)
    for r in rows.values():
        g, rec = r["ghost_ratio"][0], r["static_recall_unseen"][0]
        r["objective"] = rec - g
        r["beats_obj"] = bool(rec - g > best_obj)
        r["beats_frontier"] = bool(rec > frontier(fixed_pts, g))

    order = sorted(rows, key=lambda n: (rows[n]["kind"] != "ref", -np.nan_to_num(rows[n]["iou"][0], nan=2)))
    lines = [f"Eval split, {len(paths)} sequences, frame step {args.frame_step}, mover half-life {MOVER_HL} s. "
             f"Best fixed objective (unseen recall - ghost) = {best_obj:.3f}.", "",
             "| setting | mask IoU | ghost ratio | static recall | static recall (unseen) | recall_unseen - ghost | beats best fixed | above fixed frontier |",
             "|---|---|---|---|---|---|---|---|"]
    pm = lambda x: f"{x[0]:.3f}" if x[1] == 0 else f"{x[0]:.3f} ± {x[1]:.3f}"  # noqa: E731
    for n in order:
        r = rows[n]
        iou = "–" if np.isnan(r["iou"][0]) else pm(r["iou"])
        lines.append(f"| {n} | {iou} | {pm(r['ghost_ratio'])} | {pm(r['static_recall'])} | "
                     f"{pm(r['static_recall_unseen'])} | {r['objective']:.3f} | "
                     f"{'yes' if r['beats_obj'] else 'no'} | {'yes' if r['beats_frontier'] else 'no'} |")
    tab = OUT / "table.md"
    old = tab.read_text(encoding="utf-8") if tab.exists() else ""
    keep = "\n## Decay variants" + old.split("## Decay variants", 1)[1] if "## Decay variants" in old else ""
    tab.write_text("\n".join(lines) + "\n" + keep, encoding="utf-8")   # keep the --variants section
    print("\n".join(lines))

    json.dump({"settings": {"split": "eval", "sequences": [p.name for p in paths], "frame_step": args.frame_step,
                            "eval_every": EVAL_EVERY, "voxel_m": VOXEL, "stride": STRIDE, "mover_half_life_s": MOVER_HL,
                            "seeds": SEEDS, "patch_px": PATCH, "window_s": WINDOW},
               "best_fixed_objective": best_obj,
               "rows": {n: {k: (list(map(float, v)) if isinstance(v, tuple) else v) for k, v in r.items()}
                        for n, r in rows.items()},
               "per_sequence": {s: {str(k): v for k, v in d.items()} for s, d in per_seq.items()}},
              open(OUT / "metrics.json", "w"), default=float)
    figure(rows, sets)


def main_variants(args):
    sets = variant_settings()
    paths = list_sequences("eval")[: 2 if args.quick else None]
    per_seq = {}
    for si, p in enumerate(paths):
        t1 = time.time()
        per_seq[p.name], _ = run_sequence(p, sets, args.frame_step, si, VARIANTS)
        print(f"{p.name}: {time.time() - t1:.0f}s", flush=True)

    def obj(key):
        g = np.nanmean([r[key]["ghost_ratio"] for r in per_seq.values()])
        rec = np.nanmean([r[key]["static_recall_unseen"] for r in per_seq.values()])
        return g, rec, rec - g

    best = max(obj(n)[2] for n in BASELINES)
    res = {}
    for vn in VARIANTS:
        for n, (_, _, seeds) in sets.items():
            o = np.array([obj((n, s, vn)) for s in seeds])
            res[(vn, n)] = {"ghost": o[:, 0].mean(), "recall_unseen": o[:, 1].mean(),
                            "objective": o[:, 2].mean(), "objective_std": o[:, 2].std(), "seeds": len(seeds)}

    def tolerance(vn):
        """Largest false-alarm rate with objective > best fixed, linear interpolation between swept rates."""
        fa = [0.0] + VARIANT_FA
        ob = [res[(vn, "px_miss0_fa0" if a == 0 else f"px_miss0_fa{a:g}")]["objective"] for a in fa]
        if ob[0] <= best:
            return 0.0
        for (a0, o0), (a1, o1) in zip(zip(fa, ob), zip(fa[1:], ob[1:])):
            if o1 <= best:
                return a0 + (a1 - a0) * (o0 - best) / (o0 - o1)
        return float("inf")   # beats fixed at every swept rate

    cols = ["px_miss0_fa0", "patch_flip0", "patch_flip0.1"] + [f"px_miss0_fa{a:g}" for a in VARIANT_FA]
    heads = ["clean oracle", "perfect patch", "patch flip 0.1"] + [f"FA {a:g}" for a in VARIANT_FA]
    pm = lambda r: f"{r['objective']:.3f}" + (f" ± {r['objective_std']:.3f}" if r["seeds"] > 1 else "")  # noqa: E731
    lines = ["## Decay variants (--variants)", "",
             f"Score = unseen static recall - ghost ratio, eval split ({len(paths)} sequences). Best fixed = {best:.3f}. "
             "Bold = beats best fixed. FA tolerance = break-even pixel false-alarm rate (linear interpolation).", "",
             "| variant | " + " | ".join(heads) + " | FA tolerance |", "|---|" + "---|" * (len(cols) + 1)]
    tol = {}
    for vn in VARIANTS:
        tol[vn] = tolerance(vn)
        cells = [(f"**{pm(res[(vn, c)])}**" if res[(vn, c)]["objective"] > best else pm(res[(vn, c)])) for c in cols]
        tt = "> 0.25" if tol[vn] == float("inf") else f"{tol[vn]:.3f}"
        lines.append(f"| {vn} | " + " | ".join(cells) + f" | {tt} |")
    lines += ["", "Ghost ratio / unseen recall per cell:", "", "| variant | " + " | ".join(heads) + " |",
              "|---|" + "---|" * len(cols)]
    for vn in VARIANTS:
        lines.append(f"| {vn} | " + " | ".join(f"{res[(vn, c)]['ghost']:.3f} / {res[(vn, c)]['recall_unseen']:.3f}"
                                             for c in cols) + " |")
    tab = OUT / "table.md"
    old = tab.read_text(encoding="utf-8").split("## Decay variants")[0].rstrip() if tab.exists() else ""
    tab.write_text(old + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    json.dump({"settings": {"variants": VARIANTS, "k_window_s": K_WINDOW, "sequences": [p.name for p in paths],
                            "frame_step": args.frame_step, "seeds": SEEDS},
               "best_fixed_objective": best, "fa_tolerance": tol,
               "results": {f"{vn}|{n}": r for (vn, n), r in res.items()},
               "per_sequence": {s: {str(k): v for k, v in d.items()} for s, d in per_seq.items()}},
              open(OUT / "variants.json", "w"), default=float)
    figure_variants(res, best, cols, heads)


def figure_variants(res, best, cols, heads):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    fa = [0.0] + VARIANT_FA
    for j, vn in enumerate(VARIANTS):
        keys = ["px_miss0_fa0"] + [f"px_miss0_fa{a:g}" for a in VARIANT_FA]
        ax.errorbar([max(a, 3e-3) for a in fa], [res[(vn, k)]["objective"] for k in keys],
                    yerr=[res[(vn, k)]["objective_std"] for k in keys], marker="o", ms=4, capsize=2,
                    color=plt.cm.tab10(j), label=vn)
    ax.axhline(best, color="k", ls="--", lw=1, label="best fixed (none)")
    ax.set_xscale("log"); ax.set_xlabel("pixel false-alarm rate (0 plotted at 0.003)")
    ax.set_ylabel("unseen static recall - ghost ratio"); ax.legend(fontsize=7, ncol=2)
    ax.set_title("Pixel false alarms, miss 0 (3 seeds)")
    ax = axes[1]
    pc = ["px_miss0_fa0", "patch_flip0", "patch_flip0.1"]
    x = np.arange(len(VARIANTS))
    for i, c in enumerate(pc):
        ax.bar(x + (i - 1) * 0.27, [res[(vn, c)]["objective"] - best for vn in VARIANTS], 0.27,
               yerr=[res[(vn, c)]["objective_std"] for vn in VARIANTS], label=heads[cols.index(c)])
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(list(VARIANTS), rotation=30, fontsize=8)
    ax.set_ylim(-0.06, 0.045); ax.set_ylabel("score - best fixed (> 0 = beats fixed decay)")
    ax.legend(fontsize=7, loc="lower left"); ax.set_title("Patch-level labels (bars below -0.06 are clipped)")
    fig.tight_layout(); fig.savefig(OUT / "variants.png", dpi=120); plt.close(fig)


def figure(rows, sets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for ax, m, lab in [(axes[0], "ghost_ratio", "ghost ratio (lower is better)"),
                       (axes[1], "static_recall_unseen", "static recall, out of view (higher is better)")]:
        for n, ls in [("none", ":"), ("fixed_2s", "--"), ("fixed_0.25s", "-.")]:
            ax.axhline(rows[n][m][0], color="k", ls=ls, lw=1, label=n)
        for n, (kind, p, _) in sets.items():
            r = rows[n]
            if kind == "pixel":
                c = plt.cm.viridis(min(p[1] / 0.1, 1.0))      # colour = false-alarm rate
                mk = {0: "o", 0.1: "s", 0.25: "^", 0.5: "D"}[p[0]]  # marker = miss rate
            else:
                c, mk = "C3", "*"
            ax.errorbar(r["iou"][0], r[m][0], xerr=r["iou"][1], yerr=r[m][1], fmt=mk, color=c, ms=7, capsize=2)
        ax.set_xlabel("implied pixel IoU of degraded mask (eval pooled)"); ax.set_ylabel(lab)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="gray", marker=mk, ls="", label=f"miss {m:g}") for m, mk in
         zip(RATES, "os^D")]
    h += [Line2D([], [], color=plt.cm.viridis(min(a / 0.1, 1.0)), marker="o", ls="", label=f"false alarm {a:g}") for a in [0, 0.01, 0.05, 0.1]]
    h += [Line2D([], [], color="C3", marker="*", ls="", label="20 px patch (+flip)")]
    axes[0].legend(handles=h, fontsize=7, loc="upper right")
    axes[1].legend(fontsize=7, loc="lower right")
    ax = axes[2]   # IoU hides which error type it is: plot the objective against false-alarm rate
    best = max(rows[n]["objective"] for n in BASELINES)
    for miss, c in [(0, "C0"), (0.25, "C1")]:
        pts = sorted((p[1], rows[n]["objective"]) for n, (k, p, _) in sets.items() if k == "pixel" and p[0] == miss)
        ax.plot([max(a, 1e-3) for a, _ in pts], [o for _, o in pts], "o-", color=c, label=f"pixel miss {miss:g}")
    ax.axhline(best, color="k", ls="--", lw=1, label="best fixed decay (= none)")
    ax.axhline(rows["patch_flip0"]["objective"], color="C3", ls=":", lw=1, label="perfect 20 px patch labels")
    ax.set_xscale("log"); ax.set_xlabel("pixel false-alarm rate (0 plotted at 0.001)")
    ax.set_ylabel("unseen static recall - ghost ratio"); ax.legend(fontsize=7)
    fig.suptitle("Noisy-oracle decay vs implied mask IoU (eval, 3 seeds, mean ± std)")
    fig.tight_layout(); fig.savefig(OUT / "iou_sweep.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
