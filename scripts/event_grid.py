"""B2: the first event-built map. EMVS semi-dense depth (GT poses) feeds A1's voxel grid, and a mover
classifier (oracle / round-1 CfC / event count, k3 rule from A6) decides per-cell decay.

Stages (EMVS depth maps cache to D:/datasets/liquidmap_cache/event_grid/<seq>/):
  emvs   one trailing-window EMVS depth map per reference frame (every REF_STEP-th GT frame, 30 Hz)
  map    integrate GT depth and EMVS depth into identical grids per decay mode, score, plot
PYTHONPATH=src .venv/Scripts/python scripts/event_grid.py emvs
PYTHONPATH=src .venv/Scripts/python scripts/event_grid.py map
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from gt_grid import STRIDE, VOXEL, bounds, gt_frames, load  # noqa: E402  (A1, not edited)
from grid_noisy_oracle import NoisyOracleGrid, hit_flags, lattice_hits  # noqa: E402  (A6, not edited)
from phase1_train import tensors  # noqa: E402  (A4, not edited)
from liquidmap import emvs  # noqa: E402
from liquidmap.evimo import Sequence  # noqa: E402
from liquidmap.grid import VoxelGrid, frame_voxels, metrics, neighbours, pixel_rays  # noqa: E402
from liquidmap.phase1_baselines import window_bounds  # noqa: E402
from liquidmap.phase1_data import build_sequence  # noqa: E402
from liquidmap.phase1_models import PacketCfC  # noqa: E402

torch.set_num_threads(3)   # emvs.py sets 4 on import; B1 shares the CPU

D = "D:/datasets/evimo2/npz/left_camera"
SEQS = {  # PLAN.md round-2 moving-eval list
    "scene13_dyn_test_05": f"{D}/imo/eval/scene13_dyn_test_05_000000",
    "scene16_d_dyn_test_01": f"{D}/imo_ll/eval/scene16_d_dyn_test_01_000001",
    "scene16_d_dyn_test_04": f"{D}/imo_ll/eval/scene16_d_dyn_test_04_000000",
}
TRAIN = {  # moving-train sequences used only to pick the event-map hit weight (tune stage)
    "scene15_dyn_test_03": f"{D}/imo/train/scene15_dyn_test_03_000000",
    "scene16_d_dyn_test_00": f"{D}/imo_ll/train/scene16_d_dyn_test_00_000000",
}
ALL = SEQS | TRAIN
EV_L_HIT = 0.85                    # A1's hit weight. The tune stage's F1 pick (0.25) was not adopted: it wipes map memory
L_HIT_SWEEP = [0.85, 0.4, 0.25]    # 1, 2 or 3 consistent hits before an EMVS voxel counts as occupied
CACHE = Path("D:/datasets/liquidmap_cache/event_grid")
OUT = Path("results/event_grid")
RUNS = Path("results/phase1_learned/runs")
CKPT = "cfc_s0"
REF_STEP = 2                       # GT frames are 60 Hz -> a map update every 1/30 s (A1/A6 rate; k3 needs it)
WINDOWS = (0.25, 0.5)              # trailing event window (s); smallest reaching TARGET_BASELINE
TARGET_BASELINE, MIN_BASELINE, MAX_POSE_GAP = 0.05, 0.02, 0.05
MAX_EVENTS = 300_000               # shortcut: uniform subsample to keep a segment ~10 s on 3 threads
DEPTHS = emvs.inverse_depth_planes(0.2, 3.0, 100)
EXTRACT = {"C": 30, "ksize": 21, "median": 5}   # A2's train-tuned semi-dense threshold
MOVER_DILATE = 7                   # px, A2's mover margin; EMVS puts mover edges just outside the mask
VAL_FPR = 0.02                     # classifier threshold: 2% static-patch false alarms on A4's val seq
PATCH, WIN = 20, 0.05
FIXED = "fixed_2s"                 # A1's train pick
MODES = ["none", FIXED, "oracle", "oracle_k3", "cfc_k3", "cfc_iou_k3", "count_k3"]
FIG_MODES = ["none", FIXED, "oracle_k3", "cfc_k3", "count_k3"]


# ---------------------------------------------------------------- stage 1: EMVS depth per reference frame
def compute_emvs(name):
    seq = Sequence(ALL[name])
    frames, _ = gt_frames(seq)
    T_wcs = np.array([f.T_wc for f in seq.frames])
    C_w, fts = T_wcs[:, :3, 3], seq.frame_ts
    lut = emvs.undistort_lut(seq.K, seq.D, seq.width, seq.height)
    out = CACHE / name
    out.mkdir(parents=True, exist_ok=True)
    for i, _, _ in frames[::REF_STEP]:
        f = out / f"{i:05d}.npz"
        if f.exists():
            continue
        tr = fts[i]
        for w in WINDOWS:   # trailing window: only past events, so the map is causal
            sel = (fts >= tr - w) & (fts <= tr)
            base = np.linalg.norm(C_w[sel] - C_w[i], axis=1).max()
            if base >= TARGET_BASELINE:
                break
        inside = fts[(fts >= tr - w - MAX_POSE_GAP) & (fts <= tr + MAX_POSE_GAP)]
        if base < MIN_BASELINE or tr - w < fts[0] or np.diff(inside).max() > MAX_POSE_GAP:
            print(f"{name} frame {i}: skipped (baseline {base:.3f} m)", flush=True)
            continue
        tic = time.time()
        t, x, y, _ = emvs.events(seq, tr - w, tr)
        n_all = len(t)
        if n_all > MAX_EVENTS:
            k = np.linspace(0, n_all - 1, MAX_EVENTS).astype(np.int64)
            t, x, y = t[k], x[k], y[k]
        dsi = emvs.build_dsi(t, x, y, fts, T_wcs, T_wcs[i], seq.K, seq.D, lut, DEPTHS, seq.width, seq.height)
        conf, depth = emvs.dsi_maxima(dsi, DEPTHS)
        del dsi
        np.savez_compressed(f, conf=conf, depth=depth, window=w, baseline=base, n_events=n_all, ts=tr)
        print(f"{name} frame {i} t={tr:.2f} w={w} base={base:.3f} ev={n_all} {time.time() - tic:.1f}s", flush=True)


# ---------------------------------------------------------------- classifier patch scores
def thresholds():
    r = np.load(RUNS / f"{CKPT}.npz")
    from liquidmap.phase1_baselines import best_threshold
    out = {}
    for key, s in (("cfc", r["val_score"]), ("count", np.log1p(r["val_count"].astype(np.float64)))):
        lab = r["val_label"].astype(bool)
        thr = float(np.quantile(s[~lab], 1 - VAL_FPR))
        out[key] = {"thr": thr, "val_tpr": float((s[lab] > thr).mean()), "val_fpr": float((s[~lab] > thr).mean())}
        if key == "cfc":
            ti, iou = best_threshold(s, lab)
            out["cfc_iou"] = {"thr": ti, "val_iou": iou, "val_tpr": float((s[lab] >= ti).mean()),
                              "val_fpr": float((s[~lab] >= ti).mean())}
    return out


def patch_scores(name):
    """{window index: (cfc logit [24,32], log1p count [24,32], GT label [24,32])}; NaN/-1 = patch not scored.
    Uses the phase-1 rule (patches with >= 20 labelled events), so 'scored' depends on GT labels."""
    p = Path(ALL[name])
    f = Path("D:/datasets/liquidmap_cache/phase1/eval") / f"{p.name}.npz"
    if not f.exists():
        f = Path("D:/datasets/liquidmap_cache/phase1/train") / f"{p.name}.npz"   # A4's val seq keeps all patches
    if not f.exists() or (p.name != "scene15_dyn_test_03_000000" and "train" in str(f)):
        f = CACHE / f"phase1_{p.name}.npz"
        if not f.exists():
            np.savez(f, **build_sequence(p, drop_rates=(0.0,)))
    d = dict(np.load(f))
    ck = torch.load(RUNS / f"{CKPT}.pt")
    model = PacketCfC(ck["mu"].numel())
    model.load_state_dict(ck["state"])
    model.eval()
    with torch.no_grad():
        logit = model(*tensors(d, "00", ck["mu"], ck["sd"])).numpy()
    out = {}
    for w in np.unique(d["window"]):
        m = d["window"] == w
        a = np.full((3, 24 * 32), np.nan)
        a[0, d["patch"][m]] = logit[m]
        a[1, d["patch"][m]] = np.log1p(d["count_00"][m])
        a[2, d["patch"][m]] = d["label"][m]
        out[int(w)] = a.reshape(3, 24, 32)
    return out, logit, d["label"], np.log1p(d["count_00"])


# ---------------------------------------------------------------- stage 2: maps
def run_map(name, thr, keep_final=False, gif=False, ev_l_hit=EV_L_HIT, modes=None, extra=None):
    """extra: {label: ({window: score [24,32], NaN = unscored}, threshold)} for more classifiers (mode '<label>_k3')."""
    seq = Sequence(ALL[name])
    frames, _ = gt_frames(seq)
    keys = {i: (dk, mk) for i, dk, mk in frames}
    rays4 = pixel_rays(seq.K, seq.D, seq.width, seq.height, STRIDE)
    full = pixel_rays(seq.K, seq.D, seq.width, seq.height, 1)
    lo, hi = bounds(seq, frames, *pixel_rays(seq.K, seq.D, seq.width, seq.height, 8))
    scores, logit, plab, logc = patch_scores(name)
    t_first = float(window_bounds(seq)[0, 0])
    segs = sorted(CACHE.joinpath(name).glob("*.npz"))
    t0 = seq.frames[frames[0][0]].ts
    kernel = np.ones((MOVER_DILATE,) * 2, np.uint8)

    def make(mode, l_hit):
        if mode == "none":
            g = VoxelGrid(lo, hi, VOXEL)
        elif mode == FIXED:
            g = VoxelGrid(lo, hi, VOXEL, half_life=2.0)
        else:
            g = NoisyOracleGrid(lo, hi, VOXEL, k=3 if mode.endswith("k3") else 0)
        g.l_hit = l_hit
        return g

    modes = modes or MODES
    grids = {src: {m: make(m, 0.85 if src == "gt" else ev_l_hit) for m in modes} for src in ("gt", "event")}
    g0 = grids["gt"]["none"]
    series = {src: {m: [] for m in modes} for src in grids}
    density, snaps, cls_conf = [], [], {k: np.zeros(4) for k in ("cfc", "cfc_iou", "count")}
    for f in segs:
        i = int(f.stem)
        s = np.load(f)
        est = emvs.semi_dense(s["conf"], s["depth"], **EXTRACT)
        depth, mover = load(seq, *keys[i])
        T = seq.frames[i].T_wc
        t = seq.frames[i].ts - t0
        valid = depth > 0
        density.append(((est > 0) & valid).sum() / max(valid.sum(), 1))
        mv_dil = cv2.dilate(mover.astype(np.uint8), kernel) > 0
        # causal: patch scores of the last full 50 ms window ending at or before the reference time
        w = int((seq.frames[i].ts - t_first) // WIN) - 1
        a = scores.get(w, np.full((3, 24, 32), np.nan))
        with np.errstate(invalid="ignore"):
            pm = {"cfc": a[0] > thr["cfc"]["thr"], "cfc_iou": a[0] >= thr["cfc_iou"]["thr"],
                  "count": a[1] > thr["count"]["thr"]}
            for k, (sw, th) in (extra or {}).items():
                pm[k] = sw.get(w, np.full((24, 32), np.nan)) > th
        for k, m in pm.items():
            cls_conf.setdefault(k, np.zeros(4))
            sc = ~np.isnan(a[2])
            g = a[2][sc] == 1
            cls_conf[k] += [(m[sc] & g).sum(), (m[sc] & ~g).sum(), g.sum(), (~g).sum()]
        pix = {k: np.kron(m, np.ones((PATCH, PATCH), bool)) for k, m in pm.items()}
        pix["oracle"] = mv_dil

        src_in = {"gt": (depth, mover, rays4), "event": (est, mv_dil, full)}
        fvs = {sname: frame_voxels(g0, dep, mv, T, *r, full_rays=full) for sname, (dep, mv, r) in src_in.items()}
        cur = neighbours(g0, np.union1d(fvs["gt"]["cur_mover"], fvs["event"]["cur_mover"]))
        for sname, (dep, _, (rays, u, v)) in src_in.items():
            fv = fvs[sname]
            h, inv, sel = lattice_hits(g0, dep, T, rays, u, v)
            assert np.array_equal(h, fv["hit"])
            hp = {k: hit_flags(len(h), inv, sel, lab[v, u]) for k, lab in pix.items()}
            for mode, g in grids[sname].items():
                if isinstance(g, NoisyOracleGrid):
                    g.integrate(t, fv, hp[mode.removesuffix("_k3")])
                else:
                    g.integrate(t, fv)
                series[sname][mode].append(metrics(g, fv, t, cur))
        ref = grids["gt"]["oracle"].occupied()   # ghost-free GT-depth map = reference occupancy
        ref_idx = np.flatnonzero(ref)
        ref_dil = np.zeros(len(ref), bool)
        ref_dil[neighbours(g0, ref_idx)] = True
        for mode, g in grids["event"].items():
            occ = np.flatnonzero(g.occupied())
            ev_dil = np.zeros(len(ref), bool)
            ev_dil[neighbours(g0, occ)] = True
            series["event"][mode][-1].update(
                precision=float(ref_dil[occ].mean()) if len(occ) else np.nan,
                recall=float(ev_dil[ref_idx].mean()) if len(ref_idx) else np.nan,
                precision_strict=float(ref[occ].mean()) if len(occ) else np.nan,
                recall_strict=float(np.isin(ref_idx, occ).mean()) if len(ref_idx) else np.nan)
        if gif:
            snaps.append({m: snapshot(grids["event"][m], cur) for m in ("none", "cfc_k3")}
                         | {"gt": snapshot(grids["gt"]["none"], cur), "t": t, "cam": T[:3, 3].copy()})
    traj = np.array([seq.frames[int(f.stem)].T_wc[:3, 3] for f in segs])
    summ = {src: {m: {k: float(np.nanmean([x.get(k, np.nan) for x in ss]))
                      for k in ("ghost_ratio", "ghost", "occupied", "static_recall", "static_recall_unseen",
                                "precision", "recall", "precision_strict", "recall_strict")}
                  for m, ss in d.items()} for src, d in series.items()}
    cls = {k: {"patch_tpr": c[0] / max(c[2], 1), "patch_fpr": c[1] / max(c[3], 1)} for k, c in cls_conf.items()}
    from liquidmap.phase1_baselines import roc_auc
    info = {"n_frames": len(segs), "duration_s": float(t), "emvs_density": float(np.mean(density)),
            "grid_shape": list(g0.shape), "cfc_auc": roc_auc(logit, plab), "count_auc": roc_auc(logc, plab),
            "classifier_at_ref_frames": cls,
            "camera_travel_m": float(np.linalg.norm(np.diff(traj, axis=0), axis=1).sum())}
    final = {"grids": grids, "cur": cur, "traj": traj} if keep_final else None
    return summ, series, info, final, snaps


def snapshot(g, cur):
    occ = np.flatnonzero(g.occupied())
    c = np.zeros(len(g.L), bool)
    c[cur] = True
    return g.centers(occ).astype(np.float32), g.mover[occ] & ~c[occ]


def colours(g, cur):
    occ = np.flatnonzero(g.occupied())
    c = np.zeros(len(g.L), bool)
    c[cur] = True
    ghost, movr = g.mover[occ] & ~c[occ], g.mover[occ] & c[occ]
    col = np.where(ghost[:, None], [[0.85, 0.1, 0.1]], np.where(movr[:, None], [[0.1, 0.4, 0.9]], [[0.55, 0.55, 0.55]]))
    o = np.argsort(ghost)   # ghosts drawn on top
    return g.centers(occ)[o], col[o], int(ghost.sum()), len(occ)


def figure(name, final, density):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("GT depth, no decay", "gt", "none"), ("GT depth, oracle k3", "gt", "oracle_k3")]
    panels += [(f"EMVS events, {m}", "event", m) for m in FIG_MODES]
    n = len(panels)
    fig = plt.figure(figsize=(3.6 * n, 7.5))
    tr = final["traj"]
    for c, (label, src, m) in enumerate(panels):
        xyz, col, ng, no = colours(final["grids"][src][m], final["cur"])
        ax = fig.add_subplot(2, n, c + 1, projection="3d")
        ax.scatter(*xyz.T, c=col, s=0.6 if src == "gt" else 2, depthshade=False)
        ax.plot(*tr.T, "k-", lw=1)
        ax.set_title(f"{label}\nghost {ng} / occ {no}", fontsize=9)
        ax.tick_params(labelsize=6)
        ax2 = fig.add_subplot(2, n, n + c + 1)
        ax2.scatter(xyz[:, 0], xyz[:, 1], c=col, s=0.6 if src == "gt" else 2)
        ax2.plot(tr[:, 0], tr[:, 1], "k-", lw=1)
        ax2.set_aspect("equal")
        ax2.tick_params(labelsize=6)
        ax2.set_xlabel("x (m)", fontsize=7)
    fig.suptitle(f"Final map, {name}: GT-depth map vs event-built map (EMVS depth on {100 * density:.1f}% of GT-valid pixels, so edges only). "
                 "Top: 3D; bottom: top-down x-y. Red = ghost, blue = current mover, grey = static, black = camera path",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"final_map_{name}.png", dpi=110)
    plt.close(fig)


def make_gif(name, snaps, traj):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    allp = np.concatenate([s["gt"][0] for s in snaps] + [traj])
    lo, hi = allp.min(0), allp.max(0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    heads = [("gt", "GT depth, no decay"), ("none", "events (EMVS), no decay"), ("cfc_k3", "events (EMVS), CfC k3 decay")]

    def draw(k):
        s = snaps[k]
        for ax, (key, title) in zip(axes, heads):
            ax.clear()
            xyz, ghost = s[key]
            o = np.argsort(ghost)
            ax.scatter(xyz[o, 0], xyz[o, 1], c=np.where(ghost[o, None], [[0.85, 0.1, 0.1]], [[0.45, 0.45, 0.45]]),
                       s=0.5 if key == "gt" else 2)
            ax.plot(traj[:k + 1, 0], traj[:k + 1, 1], "k-", lw=1)
            ax.plot(*s["cam"][:2], "ko", ms=4)
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
            ax.set_title(f"{title}\n{len(xyz)} occ, {int(ghost.sum())} ghost", fontsize=9)
        fig.suptitle(f"{name}, top-down, t = {s['t']:.1f} s (red = ghost)", fontsize=10)

    FuncAnimation(fig, draw, frames=len(snaps)).save(OUT / f"build_{name}.gif", writer=PillowWriter(fps=5))
    plt.close(fig)


def f1(p, r):
    return 2 * p * r / max(p + r, 1e-9)


def tune():
    """Sensitivity of the event map to the hit weight on moving-train sequences: mean F1 (1-voxel
    tolerance) of the no-decay event map against the ghost-free GT-depth map, plus unseen static recall.
    Reported only; the main run keeps A1's weight (see README)."""
    thr = thresholds()
    res = {}
    for lh in L_HIT_SWEEP:
        for name in TRAIN:
            summ = run_map(name, thr, ev_l_hit=lh, modes=["none", "oracle"])[0]["event"]["none"]
            res.setdefault(str(lh), {})[name] = summ
            print(lh, name, {k: round(v, 3) for k, v in summ.items()}, flush=True)
    score = {lh: float(np.mean([f1(r["precision"], r["recall"]) for r in d.values()])) for lh, d in res.items()}
    pick = max(score, key=score.get)
    json.dump({"objective": "mean F1(precision, recall), 1-voxel tolerance, event map none vs GT oracle map",
               "f1": score, "pick": float(pick), "per_seq": res}, open(OUT / "tune.json", "w"), indent=1)
    print("F1", score, "pick", pick)


def main_map(fig_seq):
    OUT.mkdir(parents=True, exist_ok=True)
    print("event-map l_hit:", EV_L_HIT, flush=True)
    thr = thresholds()
    print("thresholds (picked on A4 val seq scene15_dyn_test_03):", thr, flush=True)
    res = {}
    for name in SEQS:
        tic = time.time()
        summ, series, info, final, snaps = run_map(name, thr, keep_final=True, gif=(name == fig_seq), ev_l_hit=EV_L_HIT)
        res[name] = {"info": info, "summary": summ,
                     "series": {src: {m: {k: [x.get(k) for x in ss] for k in ("t", "ghost_ratio", "precision", "recall")}
                                      for m, ss in d.items()} for src, d in series.items()}}
        print(name, info, f"{time.time() - tic:.0f}s", flush=True)
        figure(name, final, info["emvs_density"])
        if snaps:
            make_gif(name, snaps, final["traj"])
    keys = ["precision", "recall", "precision_strict", "recall_strict", "ghost_ratio", "ghost", "static_recall_unseen", "occupied"]
    lines = ["| map | decay | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for src in ("gt", "event"):
        for m in MODES:
            vals = [np.nanmean([r["summary"][src][m][k] for r in res.values()]) for k in keys]
            lines.append(f"| {src} | {m} | " + " | ".join(
                "–" if np.isnan(v) else f"{v:.0f}" if k in ("ghost", "occupied") else f"{v:.3f}"
                for k, v in zip(keys, vals)) + " |")
    lines += ["", "Per sequence (event map): precision / recall / ghost ratio / unseen static recall", "",
              "| sequence | frames | travel (m) | EMVS density | " + " | ".join(MODES) + " |", "|---|---|---|---|" + "---|" * len(MODES)]
    for n, r in res.items():
        lines.append(f"| {n} | {r['info']['n_frames']} | {r['info']['camera_travel_m']:.2f} | {100 * r['info']['emvs_density']:.1f}% | "
                     + " | ".join("{precision:.2f} / {recall:.2f} / {ghost_ratio:.3f} / {static_recall_unseen:.3f}".format(
                         **r["summary"]["event"][m]) for m in MODES) + " |")
    lines += ["", "Per sequence (GT-depth map): ghost ratio / unseen static recall", "",
              "| sequence | " + " | ".join(MODES) + " |", "|---|" + "---|" * len(MODES)]
    for n, r in res.items():
        lines.append(f"| {n} | " + " | ".join("{ghost_ratio:.3f} / {static_recall_unseen:.3f}".format(
            **r["summary"]["gt"][m]) for m in MODES) + " |")
    lines += ["", "Classifiers on these sequences (all scored patches; at reference frames: patch TPR / FPR)", "",
              "| sequence | CfC AUC | count AUC | cfc | cfc_iou | count |", "|---|---|---|---|---|---|"]
    for n, r in res.items():
        c = r["info"]["classifier_at_ref_frames"]
        lines.append(f"| {n} | {r['info']['cfc_auc']:.3f} | {r['info']['count_auc']:.3f} | " + " | ".join(
            f"{c[k]['patch_tpr']:.2f} / {c[k]['patch_fpr']:.3f}" for k in ("cfc", "cfc_iou", "count")) + " |")
    (OUT / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    json.dump({"settings": {"seqs": SEQS, "ref_step_gt_frames": REF_STEP, "windows_s": WINDOWS, "max_events": MAX_EVENTS,
                            "extract": EXTRACT, "mover_dilate_px": MOVER_DILATE, "voxel_m": VOXEL, "gt_pixel_stride": STRIDE,
                            "checkpoint": CKPT, "event_l_hit": EV_L_HIT, "val_fpr": VAL_FPR, "thresholds": thr, "modes": MODES},
               "results": res}, open(OUT / "metrics.json", "w"))


# ---------------------------------------------------------------- round-2 classifier (B1)
V2_RUNS = Path("results/phase1_v2/runs")
V2_CACHE = Path("D:/datasets/liquidmap_cache/phase1_v2")
V2_ARM, V2_SEEDS = "cfc_drop", range(5)
V2_VAL = "imo__train__scene13_dyn_test_01_000000"   # B1's held-out train (validation) sequence
V2_FILES = {"scene13_dyn_test_05": "imo__eval__scene13_dyn_test_05_000000",
            "scene16_d_dyn_test_01": "imo_ll__eval__scene16_d_dyn_test_01_000001",
            "scene16_d_dyn_test_04": "imo_ll__eval__scene16_d_dyn_test_04_000000"}


def window_rank(score, window):
    """Within-window percentile rank in (0, 1]: the model is trained and scored for within-window ranking,
    and its raw scores shift between windows and sequences."""
    out = np.empty(len(score))
    for w in np.unique(window):
        m = np.flatnonzero(window == w)
        out[m] = (np.argsort(np.argsort(score[m])) + 1) / len(m)
    return out


def v2_scores():
    """Frozen B1 checkpoint scores (drop 0%), saved by B1's train script next to each .pt, aligned with
    B1's cache rows. Thresholds per seed on B1's validation sequence: 2% static-patch false alarms (as
    round 1) and B1's best-IoU rule. Returns {seed: {"thr", "iou_thr", "val", seq: {window: [24,32]}}}."""
    from liquidmap.phase1_baselines import best_threshold, roc_auc
    vd = np.load(V2_CACHE / f"{V2_VAL}__00.npz")
    val_lab, val_win = vd["label"].astype(bool), vd["window"]
    out = {}
    for sd in V2_SEEDS:
        r = np.load(V2_RUNS / f"{V2_ARM}_s{sd}.npz")
        vs = r["val_score"]
        vr = window_rank(vs, val_win)
        o_rank = float(np.quantile(vr[~val_lab], 1 - VAL_FPR))
        thr = float(np.quantile(vs[~val_lab], 1 - VAL_FPR))
        ti = best_threshold(vs, val_lab)[0]
        o = {"thr": thr, "iou_thr": ti, "val": {
            "auc": roc_auc(vs, val_lab), "tpr": float((vs[val_lab] > thr).mean()), "fpr": float((vs[~val_lab] > thr).mean()),
            "iou_tpr": float((vs[val_lab] > ti).mean()), "iou_fpr": float((vs[~val_lab] > ti).mean()),
            "rank_tpr": float((vr[val_lab] > o_rank).mean()), "rank_fpr": float((vr[~val_lab] > o_rank).mean())},
            "rank_thr": o_rank}
        for name, fn in V2_FILES.items():
            d = np.load(V2_CACHE / f"{fn}__00.npz")
            sc = r[f"score/00/{fn.split('__')[-1]}"]
            for key, val in ((name, sc), (name + "/rank", window_rank(sc, d["window"]))):
                per = {}
                for w in np.unique(d["window"]):
                    m = d["window"] == w
                    a = np.full(24 * 32, np.nan)
                    a[d["patch"][m]] = val[m]
                    per[int(w)] = a.reshape(24, 32)
                o[key] = per
            o.setdefault("auc", {})[name] = roc_auc(sc, d["label"])
        out[sd] = o
    return out


def main_v2():
    thr = thresholds()
    v2 = v2_scores()
    modes = ["none", FIXED, "oracle", "oracle_k3", "cfc_k3"] + [f"v2_s{sd}_k3" for sd in V2_SEEDS] + [f"v2iou_s{sd}_k3" for sd in V2_SEEDS] \
        + [f"v2rank_s{sd}_k3" for sd in V2_SEEDS]
    res = {}
    for name in SEQS:
        tic = time.time()
        extra = {f"v2_s{sd}": (v2[sd][name], v2[sd]["thr"]) for sd in V2_SEEDS}
        extra |= {f"v2iou_s{sd}": (v2[sd][name], v2[sd]["iou_thr"]) for sd in V2_SEEDS}
        extra |= {f"v2rank_s{sd}": (v2[sd][name + "/rank"], v2[sd]["rank_thr"]) for sd in V2_SEEDS}
        summ, _, info, _, _ = run_map(name, thr, modes=modes, extra=extra)
        res[name] = {"summary": summ, "classifier_at_ref_frames": info["classifier_at_ref_frames"],
                     "v2_auc": {sd: v2[sd]["auc"][name] for sd in V2_SEEDS}}
        print(name, f"{time.time() - tic:.0f}s", flush=True)
    keys = ["precision", "recall", "ghost_ratio", "static_recall_unseen", "occupied"]

    def agg(src, prefix, k):   # macro over sequences per seed, then mean/std over seeds
        v = [np.mean([r["summary"][src][f"{prefix}_s{sd}_k3"][k] for r in res.values()]) for sd in V2_SEEDS]
        return float(np.mean(v)), float(np.std(v))

    lines = ["", f"## Round-2 classifier (B1 {V2_ARM}, 5 seeds, mean ± std over seeds; macro over the 3 sequences)", "",
             "| map | decay | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for src in ("gt", "event"):
        for m in ["none", FIXED, "oracle_k3", "cfc_k3"]:
            lines.append(f"| {src} | {m} | " + " | ".join(
                "–" if np.isnan(v := np.nanmean([r["summary"][src][m][k] for r in res.values()])) else f"{v:.3f}" if k != "occupied" else f"{v:.0f}"
                for k in keys) + " |")
        for pre, lab in (("v2", "round-2 CfC k3 (2% val FPR)"), ("v2iou", "round-2 CfC k3 (best-IoU thr)"),
                         ("v2rank", "round-2 CfC k3 (within-window rank, 2% val FPR)")):
            lines.append(f"| {src} | {lab} | " + " | ".join(
                "–" if np.isnan(agg(src, pre, k)[0]) else (f"{agg(src, pre, k)[0]:.3f} ± {agg(src, pre, k)[1]:.3f}" if k != "occupied"
                                                          else f"{agg(src, pre, k)[0]:.0f}") for k in keys) + " |")
    lines += ["", "Per sequence, event map, ghost ratio / unseen static recall (round-2 = mean over 5 seeds):", "",
              "| sequence | none | oracle_k3 | round-1 cfc_k3 | round-2 k3 (2% FPR) | round-2 k3 (IoU thr) | round-2 k3 (rank) | round-2 AUC | round-2 patch TPR / FPR at ref frames (2% ; IoU ; rank) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for n, r in res.items():
        e = r["summary"]["event"]
        f = lambda m: f"{e[m]['ghost_ratio']:.3f} / {e[m]['static_recall_unseen']:.3f}"  # noqa: E731
        mean = lambda pre, k: np.mean([e[f"{pre}_s{sd}_k3"][k] for sd in V2_SEEDS])  # noqa: E731
        c = r["classifier_at_ref_frames"]
        ct = lambda pre, k: np.mean([c[f"{pre}_s{sd}"][k] for sd in V2_SEEDS])  # noqa: E731
        lines.append(f"| {n} | {f('none')} | {f('oracle_k3')} | {f('cfc_k3')} | "
                     f"{mean('v2', 'ghost_ratio'):.3f} / {mean('v2', 'static_recall_unseen'):.3f} | "
                     f"{mean('v2iou', 'ghost_ratio'):.3f} / {mean('v2iou', 'static_recall_unseen'):.3f} | "
                     f"{mean('v2rank', 'ghost_ratio'):.3f} / {mean('v2rank', 'static_recall_unseen'):.3f} | "
                     f"{np.mean(list(r['v2_auc'].values())):.3f} | "
                     f"{ct('v2', 'patch_tpr'):.2f} / {ct('v2', 'patch_fpr'):.3f} ; {ct('v2iou', 'patch_tpr'):.2f} / {ct('v2iou', 'patch_fpr'):.3f} ; {ct('v2rank', 'patch_tpr'):.2f} / {ct('v2rank', 'patch_fpr'):.3f} |")
    with open(OUT / "table.md", "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    m = json.load(open(OUT / "metrics.json")) if (OUT / "metrics.json").exists() else {}   # D1 reruns v2 into a new OUT
    m["round2"] = {"arm": V2_ARM, "runs": str(V2_RUNS), "seeds": list(V2_SEEDS), "val_seq": V2_VAL,
                   "thresholds": {sd: {k: v2[sd][k] for k in ("thr", "iou_thr", "rank_thr", "val")} for sd in V2_SEEDS},
                   "results": res}
    json.dump(m, open(OUT / "metrics.json", "w"))


def self_check():
    """Synthetic: a static plane seen by EMVS-like sparse points must give precision 1 against itself."""
    g = VoxelGrid([-1, -1, 0], [1, 1, 2], 0.05)
    rays, u, v = pixel_rays(np.array([[100., 0, 32], [0, 100, 24], [0, 0, 1]]), None, 64, 48, 1)
    depth = np.zeros((48, 64), np.float32)
    depth[::7, ::5] = 1.0
    fv = frame_voxels(g, depth, np.zeros_like(depth, bool), np.eye(4), rays, u, v)
    g.integrate(0.0, fv)
    occ = np.flatnonzero(g.occupied())
    assert len(occ) and np.allclose(g.centers(occ)[:, 2], 1.025), "sparse points must land on the z=1 plane"
    assert not np.intersect1d(fv["free"], occ).size


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["emvs", "tune", "map", "v2", "check"])
    ap.add_argument("--seqs", nargs="*", default=list(SEQS))
    ap.add_argument("--fig-seq", default="scene13_dyn_test_05")
    a = ap.parse_args()
    if a.stage == "check":
        self_check(); print("ok")
    elif a.stage == "v2":
        main_v2()
    elif a.stage == "tune":
        tune()
    elif a.stage == "emvs":
        for n in a.seqs:
            compute_emvs(n)
    else:
        main_map(a.fig_seq)
