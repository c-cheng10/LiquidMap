"""Phase 2 baseline: voxel grid from EVIMO2 GT depth + pose, ghost walls under different decay modes.

Tunes the fixed half-life and the oracle mover half-life on train, then scores every mode on eval.
Writes results/grid/{metrics.json, table.md, *.png}. Usage:
    PYTHONPATH=src .venv/Scripts/python scripts/gt_grid.py [--quick]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from liquidmap.evimo import Sequence, list_sequences
from liquidmap.grid import VoxelGrid, frame_voxels, metrics, neighbours, pixel_rays, save_ply

OUT = Path("results/grid")
VOXEL = 0.03
STRIDE = 4          # integrate every 4th pixel in u and v
FRAME_STEP = 2      # GT is 60 Hz; integrate at 30 Hz
EVAL_EVERY = 3      # metrics every 3rd integrated frame (10 Hz)
FIG_SEQ = "scene14_dyn_test_04_000000"

CONFIGS = {"none": {}}
CONFIGS.update({f"fixed_{h:g}s": {"half_life": h} for h in [0.25, 0.5, 1, 2, 4, 8]})
CONFIGS.update({f"oracle_{h:g}s": {"mover_half_life": h} for h in [0.02, 0.05, 0.1, 0.25, 0.5]})
METRICS = ["ghost_ratio", "ghost", "static_recall", "static_recall_unseen", "free_conflict", "occupied"]


def gt_frames(seq):
    """(frame index, depth key, mask key) per frame with GT.

    Fix for evimo.py: in some sequences (e.g. eval scene13_dyn_test_05) the depth/mask npz keys
    start at 0 while frame ids start later (134), so depth_m(i) raises KeyError. Keys are
    id - (first meta frame id) there; with an offset of 0 this is the usual id lookup.
    """
    meta = np.load(seq.path / "dataset_info.npz", allow_pickle=True)["meta"].item()
    keys = set(seq._depth.files)
    off = min(int(f["id"]) for f in meta["frames"]) - min(int(k.split("_")[-1]) for k in keys)
    out = []
    for i, f in enumerate(seq.frames):
        k = f.id - off
        if f"depth_{k:010d}" in keys:
            out.append((i, f"depth_{k:010d}", f"mask_{k:010d}"))
    return out, off


def load(seq, dk, mk):
    depth = seq._depth[dk].astype(np.float32) / 1000.0
    m = seq._mask[mk] // 1000
    return depth, np.isin(m, list(seq.movers))


def bounds(seq, frames, rays, u, v):
    pts = [seq.frames[i].T_wc[:3, 3][None] for i, _, _ in frames]
    for i, dk, mk in frames[::10]:
        d = load(seq, dk, mk)[0][v, u]
        T = seq.frames[i].T_wc
        pts.append(T[:3, 3] + (rays[d > 0] @ T[:3, :3].T) * d[d > 0, None])
    pts = np.concatenate(pts)
    return np.percentile(pts, 0.5, 0) - 0.15, np.percentile(pts, 99.5, 0) + 0.15


def run_sequence(path, configs, keep_final=False):
    seq = Sequence(path)
    frames, off = gt_frames(seq)
    rays, u, v = pixel_rays(seq.K, seq.D, seq.width, seq.height, STRIDE)
    full = pixel_rays(seq.K, seq.D, seq.width, seq.height, 1)
    lo, hi = bounds(seq, frames, *pixel_rays(seq.K, seq.D, seq.width, seq.height, 8))
    grids = {n: VoxelGrid(lo, hi, VOXEL, **kw) for n, kw in configs.items()}
    g0 = next(iter(grids.values()))
    series = {n: [] for n in configs}
    for k, (i, dk, mk) in enumerate(frames[::FRAME_STEP]):
        depth, mover = load(seq, dk, mk)
        fv = frame_voxels(g0, depth, mover, seq.frames[i].T_wc, rays, u, v, full_rays=full)
        t = seq.frames[i].ts - seq.frames[frames[0][0]].ts
        is_eval = k % EVAL_EVERY == 0
        cur = neighbours(g0, fv["cur_mover"]) if is_eval else None
        for n, g in grids.items():
            before = g.occupied() if is_eval else None
            g.integrate(t, fv)
            if is_eval:
                series[n].append(metrics(g, fv, t, cur, occ_before=before))
    P = np.array([seq.frames[i].T_wc[:3, 3] for i, _, _ in frames])
    info = {"frames_total": len(seq.frames), "frames_gt": len(frames), "key_offset": off,
            "grid_shape": list(g0.shape), "movers": sorted(seq.movers),
            "camera_travel_m": float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())}
    final = {"grids": grids, "cur": neighbours(g0, fv["cur_mover"]), "traj": P} if keep_final else None
    return series, info, final


def summarize(series):
    return {m: float(np.nanmean([s.get(m, np.nan) for s in series])) for m in METRICS}


def run_split(split, configs, quick, keep=None):
    res, finals = {}, {}
    for p in list_sequences(split)[: 2 if quick else None]:
        t0 = time.time()
        series, info, final = run_sequence(p, configs, keep_final=(p.name == keep))
        res[p.name] = {"info": info, "summary": {n: summarize(s) for n, s in series.items()},
                       "series": {n: {m: [s.get(m) for s in ss] for m in ["t", "ghost_ratio", "ghost"]}
                                  for n, ss in series.items()}}
        if final:
            finals = final
        print(f"{split} {p.name}: {info['frames_gt']} GT frames, {time.time() - t0:.0f}s, "
              + ", ".join(f"{n} g={res[p.name]['summary'][n]['ghost_ratio']:.3f}"
                          f" r={res[p.name]['summary'][n]['static_recall']:.3f}" for n in configs), flush=True)
    return res, finals


def macro(res, name, m):
    return float(np.nanmean([r["summary"][name][m] for r in res.values()]))


def objective(res, name):
    return macro(res, name, "static_recall") - macro(res, name, "ghost_ratio")


def figures(final, eval_res, primary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(5 * len(primary), 9))
    for c, (label, n) in enumerate(primary.items()):
        g = final["grids"][n]
        occ = np.flatnonzero(g.occupied())
        cur = np.zeros(len(g.L), bool)
        cur[final["cur"]] = True
        ghost = g.mover[occ] & ~cur[occ]
        movr = g.mover[occ] & cur[occ]
        xyz = g.centers(occ)
        col = np.where(ghost[:, None], [[0.85, 0.1, 0.1]], np.where(movr[:, None], [[0.1, 0.4, 0.9]], [[0.6, 0.6, 0.6]]))
        ax = fig.add_subplot(2, len(primary), c + 1, projection="3d")
        ax.scatter(*xyz.T, c=col, s=1, depthshade=False)
        ax.plot(*final["traj"].T, "k-", lw=1)
        ax.set_title(f"{label}\nghost {ghost.sum()} / occupied {len(occ)} voxels")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax2 = fig.add_subplot(2, len(primary), len(primary) + c + 1)
        o = np.argsort(ghost)   # draw ghosts on top
        ax2.scatter(xyz[o, 0], xyz[o, 1], c=col[o], s=2)
        ax2.plot(final["traj"][:, 0], final["traj"][:, 1], "k-", lw=1)
        ax2.set_aspect("equal"); ax2.set_xlabel("x (m)"); ax2.set_ylabel("y (m)")
        ax2.set_title("top-down (x-y); red = ghost, blue = current mover")
        if c == 0:
            rgb = (col * 255).astype(int)
            save_ply(OUT / f"final_map_{FIG_SEQ}_{n}.ply", xyz, rgb)
    fig.suptitle(f"Final map, {FIG_SEQ} (eval), {VOXEL * 100:.0f} cm voxels")
    fig.tight_layout()
    fig.savefig(OUT / "final_map.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for label, n in primary.items():
        s = eval_res[FIG_SEQ]["series"][n]
        ax.plot(s["t"], s["ghost_ratio"], label=label)
    ax.set_xlabel("time (s)"); ax.set_ylabel("ghost ratio"); ax.set_title(f"Ghost ratio over time, {FIG_SEQ}")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "ghost_ratio_over_time.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for n in eval_res[FIG_SEQ]["summary"]:
        x, y = macro(eval_res, n, "ghost_ratio"), macro(eval_res, n, "static_recall_unseen")
        ax.scatter(x, y, c="C0" if n.startswith("fixed") else "C3" if n.startswith("oracle") else "k")
        ax.annotate(n, (x, y), fontsize=7)
    ax.set_xlabel("ghost ratio (eval mean, lower is better)")
    ax.set_ylabel("static recall, not seen this frame (higher is better)")
    ax.set_title("Decay trade-off, eval split"); fig.tight_layout(); fig.savefig(OUT / "tradeoff.png", dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 sequences per split, for smoke tests")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    train, _ = run_split("train", CONFIGS, args.quick)
    best_fixed = max((n for n in CONFIGS if n.startswith("fixed")), key=lambda n: objective(train, n))
    best_oracle = max((n for n in CONFIGS if n.startswith("oracle")), key=lambda n: objective(train, n))
    print("train pick:", best_fixed, best_oracle)

    fig_seq = FIG_SEQ if not args.quick else None
    ev, final = run_split("eval", CONFIGS, args.quick, keep=fig_seq)
    primary = {"no decay": "none", f"fixed ({best_fixed})": best_fixed, f"oracle ({best_oracle})": best_oracle}

    lines = ["| mode | split | ghost ratio | ghost voxels | static recall | static recall (unseen) | free conflict | occupied |",
             "|---|---|---|---|---|---|---|---|"]
    for split, res in [("train", train), ("eval", ev)]:
        for n in CONFIGS:
            tag = " **(picked)**" if n in (best_fixed, best_oracle) else ""
            lines.append(f"| {n}{tag} | {split} | " + " | ".join(
                f"{macro(res, n, m):.0f}" if m in ("ghost", "occupied") else f"{macro(res, n, m):.3f}"
                for m in METRICS) + " |")
    lines += ["", "Per-sequence (eval), picked modes: ghost ratio / static recall", "",
              "| sequence | camera travel (m) | " + " | ".join(primary) + " |", "|---|---|" + "---|" * len(primary)]
    for s, r in ev.items():
        lines.append(f"| {s} | {r['info']['camera_travel_m']:.2f} | " + " | ".join(
            f"{r['summary'][n]['ghost_ratio']:.3f} / {r['summary'][n]['static_recall']:.3f}" for n in primary.values()) + " |")
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    json.dump({"settings": {"voxel_m": VOXEL, "pixel_stride": STRIDE, "frame_step": FRAME_STEP,
                            "eval_every": EVAL_EVERY, "configs": CONFIGS, "recall_window_s": 3.0,
                            "objective": "static_recall - ghost_ratio (macro mean over train sequences)"},
               "picked": {"fixed": best_fixed, "oracle": best_oracle},
               "train": train, "eval": ev}, open(OUT / "metrics.json", "w"))
    if final:
        figures(final, ev, primary)


if __name__ == "__main__":
    main()
