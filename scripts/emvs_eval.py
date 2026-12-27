"""EMVS depth on EVIMO2 camera-moving sequences, scored against GT depth.

Stages (all cache to D:/datasets/liquidmap_cache/emvs):
  compute  build a DSI per segment, store confidence/depth maxima + GT  (slow, run per sequence)
  tune     grid-search extraction thresholds on train segments
  eval     final metrics on eval segments with the tuned thresholds, figures, point cloud

PYTHONPATH=src .venv/Scripts/python scripts/emvs_eval.py compute --seqs scene13_dyn_test_01
PYTHONPATH=src .venv/Scripts/python scripts/emvs_eval.py tune
PYTHONPATH=src .venv/Scripts/python scripts/emvs_eval.py eval
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np

from liquidmap import emvs
from liquidmap.evimo import ROOT, Sequence

CACHE = Path("D:/datasets/liquidmap_cache/emvs")
OUT = Path("results/emvs")
SPLITS = {
    "train": ["scene13_dyn_test_01", "scene13_dyn_test_02", "scene13_dyn_test_03",
              "scene14_dyn_test_00", "scene14_dyn_test_01", "scene15_dyn_test_03"],
    "eval": ["scene13_dyn_test_05", "scene14_dyn_test_03", "scene14_dyn_test_04"],
}
DEPTHS = emvs.inverse_depth_planes(0.2, 3.0, 100)   # GT spans ~0.24-2.2 m on these sequences
STRIDE = 0.5            # s between reference frames
WINDOWS = (0.25, 0.5, 1.0)  # s, smallest one reaching TARGET_BASELINE is used
TARGET_BASELINE = 0.05  # m
MIN_BASELINE = 0.02     # m, skip segment below this
MAX_POSE_GAP = 0.05     # s, Vicon dropouts longer than this inside the window -> skip
MAX_EVENTS = 1_000_000
MOVER_DILATE = 7        # px, scoring exclusion margin around movers
BUCKETS = [0.0, 0.5, 0.75, 1.0, 1.5, 10.0]
GRID = {"C": [5, 10, 15, 20, 30, 40], "ksize": [5, 11, 21], "median": [1, 3, 5]}
MIN_DENSITY = 0.02      # tuning constraint: estimates on >= 2% of static GT-valid pixels


def split_of(name):
    return next(s for s, ns in SPLITS.items() if name in ns)


def compute(name):
    seq = Sequence(ROOT / split_of(name) / f"{name}_000000")
    T_wcs = np.array([f.T_wc for f in seq.frames])
    C_w = T_wcs[:, :3, 3]
    lut = emvs.undistort_lut(seq.K, seq.D, seq.width, seq.height)
    out = CACHE / name
    out.mkdir(parents=True, exist_ok=True)
    last_t = -np.inf
    for i in range(len(seq.frames)):
        tr = seq.frame_ts[i]
        if tr - last_t < STRIDE:
            continue
        for w in WINDOWS:
            t0, t1 = tr - w / 2, tr + w / 2
            sel = (seq.frame_ts >= t0) & (seq.frame_ts <= t1)
            base = np.linalg.norm(C_w[sel] - C_w[i], axis=1).max()
            if base >= TARGET_BASELINE:
                break
        if base < MIN_BASELINE or t0 < seq.frame_ts[0] or t1 > seq.frame_ts[-1]:
            continue
        inside = seq.frame_ts[(seq.frame_ts >= t0 - MAX_POSE_GAP) & (seq.frame_ts <= t1 + MAX_POSE_GAP)]
        if np.diff(inside).max() > MAX_POSE_GAP:
            continue
        last_t = tr
        tic = time.time()
        t, x, y, _ = emvs.events(seq, t0, t1)
        n_all = len(t)
        if n_all > MAX_EVENTS:
            k = np.linspace(0, n_all - 1, MAX_EVENTS).astype(np.int64)
            t, x, y = t[k], x[k], y[k]
        dsi = emvs.build_dsi(t, x, y, seq.frame_ts, T_wcs, T_wcs[i], seq.K, seq.D, lut, DEPTHS,
                             seq.width, seq.height)
        conf, depth = emvs.dsi_maxima(dsi, DEPTHS)
        del dsi
        te, xe, ye, _ = emvs.events(seq, tr - 0.01, tr + 0.01)
        evimg = np.zeros((seq.height, seq.width), np.uint16)
        np.add.at(evimg, (ye, xe), 1)
        np.savez_compressed(out / f"{i:05d}.npz", conf=conf, depth=depth, gt=seq.depth_m(i), mover=seq.mover_mask(i),
                            evimg=evimg, T_wr=T_wcs[i], window=w,
                            baseline=base, n_events=n_all, ts=tr)
        print(f"{name} frame {i} t={tr:.2f} w={w} base={base:.3f} ev={n_all} {time.time() - tic:.1f}s",
              flush=True)


def segments(names):
    for n in names:
        for f in sorted((CACHE / n).glob("*.npz")):
            yield n, f.stem, dict(np.load(f))


def masks(seg):
    gt = seg["gt"]
    mover = cv2.dilate(seg["mover"].astype(np.uint8), np.ones((MOVER_DILATE,) * 2, np.uint8)) > 0
    return gt > 0, mover


def metrics(est, gt):
    """est, gt: 1D arrays of pixels where both exist. Plus density supplied by caller."""
    if len(gt) == 0:
        return {"n": 0}
    ratio = np.maximum(est / gt, gt / est)
    err = np.abs(est - gt)
    m = {"n": int(len(gt)), "absrel": float(np.mean(err / gt)), "rmse_m": float(np.sqrt(np.mean(err ** 2))),
         "d1.10": float(np.mean(ratio < 1.10)), "d1.25": float(np.mean(ratio < 1.25)),
         "median_abs_err_m": float(np.median(err))}
    m["median_err_by_depth_m"] = {
        f"{a}-{b}": (float(np.median(err[(gt >= a) & (gt < b)])) if np.any((gt >= a) & (gt < b)) else None)
        for a, b in zip(BUCKETS[:-1], BUCKETS[1:])}
    return m


def score(names, p):
    """Pooled metrics over all segments of names: static pixels and mover pixels separately."""
    acc = {"static": ([], [], 0), "mover": ([], [], 0)}
    per_seq = {}
    for n, _, seg in segments(names):
        est = emvs.semi_dense(seg["conf"], seg["depth"], **p)
        valid, mover = masks(seg)
        for key, region in (("static", valid & ~mover), ("mover", valid & seg["mover"])):
            both = region & (est > 0)
            e, g, cnt = acc[key]
            acc[key] = (e + [est[both]], g + [seg["gt"][both]], cnt + int(region.sum()))
            if key == "static":
                ps = per_seq.setdefault(n, ([], [], 0, 0))
                per_seq[n] = (ps[0] + [est[both]], ps[1] + [seg["gt"][both]], ps[2] + int(region.sum()), ps[3] + 1)
    res = {}
    for key, (e, g, cnt) in acc.items():
        e, g = (np.concatenate(e), np.concatenate(g)) if e else (np.zeros(0), np.zeros(0))
        res[key] = metrics(e, g) | {"density": len(g) / max(cnt, 1)}
    res["per_sequence_static"] = {}
    for n, (e, g, cnt, nseg) in per_seq.items():
        e, g = np.concatenate(e), np.concatenate(g)
        res["per_sequence_static"][n] = metrics(e, g) | {"density": len(g) / max(cnt, 1), "segments": nseg}
    return res


def tune():
    rows = []
    for C, k, med in itertools.product(GRID["C"], GRID["ksize"], GRID["median"]):
        p = {"C": C, "ksize": k, "median": med}
        r = score(SPLITS["train"], p)["static"]
        rows.append(p | {kk: r[kk] for kk in ("absrel", "rmse_m", "d1.10", "d1.25", "density")})
        print(rows[-1], flush=True)
    ok = [r for r in rows if r["density"] >= MIN_DENSITY]
    best = min(ok, key=lambda r: r["absrel"])
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"grid": rows, "best": best, "rule": f"min train AbsRel s.t. density >= {MIN_DENSITY}"},
              open(OUT / "tuning.json", "w"), indent=1)
    print("best", best)


def fmt_row(name, m):
    return (f"| {name} | {m.get('segments', '')} | {m['absrel']:.3f} | {m['rmse_m']:.3f} | {m['d1.10']:.3f} | "
            f"{m['d1.25']:.3f} | {m['density']:.3f} |")


def figures(p):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # one eval segment: pick the one with most estimated static pixels
    best = None
    for n, s, seg in segments(SPLITS["eval"]):
        est = emvs.semi_dense(seg["conf"], seg["depth"], **p)
        k = int(((est > 0) & (seg["gt"] > 0)).sum())
        if best is None or k > best[0]:
            best = (k, n, s, seg, est)
    _, n, s, seg, est = best
    gt = seg["gt"]
    err = np.where((est > 0) & (gt > 0), np.abs(est - gt) / np.maximum(gt, 1e-6), np.nan)
    vmax = np.percentile(gt[gt > 0], 99)
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    ax[0, 0].imshow(np.minimum(seg["evimg"], 5), cmap="gray")
    ax[0, 0].set_title(f"Events ±10 ms ({n}, frame {int(s)})")
    e = np.where(est > 0, est, np.nan)
    im = ax[0, 1].imshow(e, cmap="turbo", vmin=0.2, vmax=vmax)
    ax[0, 1].set_facecolor("black")
    ax[0, 1].set_title(f"EMVS semi-dense depth (window {float(seg['window'])} s, baseline {float(seg['baseline']) * 100:.1f} cm)")
    fig.colorbar(im, ax=ax[0, 1], label="m")
    im = ax[1, 0].imshow(np.where(gt > 0, gt, np.nan), cmap="turbo", vmin=0.2, vmax=vmax)
    ax[1, 0].contour(seg["mover"], levels=[0.5], colors="white", linewidths=0.8)
    ax[1, 0].set_title("GT depth (white outline = independent movers)")
    fig.colorbar(im, ax=ax[1, 0], label="m")
    im = ax[1, 1].imshow(err, cmap="magma", vmin=0, vmax=0.3)
    ax[1, 1].set_facecolor("gray")
    ax[1, 1].set_title("Relative error |est-gt|/gt")
    fig.colorbar(im, ax=ax[1, 1])
    for a in ax.ravel():
        a.set_xticks([]), a.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "segment_example.png", dpi=110)
    plt.close(fig)

    # point cloud of all semi-dense maps of one eval sequence in world frame
    name = "scene14_dyn_test_04"
    seq = Sequence(ROOT / "eval" / f"{name}_000000")
    lut = emvs.undistort_lut(seq.K, seq.D, seq.width, seq.height)
    pts, gts = [], []
    for _, _, seg in segments([name]):
        est = emvs.semi_dense(seg["conf"], seg["depth"], **p)
        keep = (est > 0) & ~masks(seg)[1]
        for d, store in ((est, pts), (seg["gt"], gts)):
            sel = keep if store is pts else (seg["gt"] > 0) & ~masks(seg)[1]
            b = lut[sel]
            Pc = np.column_stack([b * d[sel][:, None], d[sel]])
            store.append(Pc @ seg["T_wr"][:3, :3].T + seg["T_wr"][:3, 3])
    P, G = np.concatenate(pts), np.concatenate(gts)
    G = G[np.random.default_rng(0).choice(len(G), min(len(G), 60000), replace=False)]
    with open(OUT / f"{name}_emvs.ply", "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\n"
                f"property float z\nend_header\n")
        np.savetxt(f, P, fmt="%.4f")
    Ps = P[np.random.default_rng(0).choice(len(P), min(len(P), 60000), replace=False)]
    fig = plt.figure(figsize=(14, 6))
    for j, (cloud, title) in enumerate(((Ps, "EMVS semi-dense (static pixels)"), (G, "GT depth (subsampled)"))):
        a = fig.add_subplot(1, 2, j + 1, projection="3d")
        a.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], s=0.3, c=cloud[:, 2], cmap="viridis",
                  vmin=np.percentile(G[:, 2], 1), vmax=np.percentile(G[:, 2], 99))
        a.set_title(f"{name}: {title}")
        a.set_xlabel("x (m)"), a.set_ylabel("y (m)"), a.set_zlabel("z (m)")
        lo, hi = np.percentile(G, 1, 0), np.percentile(G, 99, 0)
        a.set_xlim(lo[0], hi[0]), a.set_ylim(lo[1], hi[1]), a.set_zlim(lo[2], hi[2])
        a.view_init(elev=25, azim=-60)
    fig.tight_layout()
    fig.savefig(OUT / "pointcloud_world.png", dpi=110)
    plt.close(fig)


def evaluate():
    p = json.load(open(OUT / "tuning.json"))["best"]
    p = {k: p[k] for k in ("C", "ksize", "median")}
    res = {"params": p, "train": score(SPLITS["train"], p), "eval": score(SPLITS["eval"], p),
           "config": {"depth_planes": [float(DEPTHS.min()), float(DEPTHS.max()), len(DEPTHS)],
                      "stride_s": STRIDE, "windows_s": WINDOWS, "target_baseline_m": TARGET_BASELINE,
                      "min_baseline_m": MIN_BASELINE, "max_events": MAX_EVENTS,
                      "mover_dilate_px": MOVER_DILATE}}
    # density/accuracy trade-off on eval as the threshold C varies (reported, not used for selection)
    res["eval_tradeoff_vs_C"] = [{"C": C} | {k: score(SPLITS["eval"], p | {"C": C})["static"][k]
                                             for k in ("absrel", "d1.10", "density")} for C in GRID["C"]]
    json.dump(res, open(OUT / "metrics.json", "w"), indent=1)
    hdr = "| sequence | segments | AbsRel | RMSE (m) | δ<1.10 | δ<1.25 | density |\n|---|---|---|---|---|---|---|"
    lines = [f"Params: {p}", "", hdr]
    for split in ("train", "eval"):
        for n, m in res[split]["per_sequence_static"].items():
            lines.append(fmt_row(n, m))
        lines.append(fmt_row(f"**{split} pooled (static)**", res[split]["static"]))
        if res[split]["mover"]["n"]:
            lines.append(fmt_row(f"{split} pooled (mover pixels, aside)", res[split]["mover"]))
    lines += ["", "Median abs error (m) by GT depth bucket, eval static:",
              json.dumps(res["eval"]["static"]["median_err_by_depth_m"])]
    (OUT / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines).encode("ascii", "replace").decode())
    figures(p)

    import matplotlib.pyplot as plt
    tr = res["eval_tradeoff_vs_C"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["density"] * 100 for r in tr], [r["d1.10"] for r in tr], "o-")
    for r in tr:
        ax.annotate(f"C={r['C']}", (r["density"] * 100, r["d1.10"]), textcoords="offset points", xytext=(4, 4))
    ax.set_xlabel("density (% of static GT-valid pixels with an estimate)")
    ax.set_ylabel("δ < 1.10 accuracy")
    ax.set_title(f"Eval trade-off vs threshold C (ksize={p['ksize']}, median={p['median']})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "tradeoff_eval.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["compute", "tune", "eval"])
    ap.add_argument("--seqs", nargs="*", default=SPLITS["train"] + SPLITS["eval"])
    a = ap.parse_args()
    if a.stage == "compute":
        for n in a.seqs:
            compute(n)
    elif a.stage == "tune":
        tune()
    else:
        evaluate()
