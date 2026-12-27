"""Explainer visuals for the README: demo GIF, 2x2 results summary, pipeline diagram.

PYTHONPATH=src .venv/Scripts/python scripts/make_demo.py              # all three
PYTHONPATH=src .venv/Scripts/python scripts/make_demo.py --only gif   # or summary / pipeline

Reads results/*/metrics.json, the EVIMO2 NPZ data and the EMVS cache. Writes docs/figures/.
Imports A1's grid code and A2's EMVS code; edits neither.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

sys.path.insert(0, str(Path(__file__).parent))
from liquidmap.evimo import Sequence
from liquidmap.grid import VoxelGrid, frame_voxels, neighbours, pixel_rays

OUT = Path("docs/figures")
GIF_SEQ = "D:/datasets/evimo2/npz/left_camera/imo/train/scene13_dyn_test_01_000000"

# dataviz reference palette (light mode)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ec4647"
STATIC_GREY = "#9a9a9a"

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2, "axes.edgecolor": "#bbbbbb",
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def rgb(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])


# ---------------------------------------------------------------- GIF

def event_rgb(x, y, cls, colours, w, h, pool=2):
    """White image, each pool x pool block coloured by the majority class of its events."""
    hh, ww = h // pool, w // pool
    cnt = np.zeros((len(colours), hh * ww))
    for k in range(len(colours)):
        s = cls == k
        cnt[k] = np.bincount((y[s] // pool) * ww + x[s] // pool, minlength=hh * ww)
    img = np.ones((hh * ww, 3))
    any_ = cnt.sum(0) > 0
    img[any_] = np.array([rgb(c) for c in colours])[cnt[:, any_].argmax(0)]
    return img.reshape(hh, ww, 3)


def make_gif(path=GIF_SEQ, window=0.03, fps=10, max_s=6.5, dpi=85):
    from gt_grid import FRAME_STEP, STRIDE, VOXEL, bounds, gt_frames, load

    seq = Sequence(path)
    frames, _ = gt_frames(seq)
    rays, u, v = pixel_rays(seq.K, seq.D, seq.width, seq.height, STRIDE)
    full = pixel_rays(seq.K, seq.D, seq.width, seq.height, 1)
    lo, hi = bounds(seq, frames, *pixel_rays(seq.K, seq.D, seq.width, seq.height, 8))
    g = VoxelGrid(lo, hi, VOXEL)        # no decay: shows the ghosts the project is about
    integ = frames[::FRAME_STEP]
    t0 = seq.frames[integ[0][0]].ts
    times = np.arange(t0 + window, min(seq.frame_ts[-1], t0 + max_s), 1 / fps)
    traj = np.array([seq.frames[i].T_wc[:3, 3] for i, _, _ in integ])
    its = np.array([seq.frames[i].ts for i, _, _ in integ])

    fig = plt.figure(figsize=(13.5, 4.6), dpi=dpi)
    ax_ev = fig.add_axes([0.01, 0.08, 0.31, 0.72])
    ax_gt = fig.add_axes([0.34, 0.08, 0.31, 0.72])
    ax_3d = fig.add_axes([0.655, 0.13, 0.345, 0.72], projection="3d")
    title = fig.text(0.01, 0.95, "", fontsize=13, fontweight="bold", va="top")
    fig.text(0.01, 0.885, "EVIMO2 scene13_dyn_test_01, real time. Handheld event camera moving through a "
             "room while other objects move on their own.", fontsize=9.5, color=TEXT2, va="top")
    fig.legend(handles=[Patch(color=STATIC_GREY, label="static scene"), Patch(color=BLUE, label="mover now"),
                        Patch(color=RED, label="ghost (left behind by a mover)"),
                        Line2D([], [], color=TEXT, label="camera path")],
               loc="lower right", bbox_to_anchor=(0.995, 0.0), ncol=2, fontsize=8.5, frameon=False,
               handlelength=1, columnspacing=1)
    state = {"k": 0, "fv": None}

    def draw(t):
        while state["k"] < len(integ) and its[state["k"]] <= t:   # integrate GT depth up to t
            i, dk, mk = integ[state["k"]]
            depth, mover = load(seq, dk, mk)
            state["fv"] = frame_voxels(g, depth, mover, seq.frames[i].T_wc, rays, u, v, full_rays=full)
            g.integrate(seq.frames[i].ts - t0, state["fv"])
            state["k"] += 1
        te, x, y, p = seq.events(t - window, t)
        lab = seq.event_labels(te, x, y)
        for ax, img, ttl, leg in (
                (ax_ev, event_rgb(x, y, (p < 0).astype(int), [ORANGE, VIOLET], seq.width, seq.height),
                 f"What the event camera sees ({window * 1000:.0f} ms)",
                 [("brighter (ON)", ORANGE), ("darker (OFF)", VIOLET)]),
                (ax_gt, event_rgb(x[lab >= 0], y[lab >= 0], lab[lab >= 0], [STATIC_GREY, BLUE], seq.width, seq.height),
                 "Which events come from moving objects",
                 [("static scene", STATIC_GREY), ("independent mover", BLUE)])):
            ax.cla()
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(ttl, fontsize=11)
            ax.legend(handles=[Patch(color=c, label=l) for l, c in leg], loc="lower left", fontsize=8.5,
                      framealpha=0.9, handlelength=1, borderpad=0.4)
        occ = np.flatnonzero(g.occupied())
        cur = np.zeros(len(g.L), bool)
        if state["fv"] is not None:
            cur[neighbours(g, state["fv"]["cur_mover"])] = True
        ghost, movr = g.mover[occ] & ~cur[occ], g.mover[occ] & cur[occ]
        xyz = g.centers(occ)
        ax_3d.cla()
        st = ~ghost & ~movr
        sel = np.flatnonzero(st)[:: max(1, st.sum() // 12000)]    # shortcut: thin static points for draw speed
        ax_3d.scatter(*xyz[sel].T, c=STATIC_GREY, s=0.6, depthshade=False, alpha=0.6)
        ax_3d.scatter(*xyz[movr].T, c=BLUE, s=3, depthshade=False)
        ax_3d.scatter(*xyz[ghost].T, c=RED, s=4, depthshade=False)
        n = state["k"]
        ax_3d.plot(*traj[:n].T, color=TEXT, lw=1.5)
        if n:
            ax_3d.scatter(*traj[n - 1], c=TEXT, s=25, marker="^", depthshade=False)
        for setlim, a, b in ((ax_3d.set_xlim, lo[0], hi[0]), (ax_3d.set_ylim, lo[1], hi[1]), (ax_3d.set_zlim, lo[2], hi[2])):
            setlim(a, b)
        ax_3d.set_box_aspect(hi - lo, zoom=1.3)
        ax_3d.view_init(elev=35, azim=-60 + 25 * (t - t0) / max_s)
        ax_3d.set_xticklabels([]), ax_3d.set_yticklabels([]), ax_3d.set_zticklabels([])
        ax_3d.set_title(f"3D map built from depth: {int(ghost.sum())} ghost cells", fontsize=11, pad=0)
        travel = np.linalg.norm(np.diff(traj[:max(n, 1)], axis=0), axis=1).sum()
        title.set_text(f"Telling moving objects apart from the camera's own motion    "
                       f"t = {t - t0:4.1f} s, camera moved {travel:.2f} m")

    out = OUT / "demo.gif"
    w = PillowWriter(fps=fps)
    with w.saving(fig, out, dpi=dpi):
        for k, t in enumerate(times):
            draw(t)
            w.grab_frame()
            if k % 10 == 0:
                print(f"gif frame {k}/{len(times)}", flush=True)
    plt.close(fig)
    print(f"{out}: {out.stat().st_size / 1e6:.2f} MB, {len(times)} frames")


# ---------------------------------------------------------------- summary

def make_summary():
    grid = json.load(open("results/grid/metrics.json"))
    noise = json.load(open("results/grid_noise/metrics.json"))
    var = json.load(open("results/grid_noise/variants.json"))
    learned = json.load(open("results/phase1_learned/metrics.json"))
    best_fixed = noise["best_fixed_objective"]

    fig, axs = plt.subplots(2, 2, figsize=(12, 9.2))

    # (a) decay trade-off: fixed half-lives vs mover-aware (oracle) half-lives
    ax = axs[0, 0]
    ev = grid["eval"]

    def macro(n, m):
        return float(np.nanmean([r["summary"][n][m] for r in ev.values()]))

    fixed = ["fixed_0.25s", "fixed_0.5s", "fixed_1s", "fixed_2s", "fixed_4s", "fixed_8s", "none"]
    oracle = ["oracle_0.02s", "oracle_0.05s", "oracle_0.1s", "oracle_0.25s", "oracle_0.5s"]
    for names, c, lab in ((fixed, STATIC_GREY, "forget everything at the same rate"),
                          (oracle, BLUE, "forget only cells that moving objects touched")):
        gx = [100 * macro(n, "ghost_ratio") for n in names]
        ry = [100 * macro(n, "static_recall_unseen") for n in names]
        ax.plot(gx, ry, "-o", color=c, lw=2, ms=7, mec="white", mew=1.5, label=lab)
    ax.annotate("no forgetting", (100 * macro("none", "ghost_ratio"), 100 * macro("none", "static_recall_unseen")),
                xytext=(8, -6), textcoords="offset points", ha="left", va="top", fontsize=9, color=TEXT2)
    ax.annotate("fast forgetting\nerases the room too", (100 * macro("fixed_0.25s", "ghost_ratio"),
                100 * macro("fixed_0.25s", "static_recall_unseen")),
                xytext=(-10, 0), textcoords="offset points", fontsize=9, color=TEXT2, ha="right", va="center")
    ax.annotate("ghosts gone,\nroom kept", (0, 100 * macro("oracle_0.02s", "static_recall_unseen")),
                xytext=(12, -32), textcoords="offset points", fontsize=9, color=TEXT2,
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax.set_xlabel("ghost cells, % of the map (lower is better)")
    ax.set_ylabel("out-of-view static cells kept, % (higher is better)")
    ax.set_title("Forgetting only what moved removes the ghosts\nand keeps the rest of the room")
    ax.legend(loc="center left", fontsize=9, frameon=False)
    ax.set_xlim(-0.3, 5)

    # (b) false-alarm tolerance
    ax = axs[0, 1]
    fas = [0.01, 0.02, 0.05, 0.1, 0.25]
    for vname, c, lab in (("base", STATIC_GREY, "delete on first mover label"),
                          ("k3", BLUE, "delete after 3 mover labels in a row")):
        sc = [var["results"][f"{vname}|px_miss0_fa{f}"]["objective"] for f in fas]
        ax.plot([100 * f for f in fas], sc, "-o", color=c, lw=2, ms=7, mec="white", mew=1.5, label=lab)
        tol = 100 * var["fa_tolerance"][vname]
        ax.plot([tol], [best_fixed], "o", ms=9, mfc="white", mec=c, mew=2)
        ax.annotate(f"breaks even at {tol:.1f}%", (tol, best_fixed), xytext=(6, 10 if vname == "k3" else -16),
                    textcoords="offset points", fontsize=9, color=TEXT)
    ax.axhline(best_fixed, color=TEXT2, lw=1, ls="--")
    ax.text(26, best_fixed - 0.016, "best map without a classifier", ha="right", fontsize=9, color=TEXT2)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 25], ["1%", "2%", "5%", "10%", "25%"])
    ax.minorticks_off()
    ax.set_xlabel("static pixels wrongly called 'moving' (false-alarm rate)")
    ax.set_ylabel("map score (kept static − ghosts)")
    ax.set_title("A mover classifier only helps if it rarely\ncalls static things moving (under ~1–4%)")
    ax.legend(loc="lower left", fontsize=9, frameon=False)

    # (c) EMVS depth vs GT, one eval segment
    ax = axs[1, 0]
    import emvs_eval
    from liquidmap import emvs
    p = json.load(open("results/emvs/metrics.json"))["params"]
    es, gs = [], []
    for _, _, seg in emvs_eval.segments(emvs_eval.SPLITS["eval"]):
        est = emvs.semi_dense(seg["conf"], seg["depth"], C=p["C"], ksize=p["ksize"], median=p["median"])
        valid, mover = emvs_eval.masks(seg)
        both = valid & ~mover & (est > 0)
        es.append(est[both]), gs.append(seg["gt"][both])
    e, gt = np.concatenate(es), np.concatenate(gs)
    med = float(np.median(np.abs(e - gt)))
    lim = [0.2, float(np.percentile(gt, 99.8)) * 1.1]
    xs = np.array(lim)
    ax.fill_between(xs, xs / 1.1, xs * 1.1, color=BLUE, alpha=0.10, lw=0, label="within ±10%")
    ax.plot(xs, xs, color=TEXT2, lw=1, label="perfect")
    ax.scatter(gt, e, s=2, color=BLUE, alpha=0.12, lw=0)
    ax.set_xlim(lim), ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("true depth (m)")
    ax.set_ylabel("depth from events (m)")
    ax.set_title("Events alone recover depth to within a few cm\n(when the camera pose is known)")
    ax.text(0.97, 0.03, f"{len(gt):,} static pixels\n16 windows, 3 eval sequences\n"
            f"median error {100 * med:.1f} cm\n{100 * np.mean(np.maximum(e / gt, gt / e) < 1.1):.0f}% within ±10%",
            transform=ax.transAxes, ha="right", fontsize=9, color=TEXT2)
    ax.legend(loc="upper left", fontsize=9, frameon=False)

    # (d) CfC vs GRU vs count under event drop
    ax = axs[1, 1]
    drops = [0, 25, 50, 75, 90]
    keys = ["00", "25", "50", "75", "90"]
    arms = learned["arms"]
    ax.plot(drops, [arms["count"][k]["mean_per_sequence"] for k in keys], color=TEXT2, lw=2, ls="--")
    ax.text(91, arms["count"]["90"]["mean_per_sequence"] + 0.004, "just count events", ha="right",
            fontsize=9, color=TEXT2)
    for arm, c, lab in (("cfc", BLUE, "liquid net (CfC)"), ("gru", ORANGE, "standard RNN (GRU)")):
        m = np.array([arms[arm]["auc"][k]["mean_per_sequence"]["mean"] for k in keys])
        s = np.array([arms[arm]["auc"][k]["mean_per_sequence"]["std"] for k in keys])
        ax.fill_between(drops, m - s, m + s, color=c, alpha=0.15, lw=0)
        ax.plot(drops, m, "-o", color=c, lw=2, ms=7, mec="white", mew=1.5)
        ax.text(93, m[-1], lab, va="center", fontsize=9, color=TEXT)
    ax.set_xlim(-3, 115)
    ax.set_xticks(drops, [f"{d}%" for d in drops])
    ax.set_xlabel("events randomly dropped")
    ax.set_ylabel("AUC within a sequence (0.5 = chance)")
    ax.set_title("The liquid net copes with lost events better than a GRU,\nbut simply counting events still wins")
    n = len(arms["cfc"]["seeds"])
    ax.text(0.02, 0.03, f"mean over 8 eval sequences, band = ±1 std over {n} seeds, ~4.9k params each",
            transform=ax.transAxes, fontsize=8.5, color=TEXT2)

    for ax, l in zip(axs.ravel(), "abcd"):
        ax.text(-0.12, 1.06, l, transform=ax.transAxes, fontsize=13, fontweight="bold")
    fig.suptitle("liquidmap: headline results on EVIMO2 (eval split)", x=0.01, ha="left", fontsize=14,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2.5, w_pad=3)
    fig.savefig(OUT / "summary.png", dpi=150)
    plt.close(fig)
    print(OUT / "summary.png")


# ---------------------------------------------------------------- pipeline

def make_pipeline():
    fig, ax = plt.subplots(figsize=(13, 5.9))
    ax.set_xlim(0, 13), ax.set_ylim(0, 5.9)
    ax.axis("off")
    boxes = {  # name: (x, y, text, status)  status: built / partial / planned
        "in": (0.2, 2.1, "Event camera\n+ IMU\n(EVIMO2)", "built"),
        "cls": (2.6, 2.1, "Ego-motion vs mover\nclassifier\n(CfC liquid net)", "partial"),
        "depth": (5.3, 3.4, "Static events →\ndepth (EMVS)", "built"),
        "trk": (5.3, 0.8, "Mover events →\nobject tracks", "planned"),
        "map": (8.0, 3.4, "Local 3D voxel map\nwith mover-aware\nforgetting", "built"),
        "fc": (10.6, 2.1, "Forecast:\nfree space and where\nmovers go next", "planned"),
    }
    W, H = 2.0, 1.25
    style = {"built": dict(fc="#e8f1fc", ec=BLUE, ls="-"), "partial": dict(fc="#fff4e0", ec=YELLOW, ls="-"),
             "planned": dict(fc="white", ec="#999999", ls="--")}
    for x, y, txt, st in boxes.values():
        s = style[st]
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.03,rounding_size=0.12", lw=2, **s))
        ax.text(x + W / 2, y + H / 2, txt, ha="center", va="center", fontsize=10.5,
                color=TEXT if st != "planned" else TEXT2)

    def arrow(a, b, label=None, side="right", lab_xy=None):
        ax_, ay, bx, by = a[0], a[1], b[0], b[1]
        ax.annotate("", xy=(bx, by), xytext=(ax_, ay),
                    arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1.6, shrinkA=0, shrinkB=0,
                                    connectionstyle="arc3,rad=0"))
        if label:
            ax.text(*lab_xy, label, fontsize=9, color=TEXT2, ha="center")

    c = {k: (x, y) for k, (x, y, _, _) in boxes.items()}
    arrow((c["in"][0] + W, c["in"][1] + H / 2), (c["cls"][0], c["cls"][1] + H / 2))
    arrow((c["cls"][0] + W, c["cls"][1] + H * 0.75), (c["depth"][0], c["depth"][1] + H / 2), "static", lab_xy=(4.85, 3.7))
    arrow((c["cls"][0] + W, c["cls"][1] + H * 0.25), (c["trk"][0], c["trk"][1] + H / 2), "moving", lab_xy=(4.85, 1.2))
    arrow((c["depth"][0] + W, c["depth"][1] + H / 2), (c["map"][0], c["map"][1] + H / 2))
    arrow((c["trk"][0] + W, c["trk"][1] + H * 0.6), (c["map"][0] + 0.3, c["map"][1]),
          "which cells\nto forget", lab_xy=(8.75, 1.95))
    arrow((c["map"][0] + W, c["map"][1] + H / 2), (c["fc"][0] + 0.6, c["fc"][1] + H))
    arrow((c["trk"][0] + W, c["trk"][1] + H * 0.3), (c["fc"][0] + 0.6, c["fc"][1]))

    notes = {
        "in": "loader for EVIMO2\nevents, IMU, depth, pose",
        "cls": "prototype: 0.63 AUC,\nbelow event count (0.65)",
        "depth": "5.7% error, needs\nknown camera pose",
        "map": "tested with true depth\nand true mover labels",
    }
    for k, txt in notes.items():
        x, y = c[k]
        ax.text(x + W / 2, y - 0.1, txt, ha="center", va="top", fontsize=8.5, color=TEXT2)
    ax.legend(handles=[Patch(fc=style["built"]["fc"], ec=BLUE, lw=2, label="built and measured"),
                       Patch(fc=style["partial"]["fc"], ec=YELLOW, lw=2, label="built, not yet good enough"),
                       Patch(fc="white", ec="#999999", ls="--", lw=2, label="planned")],
              loc="lower right", bbox_to_anchor=(1.0, 0.0), ncol=1, frameon=False, fontsize=10)
    ax.text(0.2, 5.3, "How liquidmap turns raw events into a map a drone can plan in", fontsize=14,
            fontweight="bold", va="bottom")
    fig.tight_layout()
    fig.savefig(OUT / "pipeline.png", dpi=150)
    plt.close(fig)
    print(OUT / "pipeline.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["gif", "summary", "pipeline"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("pipeline", make_pipeline), ("summary", make_summary), ("gif", make_gif)):
        if a.only in (None, name):
            fn()
