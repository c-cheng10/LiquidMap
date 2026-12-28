"""In-house ESIM-style events (results/sim) vs v2e events (results/sim_v2e): comparison tables + side-by-side figure.

    PYTHONPATH=src .venv/Scripts/python scripts/sim/compare_v2e.py      # -> results/sim_v2e/compare.md, compare_events.png
"""
import json
import sys
from pathlib import Path

import numpy as np

from liquidmap import simdata
from liquidmap.phase1_baselines import events

A, B = Path("results/sim"), Path("results/sim_v2e")
ROOTS = {"in-house": Path("D:/datasets/liquidsim"), "v2e": Path("D:/datasets/liquidsim_v2e")}
SEQS = ["train_0", "train_1", "train_2", "val_0", "eval_0", "eval_1", "slow_0"]
ARMS = ["cfc", "gru", "cfc_drop", "gru_drop"]


def J(d, f):
    return json.loads((d / f).read_text())


def m(v):
    return v["mean"] if isinstance(v, dict) else v


def pm(v):
    return f"{v['mean']:.3f} ± {v['std']:.3f}" if isinstance(v, dict) and v.get("std", 0) > 0 else f"{m(v):.3f}"


def tables():
    L = []
    sa, sb = J(A, "data_stats.json"), J(B, "data_stats.json")
    L += ["### Event statistics", "", "| sequence | speed | Mev/s in-house | Mev/s v2e | mover events in-house | mover events v2e | moving-now patches in-house | v2e |",
          "|---|---|---|---|---|---|---|---|"]
    for n in SEQS:
        a, b = sa[n], sb[n]
        L.append(f"| {n} | {a['speed_mps']} | {a['mev_per_s']:.1f} | {b['mev_per_s']:.1f} | {a['mover_event_share']:.1%} | {b['mover_event_share']:.1%} | "
                 f"{a['now_movers']} | {b['now_movers']} |")
    cols = [("within_window_auc", "AUC"), ("roc_pooled_2", "r@2%"), ("roc_pooled_5", "r@5%"), ("val_pooled_2", "r@val thr")]
    for title, f, arms, groups in (("Zero-shot (EVIMO2-trained phase1_now checkpoints), drop 0%", "zeroshot_metrics.json", ARMS + ["count_rel_median"], ("fast", "slow")),
                                   ("Sim-trained on each simulator's own train_0-2, drop 0%", "trained_metrics.json", ARMS + ["count_rel_median"], ("fast",))):
        ra, rb = J(A, f), J(B, f)
        ra, rb = ra.get("methods", ra), rb.get("methods", rb)
        L += ["", f"### {title}", "", "| model | speed | " + " | ".join(f"{h} in-house | {h} v2e" for _, h in cols) + " |", "|---|---|" + "---|---|" * len(cols)]
        for a in arms:
            for g in groups:
                L.append(f"| {a} | {g} | " + " | ".join(f"{pm(ra[a]['00'][g][k])} | {pm(rb[a]['00'][g][k])}" for k, _ in cols) + " |")
        if f.startswith("trained"):
            L += ["", "Fast within-window AUC under event drop:", "", "| model | 50% in-house | 50% v2e | 90% in-house | 90% v2e |", "|---|---|---|---|---|"]
            for a in ARMS:
                L.append(f"| {a} | " + " | ".join(f"{pm(r[a][tg]['fast']['within_window_auc'])}" for tg in ("50", "90") for r in (ra, rb)) + " |")
    ta, tb = J(A, "trained_metrics.json")["tests"], J(B, "trained_metrics.json")["tests"]
    L += ["", "### H1 at speed: CfC − GRU, within-window AUC (Welch p), fast", "", "| pair | drop | in-house | v2e |", "|---|---|---|---|"]
    for pair in ("cfc-gru", "cfc_drop-gru_drop"):
        for tg in ("00", "50", "90"):
            k = f"{pair}|within_window_auc|{tg}|fast"
            L.append(f"| {pair} | {int(tg)}% | {ta[k]['diff']:+.3f} (p {ta[k]['p']:.2f}) | {tb[k]['diff']:+.3f} (p {tb[k]['p']:.2f}) |")
    L += ["", "Pooled recall@2%, CfC − GRU at 90% drop:", ""]
    for pair in ("cfc-gru", "cfc_drop-gru_drop"):
        k = f"{pair}|roc_pooled_2|90|fast"
        L.append(f"- {pair}: in-house {ta[k]['diff']:+.3f} (p {ta[k]['p']:.3f}), v2e {tb[k]['diff']:+.3f} (p {tb[k]['p']:.3f})")
    ma, mb = J(A, "map_metrics.json"), J(B, "map_metrics.json")
    L += ["", f"### Map: ghosts per current mover voxel (share removed vs no decay); classifier = sim-trained {ma['arm']} (in-house) / {mb['arm']} (v2e), 5 seeds",
          "", "| decay | " + " | ".join(f"{n} in-house | {n} v2e" for n in ("eval_0", "eval_1", "slow_0")) + " |", "|---|" + "---|---|" * 3]

    def gpm(mm, n, key):
        s = mm["results"][n]["summary"]
        ks = [k for k in s if k == key] or [k for k in s if k.startswith(key.split("|")[0] + "_s") and k.endswith(key.split("|")[1])]
        return np.mean([s[k]["ghost_per_mover"] for k in ks])

    rows = [("none", "none"), ("fixed 2 s", "fixed_2s"), ("oracle-k3", "oracle_k3"),
            ("sim-trained k3, 2% val thr", "{arm}|_fpr0.02_k3"), ("sim-trained k3, 5% val thr", "{arm}|_fpr0.05_k3"),
            ("zero-shot CfC-drop k3, EVIMO2 2% thr", "zs_cfc_drop|_fpr0.02_k3")]
    for label, key in rows:
        cells = []
        for n in ("eval_0", "eval_1", "slow_0"):
            for mm in (ma, mb):
                g, g0 = gpm(mm, n, key.format(arm=mm["arm"])), gpm(mm, n, "none")
                cells.append(f"{g:.3f}" + ("" if key == "none" else f" ({1 - g / g0:.0%})"))
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    return L


def figure(name="eval_0"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seqs = {k: simdata.Sequence(r / name) for k, r in ROOTS.items()}
    s0 = seqs["in-house"]
    fi = max(range(0, len(s0.frames), 10), key=lambda i: int((s0.mask(i) > 0).sum()))   # results/sim figure's frame
    ts = s0.frame_ts[fi]
    gz = np.load(ROOTS["in-house"] / name / "dataset_gray.npz")[f"gray_{fi:010d}"]
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.6))
    ax[0, 0].imshow(gz, cmap="gray")
    ax[0, 0].set_title(f"{name} render, t = {ts:.2f} s", fontsize=9)
    ax[1, 0].imshow(s0.mask(fi))
    ax[1, 0].set_title("GT instance mask", fontsize=9)
    for c, (k, s) in enumerate(seqs.items(), 1):
        t, x, y, p = events(s, ts - 0.01, ts)
        lab = s.event_labels(t, x, y)
        img = np.ones((480, 640, 3))
        img[y[p > 0], x[p > 0]] = [0.85, 0.1, 0.1]
        img[y[p < 0], x[p < 0]] = [0.1, 0.2, 0.85]
        ax[0, c].imshow(img)
        ax[0, c].set_title(f"{k}: {len(t) / 1e3:.0f} k events in 10 ms (red ON, blue OFF)", fontsize=9)
        img = np.ones((480, 640, 3))
        img[y[lab == 0], x[lab == 0]] = [0.7, 0.7, 0.7]
        img[y[lab == 1], x[lab == 1]] = [0.9, 0.1, 0.1]
        ax[1, c].imshow(img)
        ax[1, c].set_title(f"{k}: mover-labelled events red ({lab.mean():.1%})", fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle("Same window, same render: in-house ESIM-style simulator vs v2e 1.8.5 (C 0.2 ± 0.03, 200 Hz cutoff, leak, shot noise, 0.3 ms refractory)", fontsize=10)
    fig.tight_layout()
    fig.savefig(B / "compare_events.png", dpi=90)
    print("wrote", B / "compare_events.png")


if __name__ == "__main__":
    if "figure" not in sys.argv[1:]:
        L = tables()
        (B / "compare.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        sys.stdout.reconfigure(encoding="utf-8")
        print("\n".join(L))
    if "tables" not in sys.argv[1:]:
        figure()
