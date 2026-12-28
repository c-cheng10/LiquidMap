"""Run the Phase 1 non-learned baselines on the common evaluation unit and report ROC AUC.

    PYTHONPATH=src .venv/Scripts/python scripts/phase1_baselines.py --split eval
    PYTHONPATH=src .venv/Scripts/python scripts/phase1_baselines.py --split train --stride 4
    PYTHONPATH=src .venv/Scripts/python scripts/phase1_baselines.py --report

Per-sequence scores are cached in D:/datasets/liquidmap_cache/A3/ (resumable). Score signs are chosen
on train (the only tuned quantity); eval is scored once with those signs.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from liquidmap.evimo import Sequence, list_sequences
from liquidmap import phase1_baselines as pb

CACHE = Path("D:/datasets/liquidmap_cache/A3")
OUT = Path("results/phase1_baselines")
SCORED = ["count", "raw_blur", "imu_blur", "cmax_blur", "cmax_gain", "gt6dof_blur"]
# residual = blur after the ego-motion warp minus blur before it (log sharpness ratio raw / warped):
# density-normalised, so it measures how much the ego-motion model explains the patch
RESID = {"imu_resid": "imu_blur", "cmax_resid": "cmax_blur", "gt6dof_resid": "gt6dof_blur"}
NAMES = SCORED + list(RESID)
PRIVILEGED = {"gt6dof_blur", "gt6dof_resid"}
MOVING_M = 0.4


def camera_travel(seq):
    """Max displacement from the start (m), not path length (AUDIT bug 2; see results/audit_a/README.md)."""
    T = np.array([f.T_wc[:3, 3] for f in seq.frames])
    return float(np.linalg.norm(T - T[0], axis=1).max())


def run_sequence(path, stride):
    seq = Sequence(path)
    f = CACHE / f"{path.parent.name}_{seq.name}_s{stride}.npz"
    if f.exists():
        return
    rng = np.random.default_rng(0)
    rows = {k: [] for k in ["win", "pid", "label", "n_lab", "n_mov"] + SCORED}
    wb = pb.window_bounds(seq)
    t_start = time.time()
    for k in range(0, len(wb), stride):
        t, x, y, _ = pb.events(seq, *wb[k])
        lab = seq.event_labels(t, x, y)
        pid, label, n_lab = pb.patch_labels(x, y, lab)
        if len(pid) == 0:
            continue
        sc, _ = pb.score_window(seq, t, x, y, pid, rng=rng)
        rows["win"].append(np.full(len(pid), k))
        rows["pid"].append(pid)
        rows["label"].append(label)
        rows["n_lab"].append(n_lab)
        rows["n_mov"].append(np.bincount(((y // 20) * 32 + x // 20)[lab == 1], minlength=768)[pid])
        for n in SCORED:
            rows[n].append(sc[n])
    np.savez(f, travel=camera_travel(seq), **{k: np.concatenate(v) for k, v in rows.items()})
    print(f"{seq.name}: {len(wb)} windows (stride {stride}) in {time.time() - t_start:.0f}s", flush=True)


def load(split, stride):
    out = {}
    for p in list_sequences(split):
        f = CACHE / f"{split}_{p.name}_s{stride}.npz"
        d = dict(np.load(f))
        for r, b in RESID.items():
            d[r] = d[b] - d["raw_blur"]
        out[p.name] = d
    return out


def report(train_stride):
    tr, ev = load("train", train_stride), load("eval", 1)
    cat = lambda d, k: np.concatenate([v[k] for v in d.values()])
    # the only tuning: the sign of each score, chosen on train
    sign = {n: (1.0 if pb.roc_auc(cat(tr, n), cat(tr, "label")) >= 0.5 else -1.0) for n in NAMES}
    train_auc = {n: pb.roc_auc(sign[n] * cat(tr, n), cat(tr, "label")) for n in NAMES}
    # IoU thresholds chosen on train: patch level, and event level (events inherit their patch's score)
    share = lambda d: cat(d, "n_mov") / cat(d, "n_lab")
    thr_p = {n: pb.best_threshold(sign[n] * cat(tr, n), cat(tr, "label"))[0] for n in NAMES}
    thr_e = {n: pb.best_threshold(sign[n] * cat(tr, n), share(tr), cat(tr, "n_lab"))[0] for n in NAMES}

    moving = [s for s, v in ev.items() if float(v["travel"]) > MOVING_M]
    moving02 = [s for s, v in ev.items() if float(v["travel"]) > 0.2]
    m = {"unit": "50 ms windows, 20x20 px patches, >=20 labelled events, label = mover share >= 50%",
         "sign_from_train": sign, "train_auc": train_auc,
         "iou_threshold_patch_from_train": thr_p, "iou_threshold_event_from_train": thr_e, "privileged": sorted(PRIVILEGED),
         "eval": {}, "per_sequence": {}, "camera_moving_threshold_m": MOVING_M,
         "camera_moving_sequences": moving, "camera_moving_0.2m_sequences": moving02}
    lab = cat(ev, "label")
    m["eval_patches"], m["eval_pos_rate"] = int(len(lab)), float(lab.mean())
    for n in NAMES:
        e = {"pooled": pb.roc_auc(sign[n] * cat(ev, n), lab)}
        for key, ss in (("camera_moving", moving), ("camera_moving_0.2m", moving02)):
            if ss:
                sub = {s: ev[s] for s in ss}
                e[key] = pb.roc_auc(sign[n] * cat(sub, n), cat(sub, "label"))
            else:
                e[key] = None
        e["patch_iou"] = pb.iou_at_threshold(sign[n] * cat(ev, n), lab, thr_p[n])
        e["event_iou"] = pb.iou_at_threshold(sign[n] * cat(ev, n), share(ev), thr_e[n], cat(ev, "n_lab"))
        e["patch_iou_all_mover"] = pb.iou_at_threshold(np.ones(len(lab)), lab, 0.5)
        e["patch_iou_oracle_thr"] = pb.best_threshold(sign[n] * cat(ev, n), lab)[1]
        per = {s: pb.roc_auc(sign[n] * v[n], v["label"]) for s, v in ev.items()}
        e["per_seq_mean"] = float(np.nanmean(list(per.values())))
        m["eval"][n] = e
        for s, a in per.items():
            m["per_sequence"].setdefault(s, {})[n] = a
    for s, v in ev.items():
        m["per_sequence"][s].update(n_patches=int(len(v["label"])), pos_rate=float(v["label"].mean()),
                                    travel_m=float(v["travel"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(m, indent=2))

    f2 = lambda a: "n/a" if a is None or a != a else f"{a:.3f}"
    lines = ["| baseline | pooled AUC | per-seq mean AUC | AUC moving >0.4 m | AUC moving >0.2 m | train AUC | "
             "sign | patch IoU | event IoU | patch IoU, eval-oracle thr |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for n in NAMES:
        e = m["eval"][n]
        lines.append(f"| {n}{' (privileged)' if n in PRIVILEGED else ''} | {f2(e['pooled'])} | "
                     f"{f2(e['per_seq_mean'])} | {f2(e['camera_moving'])} | {f2(e['camera_moving_0.2m'])} | "
                     f"{f2(train_auc[n])} | {'+' if sign[n] > 0 else '-'} | {f2(e['patch_iou'])} | "
                     f"{f2(e['event_iou'])} | {f2(e['patch_iou_oracle_thr'])} |")
    lines.append(f"\nReference: predicting every patch as mover gives patch IoU "
                 f"{m['eval'][NAMES[0]]['patch_iou_all_mover']:.3f} (= eval positive rate "
                 f"{m['eval_pos_rate']:.3f}); {m['eval_patches']} eval patches.")
    lines += ["", "| sequence | travel m | patches | pos rate | " + " | ".join(NAMES) + " |",
              "|---|---|---|---|" + "---|" * len(NAMES)]
    for s, d in m["per_sequence"].items():
        lines.append(f"| {s} | {d['travel_m']:.2f} | {d['n_patches']} | {d['pos_rate']:.3f} | "
                     + " | ".join(f2(d[n]) for n in NAMES) + " |")
    (OUT / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def figure(seq_name, win):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seq = Sequence(next(p for p in list_sequences("eval") if p.name == seq_name))
    t, x, y, _ = pb.events(seq, *pb.window_bounds(seq)[win])
    lab = seq.event_labels(t, x, y)
    pid, label, _ = pb.patch_labels(x, y, lab)
    sc, ex = pb.score_window(seq, t, x, y, pid)
    W, H = seq.width, seq.height
    fi = int(np.argmin(np.abs(seq.frame_ts - 0.5 * (t[0] + t[-1]))))

    def heat(v):
        img = np.full(768, np.nan)
        img[pid] = v
        return img.reshape(24, 32)

    panels = [("events (raw count)", pb.iwe(ex["uv_raw"], W, H, 0), "gray"),
              ("IWE, IMU rotation warp", pb.iwe(ex["uv_imu"], W, H, 0), "gray"),
              ("IWE, contrast-max rotation", pb.iwe(ex["uv_cm"], W, H, 0), "gray"),
              ("GT mover mask", seq.mover_mask(fi).astype(float), "gray"),
              ("patch labels (1 = mover)", heat(label), "viridis"),
              ("score: count", heat(np.log(sc["count"])), "magma"),
              ("score: imu_blur", heat(sc["imu_blur"]), "magma"),
              ("score: cmax_gain", heat(sc["cmax_gain"]), "magma")]
    fig, axs = plt.subplots(2, 4, figsize=(18, 7))
    for ax, (title, img, cm) in zip(axs.ravel(), panels):
        if cm == "gray" and "mask" not in title:
            img = np.clip(img, 0, np.percentile(img[img > 0], 99) if (img > 0).any() else 1)
        ax.imshow(img, cmap=cm, extent=(0, W, H, 0), interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{seq_name}, window {win}  (|w_imu| = {np.linalg.norm(ex['w_imu']):.2f} rad/s, "
                 f"w_imu = {np.round(ex['w_imu'], 2)}, w_cmax = {np.round(ex['w_cm'], 2)})")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "example_window.png", dpi=90)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--only", help="substring filter on sequence names")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--train-stride", type=int, default=4)
    ap.add_argument("--figure", nargs=2, metavar=("SEQ", "WIN"))
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.split:
        for p in list_sequences(a.split):
            if not a.only or a.only in p.name:
                run_sequence(p, a.stride)
    if a.report:
        report(a.train_stride)
    if a.figure:
        figure(a.figure[0], int(a.figure[1]))
