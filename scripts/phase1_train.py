"""Phase 1 learned models: CfC vs GRU packet classifiers, matched params, drop-rate stress test.

    # one run (writes results/phase1_learned/runs/<arm>_s<seed>.npz)
    PYTHONPATH=src .venv/Scripts/python scripts/phase1_train.py train --arm cfc --seed 0
    # aggregate all runs -> metrics.json, table.md, auc_vs_drop.png
    PYTHONPATH=src .venv/Scripts/python scripts/phase1_train.py report

Arms: cfc, gru (trained on clean events), gru_drop, cfc_drop (each training sample drawn at a
random drop rate from DROP_RATES). Validation (early stopping, IoU threshold) = held-out train sequence VAL_SEQ, all patches.
The eval split is only scored after training finishes, with the frozen best-validation weights.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from liquidmap.evimo import list_sequences
from liquidmap.phase1_baselines import best_threshold, iou_at_threshold, roc_auc
from liquidmap.phase1_data import CAMERA_MOVING_M, DROP_RATES, MAX_PACKETS, VAL_SEQ, load_or_build, train_kw
from liquidmap.phase1_models import MODELS, n_params

OUT = Path("results/phase1_learned")
TAGS = [f"{int(round(r * 100)):02d}" for r in DROP_RATES]
BATCH, LR, MAX_EPOCHS, STEPS_PER_EPOCH, PATIENCE = 256, 3e-3, 25, 250, 4


def tensors(d, tag, mu, sd):
    x = torch.from_numpy(d[f"x_{tag}"].astype(np.float32))
    n = torch.from_numpy(d[f"n_{tag}"].astype(np.int64))
    mask = torch.arange(MAX_PACKETS)[None] < n[:, None]
    gap = torch.expm1(x[..., 0]) * mask      # raw gap in ms for the CfC gate
    feats = (x - mu) / sd * mask.unsqueeze(-1)
    logc = torch.log1p(torch.from_numpy(d[f"count_{tag}"].astype(np.float32)))
    return gap, feats, mask, logc


@torch.no_grad()
def score(model, gap, feats, mask, logc, bs=4096):
    model.eval()
    return torch.cat([model(gap[i:i + bs], feats[i:i + bs], mask[i:i + bs], logc[i:i + bs])
                      for i in range(0, len(gap), bs)]).numpy()


def train(arm, seed):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    drop_aug = arm.endswith("_drop")
    paths = list_sequences("train")
    data = [load_or_build("train", p, **train_kw(p)) for p in paths if p.name != VAL_SEQ]
    val = load_or_build("train", [p for p in paths if p.name == VAL_SEQ][0], **train_kw(VAL_SEQ))

    # feature normalisation from clean train packets
    x0 = np.concatenate([d["x_00"][np.arange(MAX_PACKETS)[None] < d["n_00"][:, None]] for d in data]).astype(np.float32)
    mu, sd = torch.tensor(x0.mean(0)), torch.tensor(x0.std(0) + 1e-6)
    tags = TAGS if drop_aug else ["00"]
    cat = {k: np.concatenate([d[k] for d in data]) for k in ["label"] + [f"{a}_{t}" for t in tags for a in "xn"] + [f"count_{t}" for t in tags]}
    train_t = {t: tensors(cat, t, mu, sd) for t in tags}
    y = torch.from_numpy(cat["label"].astype(np.float32))
    pos_weight = torch.tensor((y == 0).sum().item() / max((y == 1).sum().item(), 1))
    val_t = tensors(val, "00", mu, sd)

    model = MODELS[arm.split("_")[0]](mu.numel())
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best, best_state, bad, log = -1, None, 0, []
    t_start = time.time()
    for epoch in range(MAX_EPOCHS):
        model.train()
        tot = 0.0
        for _ in range(STEPS_PER_EPOCH):
            idx = torch.from_numpy(rng.integers(0, len(y), BATCH))
            if drop_aug:  # each sample at a random cached drop rate
                which = rng.integers(0, len(tags), BATCH)
                parts = [torch.stack([train_t[tags[w]][k][i] for w, i in zip(which, idx.tolist())]) for k in range(4)]
            else:
                parts = [a[idx] for a in train_t["00"]]
            loss = lossf(model(*parts), y[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        auc = roc_auc(score(model, *val_t), val["label"])
        log.append({"epoch": epoch, "loss": tot / STEPS_PER_EPOCH, "val_auc": auc, "s": time.time() - t_start})
        print(arm, seed, log[-1], flush=True)
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)

    # frozen model -> eval split, every drop rate
    out = {"val_auc": best, "params": n_params(model), "log": json.dumps(log), "train_s": time.time() - t_start,
           "val_score": score(model, *val_t), "val_label": val["label"], "val_count": val["count_00"]}
    for p in list_sequences("eval"):
        d = load_or_build("eval", p)
        out[f"label/{p.name}"] = d["label"]
        out[f"travel/{p.name}"] = d["travel_m"]
        for t in TAGS:
            out[f"score/{t}/{p.name}"] = score(model, *tensors(d, t, mu, sd))
            out[f"count/{t}/{p.name}"] = d[f"count_{t}"]
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "runs" / f"{arm}_s{seed}.npz", **out)
    torch.save({"state": best_state, "mu": mu, "sd": sd}, OUT / "runs" / f"{arm}_s{seed}.pt")
    print("done", arm, seed, "val", best, "s", time.time() - t_start, flush=True)


def aucs(scores, labels, travel, thr):
    """pooled, per-sequence, camera-moving (> CAMERA_MOVING_M) and supplementary > 0.2 m subset AUC,
    plus pooled patch-level mover IoU at the validation-chosen threshold thr."""
    names = sorted(labels)
    s = lambda ns: roc_auc(np.concatenate([scores[n] for n in ns]), np.concatenate([labels[n] for n in ns])) if ns else float("nan")
    return {"pooled": s(names),
            "iou": float(iou_at_threshold(np.concatenate([scores[n] for n in names]), np.concatenate([labels[n] for n in names]), thr)),
            # diagnostic only, NOT a valid score: threshold picked on the eval split itself
            "iou_oracle": best_threshold(np.concatenate([scores[n] for n in names]), np.concatenate([labels[n] for n in names]))[1],
            "camera_moving": s([n for n in names if travel[n] > CAMERA_MOVING_M]),
            "travel_gt_0.2m": s([n for n in names if travel[n] > 0.2]),
            "per_sequence": {n: s([n]) for n in names},
            "mean_per_sequence": float(np.mean([s([n]) for n in names]))}


def report():
    runs = {}
    for f in sorted((OUT / "runs").glob("*.npz")):
        arm, seed = f.stem.rsplit("_s", 1)
        runs.setdefault(arm, {})[int(seed)] = dict(np.load(f))
    any_run = next(iter(next(iter(runs.values())).values()))
    names = sorted(k.split("/", 1)[1] for k in any_run if k.startswith("label/"))
    labels = {n: any_run[f"label/{n}"] for n in names}
    travel = {n: float(any_run[f"travel/{n}"]) for n in names}
    metrics = {"eval_sequences": {n: {"travel_m": travel[n], "patches": int(len(labels[n])),
                                      "mover_frac": float(labels[n].mean())} for n in names},
               "camera_moving_threshold_m": CAMERA_MOVING_M,
               "iou_all_mover": float(np.concatenate(list(labels.values())).mean()), "drop_rates": list(DROP_RATES), "arms": {}}
    # event-count baseline on the same patches (count after drop)
    thr_c = best_threshold(any_run["val_count"].astype(float), any_run["val_label"])[0]
    metrics["arms"]["count"] = {t: aucs({n: any_run[f"count/{t}/{n}"].astype(float) for n in names}, labels, travel, thr_c) for t in TAGS}
    metrics["count_val_threshold"] = float(thr_c)
    for arm, seeds in runs.items():
        thr = {k: best_threshold(r["val_score"], r["val_label"])[0] for k, r in seeds.items()}
        per = {t: [aucs({n: r[f"score/{t}/{n}"] for n in names}, labels, travel, thr[k]) for k, r in seeds.items()] for t in TAGS}
        summ = {}
        for t in TAGS:
            summ[t] = {}
            for key in ("pooled", "mean_per_sequence", "iou", "iou_oracle", "camera_moving", "travel_gt_0.2m"):
                v = np.array([a[key] for a in per[t]])
                summ[t][key] = {"mean": float(np.mean(v)), "std": float(np.std(v)), "values": v.tolist()}
            summ[t]["per_sequence"] = {n: {"mean": float(np.mean([a["per_sequence"][n] for a in per[t]])),
                                           "std": float(np.std([a["per_sequence"][n] for a in per[t]]))} for n in names}
        metrics["arms"][arm] = {"seeds": sorted(seeds), "params": int(next(iter(seeds.values()))["params"]),
                                "val_auc": [float(r["val_auc"]) for r in seeds.values()],
                                "train_s": [float(r["train_s"]) for r in seeds.values()], "auc": summ}
    a3 = Path("results/phase1_baselines/metrics.json")
    if a3.exists():
        metrics["a3_baselines_file"] = str(a3)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")

    # table
    learned = [a for a in ("cfc", "gru", "gru_drop", "cfc_drop") if a in runs]
    lines = ["| model | params | seeds | " + " | ".join(f"drop {t}%" for t in TAGS) + " |",
             "|---" * (3 + len(TAGS)) + "|"]
    lines.append("| event count | 0 | - | " + " | ".join(f"{metrics['arms']['count'][t]['pooled']:.3f}" for t in TAGS) + " |")
    for a in learned:
        m = metrics["arms"][a]
        lines.append(f"| {a} | {m['params']} | {len(m['seeds'])} | " + " | ".join(
            f"{m['auc'][t]['pooled']['mean']:.3f} ± {m['auc'][t]['pooled']['std']:.3f}" for t in TAGS) + " |")
    lines += ["", "Mean of per-sequence AUCs (removes between-sequence base-rate effects from pooling):", "",
              "| model | " + " | ".join(f"drop {t}%" for t in TAGS) + " |", "|---" * (1 + len(TAGS)) + "|",
              "| event count | " + " | ".join(f"{metrics['arms']['count'][t]['mean_per_sequence']:.3f}" for t in TAGS) + " |"]
    for a in learned:
        m = metrics["arms"][a]["auc"]
        lines.append(f"| {a} | " + " | ".join(f"{m[t]['mean_per_sequence']['mean']:.3f} ± {m[t]['mean_per_sequence']['std']:.3f}" for t in TAGS) + " |")
    lines += ["", "Pooled patch-level mover IoU (threshold chosen on the validation sequence at drop 0%, held fixed):", "",
              "| model | " + " | ".join(f"drop {t}%" for t in TAGS) + " |", "|---" * (1 + len(TAGS)) + "|",
              "| event count | " + " | ".join(f"{metrics['arms']['count'][t]['iou']:.3f}" for t in TAGS) + " |"]
    for a in learned:
        m = metrics["arms"][a]["auc"]
        lines.append(f"| {a} | " + " | ".join(f"{m[t]['iou']['mean']:.3f} ± {m[t]['iou']['std']:.3f}" for t in TAGS) + " |")
    lines += ["", f"Predicting every patch a mover gives IoU {metrics['iou_all_mover']:.3f}. Diagnostic only (threshold picked on eval, "
              "not a valid score) — best achievable patch IoU at drop 0%: count "
              f"{metrics['arms']['count']['00']['iou_oracle']:.3f}, " + ", ".join(
                  f"{a} {metrics['arms'][a]['auc']['00']['iou_oracle']['mean']:.3f} ± {metrics['arms'][a]['auc']['00']['iou_oracle']['std']:.3f}" for a in learned) + "."]
    lines += ["", "Per-sequence AUC at drop 0% (mean ± std over seeds):", "",
              "| sequence | travel m | patches | mover % | count | " + " | ".join(learned) + " |",
              "|---" * (5 + len(learned)) + "|"]
    for n in names:
        lines.append(f"| {n} | {travel[n]:.2f} | {len(labels[n])} | {100 * labels[n].mean():.1f} | "
                     f"{metrics['arms']['count']['00']['per_sequence'][n]:.3f} | " + " | ".join(
                         f"{metrics['arms'][a]['auc']['00']['per_sequence'][n]['mean']:.3f} ± {metrics['arms'][a]['auc']['00']['per_sequence'][n]['std']:.3f}" for a in learned) + " |")
    lines += ["", "Subset travel > 0.2 m (supplementary; no eval sequence passes 0.4 m):", "",
              "| model | " + " | ".join(f"drop {t}%" for t in TAGS) + " |", "|---" * (1 + len(TAGS)) + "|",
              "| event count | " + " | ".join(f"{metrics['arms']['count'][t]['travel_gt_0.2m']:.3f}" for t in TAGS) + " |"]
    for a in learned:
        m = metrics["arms"][a]["auc"]
        lines.append(f"| {a} | " + " | ".join(f"{m[t]['travel_gt_0.2m']['mean']:.3f} ± {m[t]['travel_gt_0.2m']['std']:.3f}" for t in TAGS) + " |")
    (OUT / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = 100 * np.array(DROP_RATES)
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = {"cfc": "#1f77b4", "gru": "#d62728", "gru_drop": "#ff9896", "cfc_drop": "#aec7e8"}
    for a in learned:
        m = np.array([metrics["arms"][a]["auc"][t]["pooled"]["mean"] for t in TAGS])
        s = np.array([metrics["arms"][a]["auc"][t]["pooled"]["std"] for t in TAGS])
        ax.plot(x, m, "o-", color=colors[a], label=f"{a} (n={len(runs[a])})")
        ax.fill_between(x, m - s, m + s, color=colors[a], alpha=0.25)
    ax.plot(x, [metrics["arms"]["count"][t]["pooled"] for t in TAGS], "k--", label="event count (same patches, after drop)")
    if a3.exists():
        a3c = json.loads(a3.read_text())["eval"]["count"]["pooled"]
        ax.plot([0], [a3c], "k*", ms=12, label=f"A3 event count, no drop ({a3c:.3f})")
    ax.set_xlabel("events dropped at eval (%)")
    ax.set_ylabel("pooled ROC AUC (eval split)")
    ax.set_title("Mover vs ego-motion patches, EVIMO2 IMO eval")
    ax.grid(alpha=0.3)
    ax.set_ylim(0.50, None)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "auc_vs_drop.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "report"])
    ap.add_argument("--arm", default="cfc")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train(a.arm, a.seed) if a.mode == "train" else report()
