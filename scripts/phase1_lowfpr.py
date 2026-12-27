"""Round 3: mover recall at low false-alarm rates (FPR 2% / 5%) for B2's map decay (k3 rule).

    PYTHONPATH=src .venv/Scripts/python scripts/phase1_lowfpr.py existing     # (1) metrics from saved round-2 scores
    PYTHONPATH=src .venv/Scripts/python scripts/phase1_lowfpr.py report       # (3) new arms + existing, table, figure

Recall@FPR x (per drop rate, moving-eval):
- "roc": the ROC operating point on eval itself: threshold = (1-x) quantile of eval static-patch scores.
  A property of the score; the threshold is not available at deployment.
- "val": threshold = (1-x) quantile of the validation sequence's static scores (drop 0), applied to eval;
  reports the realised recall and realised FPR. This is what B2's map used.
Both are computed on raw scores ("pooled") and on within-window percentile ranks ("window", B2's v2rank).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import phase1_train_v2 as v2  # noqa: E402
import torch  # noqa: E402
from liquidmap.phase1_data_v2 import CTX_NAMES, DROP_RATES, MOVING_EVAL, MOVING_TRAIN, load, load_grid, tag  # noqa: E402
from liquidmap.phase1_models import PacketCfC, PacketGRU, n_params  # noqa: E402

OUT = Path("results/phase1_lowfpr")
TAGS = [tag(r) for r in DROP_RATES]
FPRS = (0.02, 0.05)


def window_rank(score, window):
    """Within-window percentile rank in (0, 1] (same as B2's event_grid.window_rank)."""
    out = np.empty(len(score))
    for w in np.unique(window):
        m = np.flatnonzero(window == w)
        out[m] = (np.argsort(np.argsort(score[m], kind="stable"), kind="stable") + 1) / len(m)
    return out


def recall_at(score, label, thr):
    lab = label.astype(bool)
    return float((score[lab] > thr).mean()), float((score[~lab] > thr).mean())


def thr_at(score, label, fpr):
    return float(np.quantile(score[~label.astype(bool)], 1 - fpr))


def lowfpr_metrics(scores, ev, val_score, val):
    """scores: {seq: eval score}; ev: {seq: data dict}; val_score on the validation sequence (drop 0)."""
    names = list(ev)
    s = np.concatenate([scores[n] for n in names])
    l = np.concatenate([ev[n]["label"] for n in names])
    r = np.concatenate([window_rank(scores[n], ev[n]["window"]) for n in names])
    vr = window_rank(val_score, val["window"])
    out = {}
    for f in FPRS:
        k = f"{int(f * 100)}"
        out[f"roc_pooled_{k}"] = recall_at(s, l, thr_at(s, l, f))[0]
        out[f"roc_window_{k}"] = recall_at(r, l, thr_at(r, l, f))[0]
        out[f"val_pooled_{k}"], out[f"val_pooled_{k}_fpr"] = recall_at(s, l, thr_at(val_score, val["label"], f))
        out[f"val_window_{k}"], out[f"val_window_{k}_fpr"] = recall_at(r, l, thr_at(vr, val["label"], f))
        out[f"valset_pooled_{k}"] = recall_at(val_score, val["label"], thr_at(val_score, val["label"], f))[0]
    out["within_window_auc"] = v2.metrics(scores, ev, 0.0)["within_window"]
    return out


def baseline_scores():
    """{name: fn(data) -> score} for the round-2 baselines, signs chosen on train as in phase1_train_v2.report."""
    tr, _ = v2.train_data()
    single = {"count_plus": lambda d: d["count"].astype(float)}
    for i, c in enumerate(CTX_NAMES[:6]):
        f = (lambda d, i=i: d["ctx"][:, i].astype(float))
        sign = 1.0 if v2.roc_auc(f(tr), tr["label"]) >= 0.5 else -1.0
        single[c] = (lambda d, f=f, sign=sign: sign * f(d))
    lr, _ = v2.logreg(tr["ctx"].astype(np.float64), tr["label"])
    single["logreg_ctx"] = lambda d: lr(d["ctx"].astype(np.float64))
    return single


def eval_data():
    return {tg: {v2.short(r): load(r, rate) for r in MOVING_EVAL} for tg, rate in zip(TAGS, DROP_RATES)}


def score_existing(runs_dir=Path("results/phase1_v2/runs"), arm_filter=None):
    _, val = v2.train_data()
    ev = eval_data()
    res = {}
    for name, fn in baseline_scores().items():
        res[name] = {tg: lowfpr_metrics({n: fn(d) for n, d in ev[tg].items()}, ev[tg], fn(val), val) for tg in TAGS}
    runs = {}
    for f in sorted(runs_dir.glob("*.npz")):
        arm, seed = f.stem.rsplit("_s", 1)
        if arm_filter is None or arm_filter(arm):
            runs.setdefault(arm, {})[int(seed)] = dict(np.load(f))
    for arm, seeds in runs.items():
        per = [{tg: lowfpr_metrics({n: r[f"score/{tg}/{n}"] for n in ev[tg]}, ev[tg], r["val_score"], val) for tg in TAGS}
               for r in seeds.values()]
        res[arm] = {tg: {k: {"mean": float(np.mean([p[tg][k] for p in per])), "std": float(np.std([p[tg][k] for p in per])),
                             "values": [p[tg][k] for p in per]} for k in per[0][tg]} for tg in TAGS}
        res[arm]["seeds"] = sorted(seeds)
    return res


def fmt(v):
    return f"{v['mean']:.3f} ± {v['std']:.3f}" if isinstance(v, dict) else f"{v:.3f}"


def table(res, order, tgs=("00", "50", "90")):
    lines = []
    for key, title in (("roc_pooled_2", "Recall @ FPR 2%, pooled raw score, ROC point on eval"),
                       ("roc_window_2", "Recall @ FPR 2%, within-window rank, ROC point on eval"),
                       ("roc_pooled_5", "Recall @ FPR 5%, pooled raw score, ROC point on eval"),
                       ("roc_window_5", "Recall @ FPR 5%, within-window rank, ROC point on eval"),
                       ("val_pooled_2", "Recall on eval at the validation 2%-FPR threshold (raw score)"),
                       ("val_pooled_2_fpr", "Realised eval FPR at that threshold (target 0.02)"),
                       ("val_window_2", "Recall on eval at the validation 2%-FPR threshold (window rank)"),
                       ("val_window_2_fpr", "Realised eval FPR at that threshold (window rank, target 0.02)"),
                       ("within_window_auc", "Within-window AUC")):
        lines += [f"**{title}**", "", "| method | n | " + " | ".join(f"drop {t}%" for t in tgs) + " |", "|---" * (2 + len(tgs)) + "|"]
        for a in order:
            if a in res:
                n = len(res[a].get("seeds", [])) or "-"
                lines.append(f"| {a} | {n} | " + " | ".join(fmt(res[a][t][key]) for t in tgs) + " |")
        lines.append("")
    return "\n".join(lines)


EXISTING_ORDER = ["cfc", "gru", "cfc_drop", "gru_drop", "cfc_noctx", "gru_noctx", "logreg_ctx", "count_plus",
                  "count_rel_median", "count_rel_mean", "imu_resid_rel", "flow_gain_rel", "flow_dev_rel", "flow_mag_rel"]


def existing():
    OUT.mkdir(parents=True, exist_ok=True)
    res = score_existing()
    (OUT / "existing_metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    t = table(res, EXISTING_ORDER)
    (OUT / "existing_table.md").write_text(t + "\n", encoding="utf-8")
    print(t)


def report():
    """Round-3 arms (runs/) next to round 2's drop-trained arms (seeds 0-4) and the count baselines."""
    new = score_existing(OUT / "runs")
    old = score_existing(arm_filter=lambda a: a in ("cfc_drop", "gru_drop"))
    for a in ("cfc_drop", "gru_drop"):  # n = 5 like the new arms' comparison set; seeds 5-9 dropped here
        new[a + " (r2)"] = {tg: {k: {"mean": float(np.mean(v["values"][:5])), "std": float(np.std(v["values"][:5])),
                                     "values": v["values"][:5]} for k, v in old[a][tg].items()} for tg in TAGS}
        new[a + " (r2)"]["seeds"] = list(range(5))
    for b in ("count_plus", "count_rel_median", "logreg_ctx", "flow_dev_rel"):
        new[b] = old[b]
    (OUT / "metrics.json").write_text(json.dumps(new, indent=1), encoding="utf-8")
    order = [a for a in sorted(k for k in new if k.split("_")[0] in ("cfc", "gru") and "(r2)" not in k)] + \
        ["cfc_drop (r2)", "gru_drop (r2)", "count_plus", "count_rel_median", "logreg_ctx", "flow_dev_rel"]
    t = table(new, order, tgs=TAGS)
    (OUT / "table.md").write_text(t + "\n", encoding="utf-8")
    print(t)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = 100 * np.array(DROP_RATES)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key, title in zip(axs, ("roc_pooled_2", "roc_window_2"), ("raw score (pooled)", "within-window rank")):
        for a in order:
            m = [new[a][t][key] for t in TAGS]
            mean = np.array([v["mean"] if isinstance(v, dict) else v for v in m])
            ax.plot(x, mean, "o-" if "seeds" in new[a] else "--", label=a)
            if "seeds" in new[a]:
                sd = np.array([v["std"] for v in m])
                ax.fill_between(x, mean - sd, mean + sd, alpha=0.15)
        ax.axhline(0.5, color="r", lw=1, ls=":", label="k3 needs ~0.5")
        ax.set_title(f"mover recall at 2% static FPR, {title}")
        ax.set_xlabel("events dropped at eval (%)")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("recall of mover patches (moving-eval)")
    axs[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(OUT / "recall_at_2pct_fpr.png", dpi=150)


# ---------------------------------------------------------------- round-3 training
# inputs 12 packet + 8 ctx (+16 temporal ctx): params matched within 1%
SIZES = {20: {"cfc": 26, "gru": 31}, 36: {"cfc": 23, "gru": 26}}


def load_t(rel, rate, temporal):
    """Cache rows of round 2; temporal: ctx gets the same patch's context in the previous 2 windows (zeros
    before the first window), from the full per-window grid of seen events at the same drop rate."""
    d = load(rel, rate)
    if temporal:
        g = load_grid(rel, rate).astype(np.float32)
        w, k = d["window"], d["patch"].astype(int)
        prev = [np.where((w >= j)[:, None], g[np.maximum(w - j, 0), k], 0) for j in (1, 2)]
        d["ctx"] = np.concatenate([d["ctx"]] + prev, 1).astype(np.float32)
    return d


def train_data(seed, temporal):
    """Drop-trained setup of round 2 (each sample at one random drop rate, fixed per seed); val clean."""
    parts = []
    for rel in [r for r in MOVING_TRAIN if r != v2.VAL]:
        d = load_t(rel, 0.0, temporal)
        which = np.random.default_rng([seed, len(d["label"])]).integers(0, len(DROP_RATES), len(d["label"]))
        for i, rate in enumerate(DROP_RATES[1:], 1):
            e = load_t(rel, rate, temporal)
            assert (e["label"] == d["label"]).all()
            for k in ("x", "n", "count", "ctx"):
                d[k][which == i] = e[k][which == i]
        parts.append(d)
    tr = {k: np.concatenate([d[k] for d in parts]) for k in ("x", "n", "count", "ctx", "label")}
    tr["seq"] = np.concatenate([np.full(len(d["label"]), i) for i, d in enumerate(parts)])
    return tr, load_t(v2.VAL, 0.0, temporal)


def rank_loss(z, y, frac=0.05):
    """Low-FPR surrogate (partial AUC): every positive vs the hardest frac of the batch's negatives."""
    pos, neg = z[y > 0.5], z[y < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return z.sum() * 0
    top = neg.topk(max(1, int(frac * len(neg)))).values
    return torch.nn.functional.softplus(top[None] - pos[:, None]).mean()


def train(arm, seed, lam=1.0, steps=100, patience=8, epochs=40, lr=1e-3):
    """arm = <cfc|gru>[_t][_rank]: _t temporal features, _rank BCE + lam * rank_loss. Early stopping on the
    validation recall at 2% FPR. Saves runs/<arm>_s<seed>.npz in round 2's format (val_score, score/<drop>/<seq>)."""
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    temporal, use_rank = "_t" in arm, "_rank" in arm
    tr, val = train_data(seed, temporal)
    stats = v2.norm_stats(tr)
    cell = tr["seq"] * 2 + tr["label"]
    p_samp = 1.0 / np.bincount(cell)[cell]
    p_samp /= p_samp.sum()
    y = torch.from_numpy(tr["label"].astype(np.float32))
    n_in = tr["x"].shape[-1] + tr["ctx"].shape[-1]
    kind = arm.split("_")[0]
    model = PacketCfC(n_in, hidden=SIZES[n_in]["cfc"], backbone=32) if kind == "cfc" else PacketGRU(n_in, hidden=SIZES[n_in]["gru"])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = torch.nn.BCEWithLogitsLoss()
    best, best_state, bad, log = -1, None, 0, []
    for epoch in range(epochs):
        model.train()
        for _ in range(steps):
            idx = rng.choice(len(y), v2.BATCH, p=p_samp)
            z = model(*v2.tensors(tr, stats, idx))
            loss = bce(z, y[idx]) + (lam * rank_loss(z, y[idx]) if use_rank else 0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        vs = v2.score(model, val, stats)
        rec = recall_at(vs, val["label"], thr_at(vs, val["label"], 0.02))[0]
        log.append({"epoch": epoch, "val_recall2": rec, "val_wauc": v2.window_auc(vs, val["label"], val["window"])})
        print(arm, seed, log[-1], flush=True)
        if rec > best:
            best, bad, best_state = rec, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    out = {"val_recall2": best, "params": n_params(model), "log": json.dumps(log), "val_score": v2.score(model, val, stats),
           "config": json.dumps(dict(lam=lam, steps=steps, patience=patience, epochs=epochs, lr=lr))}
    for r in MOVING_EVAL:  # frozen model, scored once
        for tg, rate in zip(TAGS, DROP_RATES):
            out[f"score/{tg}/{v2.short(r)}"] = v2.score(model, load_t(r, rate, temporal), stats)
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "runs" / f"{arm}_s{seed}.npz", **out)
    torch.save({"state": best_state, "stats": stats}, OUT / "runs" / f"{arm}_s{seed}.pt")
    print("done", arm, seed, "val_recall2", best, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check":
        s, l = np.r_[np.arange(100.0), 200, 300], np.r_[np.zeros(100), 1, 1]
        assert recall_at(s, l, thr_at(s, l, 0.02)) == (1.0, 0.02)
        assert list(window_rank(np.array([3, 1, 2, 5.]), np.array([0, 0, 0, 1]))) == [1, 1 / 3, 2 / 3, 1]
        print("ok")
    elif mode == "existing":
        existing()
    elif mode == "report":
        report()
    elif mode == "train":
        train(sys.argv[2], int(sys.argv[3]), *(float(a) for a in sys.argv[4:5]))
