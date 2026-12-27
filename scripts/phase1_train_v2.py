"""Phase 1 round 2: CfC vs GRU on the moving-camera protocol, packets + per-window context features.

    PYTHONPATH=src .venv/Scripts/python -m liquidmap.phase1_data_v2                  # build cache
    PYTHONPATH=src .venv/Scripts/python scripts/phase1_train_v2.py train --arm cfc --seed 0
    PYTHONPATH=src .venv/Scripts/python scripts/phase1_train_v2.py report             # baselines + table + figure

Each packet gets round 1's 12 features plus the patch's 8 context features (phase1_data_v2), broadcast to
every packet, so both models see the same inputs and the CfC still gets the real gaps. Trained on drop-0
moving-train only (no static train sequences); early stopping on the validation sequence's within-window AUC.
Arms cfc_noctx / gru_noctx are the packets-only ablation (context zeroed). Arms cfc_drop / gru_drop train on
samples each taken at a random drop rate (validation stays clean); added after the first eval scoring.
Eval (moving-eval) is scored once per run with the frozen best-validation weights.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from liquidmap.phase1_baselines import best_threshold, iou_at_threshold, roc_auc
from liquidmap.phase1_data import MAX_PACKETS
from liquidmap.phase1_data_v2 import CTX_NAMES, DROP_RATES, MOVING_EVAL, MOVING_TRAIN, STATIC_TRAIN, load, tag
from liquidmap.phase1_models import PacketCfC, PacketGRU, n_params

OUT = Path("results/phase1_v2")
VAL = "imo/train/scene13_dyn_test_01_000000"  # 5.3% movers, 4.3k mover patches: steadiest within-window AUC
TAGS = [tag(r) for r in DROP_RATES]
BATCH, LR, MAX_EPOCHS, STEPS_PER_EPOCH, PATIENCE = 256, 3e-3, 20, 250, 4
MODELS = {"cfc": lambda n: PacketCfC(n, hidden=26, backbone=32), "gru": lambda n: PacketGRU(n, hidden=31)}


def short(rel):
    return rel.split("/")[-1]


def at_random_rates(rel, seed):
    """Drop-trained arms: each sample of rel taken at one drop rate drawn uniformly (fixed per seed)."""
    d = load(rel, 0.0)
    which = np.random.default_rng([seed, len(d["label"])]).integers(0, len(DROP_RATES), len(d["label"]))
    for i, rate in enumerate(DROP_RATES[1:], 1):
        e = load(rel, rate)
        assert (e["label"] == d["label"]).all() and (e["window"] == d["window"]).all()
        for k in ("x", "n", "count", "ctx"):
            d[k][which == i] = e[k][which == i]
    return d


def train_data(static=False, drop_seed=None):
    rels = [r for r in MOVING_TRAIN if r != VAL] + (STATIC_TRAIN if static else [])
    tr = [load(r, 0.0) if drop_seed is None else at_random_rates(r, drop_seed) for r in rels]
    out = {k: np.concatenate([d[k] for d in tr]) for k in ("x", "n", "count", "ctx", "label")}
    out["seq"] = np.concatenate([np.full(len(d["label"]), i) for i, d in enumerate(tr)])
    return out, load(VAL, 0.0)


def norm_stats(d):
    real = np.arange(MAX_PACKETS)[None] < d["n"][:, None]
    x = d["x"][real].astype(np.float32)
    return (x.mean(0), x.std(0) + 1e-6), (d["ctx"].mean(0), d["ctx"].std(0) + 1e-6)


def tensors(d, stats, idx=slice(None)):
    """Model inputs (gap ms, features, mask, log count) for samples idx; built per batch to save memory."""
    (mx, sx), (mc, sc) = stats
    x = torch.from_numpy(d["x"][idx].astype(np.float32))
    mask = torch.arange(MAX_PACKETS)[None] < torch.from_numpy(d["n"][idx].astype(np.int64))[:, None]
    gap = torch.expm1(x[..., 0]) * mask                       # raw gap (ms) for the CfC gate
    ctx = torch.from_numpy((d["ctx"][idx] - mc) / sc).float()
    feats = torch.cat([(x - torch.from_numpy(mx)) / torch.from_numpy(sx),
                       ctx[:, None].expand(-1, MAX_PACKETS, -1)], -1) * mask.unsqueeze(-1)
    return gap, feats, mask, torch.log1p(torch.from_numpy(d["count"][idx].astype(np.float32)))


@torch.no_grad()
def score(model, d, stats, bs=4096):
    model.eval()
    return torch.cat([model(*tensors(d, stats, slice(i, i + bs))) for i in range(0, len(d["label"]), bs)]).numpy()


def window_auc(score, label, group):
    """Mean over groups (windows) that contain both classes of the AUC among that group's patches."""
    out = []
    for g in np.unique(group):
        s = group == g
        if 0 < label[s].sum() < s.sum():
            out.append(roc_auc(score[s], label[s]))
    return float(np.mean(out)) if out else float("nan")


def train(arm, seed, static=False, balance=False, steps=STEPS_PER_EPOCH, patience=PATIENCE, epochs=MAX_EPOCHS, suffix="", lr=LR):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, val = train_data(static, seed if arm.endswith("_drop") else None)
    # balance: every (sequence, class) cell gets equal sampling mass, plain BCE; else uniform + pos_weight
    cell = tr["seq"] * 2 + tr["label"]
    p_samp = 1.0 / np.bincount(cell)[cell] if balance else np.ones(len(cell))
    p_samp /= p_samp.sum()
    stats = norm_stats(tr)
    if arm.endswith("_noctx"):  # ablation: packets only; ctx / inf = 0 for every sample, same parameter count
        stats = (stats[0], (np.zeros_like(stats[1][0]), np.full_like(stats[1][1], np.inf)))
    y = torch.from_numpy(tr["label"].astype(np.float32))
    model = MODELS[arm.split("_")[0]](tr["x"].shape[-1] + tr["ctx"].shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=None if balance else (y == 0).sum() / (y == 1).sum())
    best, best_state, bad, log, t0 = -1, None, 0, [], time.time()
    for epoch in range(epochs):
        model.train()
        tot = 0.0
        for _ in range(steps):
            idx = rng.choice(len(y), BATCH, p=p_samp)
            loss = lossf(model(*tensors(tr, stats, idx)), y[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        vs = score(model, val, stats)
        wa = window_auc(vs, val["label"], val["window"])
        log.append({"epoch": epoch, "loss": tot / steps, "val_wauc": wa,
                    "val_auc": roc_auc(vs, val["label"]), "s": time.time() - t0})
        print(arm, seed, log[-1], flush=True)
        if wa > best:
            best, bad, best_state = wa, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    out = {"val_wauc": best, "params": n_params(model), "log": json.dumps(log), "train_s": time.time() - t0,
           "val_score": score(model, val, stats)}
    for r in MOVING_EVAL:  # frozen model, scored once
        for tg, rate in zip(TAGS, DROP_RATES):
            out[f"score/{tg}/{short(r)}"] = score(model, load(r, rate), stats)
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    out["config"] = json.dumps(dict(static=static, balance=balance, steps=steps, patience=patience, epochs=epochs, lr=lr))
    np.savez(OUT / "runs" / f"{arm}{suffix}_s{seed}.npz", **out)
    torch.save({"state": best_state, "stats": stats}, OUT / "runs" / f"{arm}{suffix}_s{seed}.pt")
    print("done", arm, seed, "val_wauc", best, "s", time.time() - t0, flush=True)


def logreg(ctx, label, steps=3000):
    """Weighted (pos_weight = neg/pos) logistic regression on standardised hand features, full-batch Adam."""
    torch.manual_seed(0)
    mu, sd = ctx.mean(0), ctx.std(0) + 1e-6
    Xt, yt = torch.from_numpy((ctx - mu) / sd).float(), torch.from_numpy(label.astype(np.float32))
    lin = torch.nn.Linear(ctx.shape[1], 1)
    opt = torch.optim.Adam(lin.parameters(), lr=0.05)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=(yt == 0).sum() / (yt == 1).sum())
    for _ in range(steps):
        loss = lossf(lin(Xt).squeeze(1), yt)
        opt.zero_grad(); loss.backward(); opt.step()
    w, b = lin.weight.detach().numpy()[0] / sd, float(lin.bias) - float((lin.weight.detach().numpy()[0] * mu / sd).sum())
    return lambda c: c @ w + b, (w * sd).tolist()


def metrics(scores, ev, thr):
    """scores/ev: dicts by sequence. Pooled, per-sequence, within-window AUC; patch IoU at threshold thr."""
    names = list(ev)
    s = np.concatenate([scores[n] for n in names])
    l = np.concatenate([ev[n]["label"] for n in names])
    g = np.concatenate([ev[n]["window"] + 100000 * i for i, n in enumerate(names)])
    per = {n: roc_auc(scores[n], ev[n]["label"]) for n in names}
    return {"pooled": roc_auc(s, l), "per_sequence": per, "mean_per_sequence": float(np.mean(list(per.values()))),
            "within_window": window_auc(s, l, g), "iou": iou_at_threshold(s, l, thr),
            "iou_oracle": best_threshold(s, l)[1],  # diagnostic only: threshold picked on eval
            "pred_mover_rate": float((s >= thr).mean())}


def report():
    tr, val = train_data()
    ev = {tg: {short(r): load(r, rate) for r in MOVING_EVAL} for tg, rate in zip(TAGS, DROP_RATES)}
    ev0 = ev["00"]
    res = {"val_sequence": VAL, "val_mover_rate": float(val["label"].mean()),
           "train_mover_rate": float(tr["label"].mean()), "train_patches": int(len(tr["label"])),
           "val_patches": int(len(val["label"])),
           "eval": {n: {"patches": int(len(d["label"])), "mover_rate": float(d["label"].mean()),
                        "windows_both_classes": int(sum(0 < d["label"][d["window"] == w].sum() < (d["window"] == w).sum()
                                                        for w in np.unique(d["window"]))), "travel_m": float(d["travel_m"])}
                    for n, d in ev0.items()},
           "eval_mover_rate": float(np.concatenate([d["label"] for d in ev0.values()]).mean()), "methods": {}}

    def add(name, fn, val_s):  # fn(d) -> score for a data dict; threshold from validation (drop 0)
        thr = best_threshold(val_s, val["label"])[0]
        res["methods"][name] = {tg: metrics({n: fn(d) for n, d in ev[tg].items()}, ev[tg], thr) for tg in TAGS}
        res["methods"][name]["val_within_window"] = window_auc(val_s, val["label"], val["window"])

    # single-feature baselines, sign chosen on train (as A3 did)
    single = {"count": lambda d: d["count"].astype(float)}
    for i, c in enumerate(CTX_NAMES[:6]):
        single[c] = lambda d, i=i: d["ctx"][:, i].astype(float)
    res["signs"] = {}
    for name, fn in single.items():
        sign = 1.0 if roc_auc(fn(tr), tr["label"]) >= 0.5 else -1.0
        res["signs"][name] = sign
        add(name, lambda d, fn=fn, sign=sign: sign * fn(d), sign * fn(val))
    # moving-train picks sign -1 for count; also report +count (round 1's sign), the stronger one within windows
    add("count_plus", lambda d: d["count"].astype(float), val["count"].astype(float))
    lr, w = logreg(tr["ctx"].astype(np.float64), tr["label"])
    res["logreg_weights"] = dict(zip(CTX_NAMES, w))
    add("logreg_ctx", lambda d: lr(d["ctx"].astype(np.float64)), lr(val["ctx"].astype(np.float64)))

    runs = {}
    for f in sorted((OUT / "runs").glob("*.npz")):
        arm, seed = f.stem.rsplit("_s", 1)
        if int(seed) < 5:  # main tables are n = 5; seeds 5-9 (drop arms) feed power_check()
            runs.setdefault(arm, {})[int(seed)] = dict(np.load(f))
    for arm, seeds in runs.items():
        per = []
        for r in seeds.values():
            thr = best_threshold(r["val_score"], val["label"])[0]
            per.append({tg: metrics({n: r[f"score/{tg}/{n}"] for n in ev[tg]}, ev[tg], thr) for tg in TAGS})
        summ = {}
        for tg in TAGS:
            summ[tg] = {k: {"mean": float(np.mean([p[tg][k] for p in per])), "std": float(np.std([p[tg][k] for p in per])),
                            "values": [p[tg][k] for p in per]}
                        for k in ("pooled", "mean_per_sequence", "within_window", "iou", "iou_oracle", "pred_mover_rate")}
            summ[tg]["per_sequence"] = {n: {"mean": float(np.mean([p[tg]["per_sequence"][n] for p in per])),
                                            "std": float(np.std([p[tg]["per_sequence"][n] for p in per]))} for n in ev0}
        res["methods"][arm] = summ
        res["methods"][arm].update({"seeds": sorted(seeds), "params": int(next(iter(seeds.values()))["params"]),
                                    "val_within_window": [float(r["val_wauc"]) for r in seeds.values()],
                                    "train_s": [float(r["train_s"]) for r in seeds.values()]})
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    def cell(m, tg, k):
        v = m[tg][k]
        return f"{v['mean']:.3f} ± {v['std']:.3f}" if isinstance(v, dict) else f"{v:.3f}"
    order = [a for a in ("cfc", "gru", "cfc_drop", "gru_drop", "cfc_noctx", "gru_noctx") if a in runs] + ["logreg_ctx", "count", "count_plus"] + [c for c in CTX_NAMES[:6] if c != "count"]
    lines = []
    for k, title in (("within_window", "Within-window AUC (primary)"), ("pooled", "Pooled AUC"),
                     ("mean_per_sequence", "Mean per-sequence AUC"), ("iou", "Patch IoU, threshold from validation")):
        lines += [f"**{title}**", "", "| method | " + " | ".join(f"drop {t}%" for t in TAGS) + " |", "|---" * (1 + len(TAGS)) + "|"]
        lines += [f"| {a} | " + " | ".join(cell(res["methods"][a], t, k) for t in TAGS) + " |" for a in order]
        lines.append("")
    names = list(ev0)
    lines += ["**Per-sequence AUC, drop 0%**", "", "| method | " + " | ".join(names) + " |", "|---" * (1 + len(names)) + "|"]
    for a in order:
        m = res["methods"][a]["00"]["per_sequence"]
        lines.append(f"| {a} | " + " | ".join(f"{m[n]['mean']:.3f} ± {m[n]['std']:.3f}" if isinstance(m[n], dict) else f"{m[n]:.3f}" for n in names) + " |")
    (OUT / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(json.dumps({k: v for k, v in res.items() if k != "methods"}, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = 100 * np.array(DROP_RATES)
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    style = {"cfc": ("#1f77b4", "o-"), "gru": ("#d62728", "s-"), "cfc_drop": ("#17becf", "o--"), "gru_drop": ("#ff7f0e", "s--"), "cfc_noctx": ("#aec7e8", "o:"), "gru_noctx": ("#ff9896", "s:"), "logreg_ctx": ("#2ca02c", "^--"),
             "count_plus": ("k", "--"), "imu_resid_rel": ("#9467bd", ":"), "flow_dev_rel": ("#8c564b", ":")}
    for a, (c, ls) in style.items():
        if a not in res["methods"]:
            continue
        m = res["methods"][a]
        mean = np.array([m[t]["within_window"]["mean"] if isinstance(m[t]["within_window"], dict) else m[t]["within_window"] for t in TAGS])
        ax.plot(x, mean, ls, color=c, label=a + (f" (n={len(runs[a])})" if a in runs else ""))
        if a in runs:
            sd = np.array([m[t]["within_window"]["std"] for t in TAGS])
            ax.fill_between(x, mean - sd, mean + sd, color=c, alpha=0.2)
    ax.axhline(0.5, color="grey", lw=0.8)
    ax.set_xlabel("events dropped at eval (%)")
    ax.set_ylabel("within-window ROC AUC (moving-eval)")
    ax.set_title("Mover vs ego-motion patches, EVIMO2 moving-camera eval (3 seq)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(OUT / "wauc_vs_drop.png", dpi=150)


def power_check(arms=("cfc_drop", "gru_drop"), seeds=range(10), n_boot=10000):
    """n = 10 seeds: within-window AUC per drop rate, Welch t and seed-bootstrap 95% CI of the CfC - GRU gap.
    Adds metrics.json["power_check_n10"] and a section to table.md; the n = 5 numbers are left as they are."""
    ev = {tg: {short(r): load(r, rate) for r in MOVING_EVAL} for tg, rate in zip(TAGS, DROP_RATES)}
    w = {}
    for a in arms:
        rs = [dict(np.load(OUT / "runs" / f"{a}_s{k}.npz")) for k in seeds]
        w[a] = {tg: np.array([metrics({n: r[f"score/{tg}/{n}"] for n in ev[tg]}, ev[tg], 0.0)["within_window"] for r in rs])
                for tg in TAGS}
    rng = np.random.default_rng(0)
    out = {"arms": list(arms), "seeds": list(seeds), "n_boot": n_boot, "metric": "within_window", "rates": {}}
    a, b = arms
    for tg in TAGS:
        x, y = w[a][tg], w[b][tg]
        d = x.mean() - y.mean()
        vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
        t = d / np.sqrt(vx + vy)
        df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
        from scipy.stats import t as tdist
        boot = rng.choice(x, (n_boot, len(x))).mean(1) - rng.choice(y, (n_boot, len(y))).mean(1)
        out["rates"][tg] = {a: {"mean": float(x.mean()), "std": float(x.std(ddof=1)), "values": x.tolist()},
                            b: {"mean": float(y.mean()), "std": float(y.std(ddof=1)), "values": y.tolist()},
                            "diff": float(d), "welch_t": float(t), "welch_df": float(df),
                            "welch_p_two_sided": float(2 * tdist.sf(abs(t), df)),
                            "boot_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    m = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    m["power_check_n10"] = out
    (OUT / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    lines = ["", "**n = 10 power check: within-window AUC, drop-trained CfC vs drop-trained GRU (seeds 0-9, sample std)**", "",
             f"| drop | {a} | {b} | CfC - GRU | Welch t (df) | p (two-sided) | bootstrap 95% CI |", "|---" * 7 + "|"]
    for tg, r in out["rates"].items():
        lines.append(f"| {tg}% | {r[a]['mean']:.3f} ± {r[a]['std']:.3f} | {r[b]['mean']:.3f} ± {r[b]['std']:.3f} | "
                     f"{r['diff']:+.3f} | {r['welch_t']:.2f} ({r['welch_df']:.1f}) | {r['welch_p_two_sided']:.3f} | "
                     f"[{r['boot_ci95'][0]:+.3f}, {r['boot_ci95'][1]:+.3f}] |")
    tbl = (OUT / "table.md").read_text(encoding="utf-8").split("\n**n = 10 power check")[0].rstrip("\n") + "\n"
    (OUT / "table.md").write_text(tbl + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "report", "check", "power"])
    ap.add_argument("--arm", default="cfc")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--static", action="store_true", help="add the static train sequences")
    ap.add_argument("--balance", action="store_true", help="equal sampling mass per (sequence, class)")
    ap.add_argument("--steps", type=int, default=STEPS_PER_EPOCH)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--lr", type=float, default=LR)
    a = ap.parse_args()
    if a.mode == "check":
        assert abs(window_auc(np.array([1, 2, 3, 4, 9, 9.]), np.array([0, 1, 0, 1, 1, 1]), np.array([0, 0, 1, 1, 2, 2])) - 1.0) < 1e-12
        assert abs(window_auc(np.array([2, 1, 3, 4.]), np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1])) - 0.5) < 1e-12
        print("ok")
    else:
        if a.mode == "train":
            train(a.arm, a.seed, a.static, a.balance, a.steps, a.patience, a.epochs, a.suffix, a.lr)
        elif a.mode == "power":
            power_check()
        else:
            report()
