"""Phase 1 on 'moving now' labels (workstream D1): rescore saved models, retrain CfC/GRU, rerun the map.

Labels (liquidmap.moving_now): a protocol-mover patch stays a mover only if its object moves >= 2 px on
its own in that 50 ms window (GT object + camera poses); other mover patches are IGNORE. Static patches
are unchanged, so FPR thresholds are comparable with the old protocol.

    PYTHONPATH=src .venv/Scripts/python scripts/phase1_now.py labels     # per-row indep px for the phase1_v2 cache
    PYTHONPATH=src .venv/Scripts/python scripts/phase1_now.py check      # matches flow_residual's cached patches
    PYTHONPATH=src .venv/Scripts/python scripts/phase1_now.py rescore    # saved models + baselines on new labels
    PYTHONPATH=src .venv/Scripts/python scripts/phase1_now.py train cfc 0 [--drop]   # round-2 recipe, CUDA
    PYTHONPATH=src .venv/Scripts/python scripts/phase1_now.py report     # retrained arms, Welch + bootstrap
    PYTHONPATH=src .venv/Scripts/python scripts/phase1_now.py map        # event_grid v2 stage on the best new arm
    PYTHONPATH=src .venv/Scripts/python scripts/phase1_now.py k3         # k3 false-alarm tolerance, 'now' oracle
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import phase1_lowfpr as lf  # noqa: E402
import phase1_train_v2 as v2  # noqa: E402
from liquidmap.evimo import Sequence  # noqa: E402
from liquidmap.moving_now import IGNORE, NOW_PX, now_labels, window_indep_px  # noqa: E402
from liquidmap.phase1_baselines import events, undistort_lut, window_bounds  # noqa: E402
from liquidmap.phase1_data_v2 import DATA, DROP_RATES, MOVING_EVAL, MOVING_TRAIN, cache_file, load, tag  # noqa: E402

OUT = Path("results/phase1_now")
CACHE = Path("D:/datasets/liquidmap_cache/phase1_now")
TAGS = [tag(r) for r in DROP_RATES]
FR_CACHE = Path("D:/datasets/liquidmap_cache/flow_residual")
FR_SCORES = ["count", "plane_r2_mean", "dn_plane_r2_mean", "dn_ratio_s0.5_mean", "ratio_s2.0_mean", "gain_flow"]


# ---------------------------------------------------------------- labels
def indep_file(rel):
    return CACHE / "indep_px" / (rel.replace("/", "__") + ".npy")


def build_indep(rel):
    """Per row of the phase1_v2 cache (same order): the patch's median independent motion (px), nan if none."""
    f = indep_file(rel)
    if f.exists():
        return rel
    z = np.load(cache_file(rel, 0.0))
    lab, win, pat = z["label"], z["window"], z["patch"].astype(int)
    seq = Sequence(DATA / rel)
    lut, wb = undistort_lut(seq), window_bounds(seq)
    out = np.full(len(lab), np.nan)
    for w in np.unique(win[lab == 1]):
        t0, t1 = wb[w]
        t, x, y, _ = events(seq, t0, t1)
        _, pi = window_indep_px(seq, t0, t1, x, y, seq.event_labels(t, x, y), lut)
        m = win == w
        out[m] = pi[pat[m]]
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, out)
    return rel


def build_labels(workers=10):
    from multiprocessing import Pool
    with Pool(workers) as pool:
        for r in pool.imap_unordered(build_indep, MOVING_TRAIN + MOVING_EVAL):
            print("indep", r, flush=True)


def now_label(rel, d=None):
    lab = d["label"] if d is not None else np.load(cache_file(rel, 0.0))["label"]
    return now_labels(lab, np.load(indep_file(rel)))


def survival():
    """Fraction of old mover patches that survive as 'moving now' movers, per sequence."""
    out = {}
    for rel in MOVING_TRAIN + MOVING_EVAL:
        old = np.load(cache_file(rel, 0.0))["label"]
        new = now_label(rel)
        ip = np.load(indep_file(rel))[old == 1]
        out[v2.short(rel)] = {"split": "eval" if rel in MOVING_EVAL else ("val" if rel == v2.VAL else "train"),
                              "patches": int(len(old)), "old_movers": int((old == 1).sum()), "now_movers": int((new == 1).sum()),
                              "survive": float((new == 1).sum() / max((old == 1).sum(), 1)),
                              "unknown": float(np.isnan(ip).mean()), "statics": int((old == 0).sum())}
    return out


def check():
    """Rows of the eval cache must get the same indep px as flow_residual's cached patches (same unit)."""
    for rel in MOVING_EVAL:
        z = np.load(cache_file(rel, 0.0))
        ip = np.load(indep_file(rel))
        P = np.load(FR_CACHE / (rel.replace("/", "__") + ".npz"))
        fr = {(int(w), int(p)): (int(l), v) for w, p, l, v in zip(P["p_win"], P["p_pid"], P["p_label"], P["p_indep_px"])}
        keys = list(zip(z["window"].tolist(), z["patch"].tolist()))
        assert len(fr) == len(keys) and set(fr) == set(keys), (rel, len(fr), len(keys))
        a = np.array([fr[k][1] for k in keys])
        assert (np.array([fr[k][0] for k in keys]) == z["label"]).all()
        mv = z["label"] == 1  # build_indep skips windows with no mover patch; static rows never use indep px
        a, b = a[mv], ip[mv]
        assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[~np.isnan(a)], b[~np.isnan(b)]), rel
        assert (now_labels(z["label"], ip) == now_labels(z["label"], np.array([fr[k][1] for k in keys]))).all()
        print("match", rel, len(keys), "rows")
    assert list(now_labels(np.array([0, 1, 1, 1]), np.array([np.nan, 2.0, 1.9, np.nan]))) == [0, 1, IGNORE, IGNORE]
    print("ok")


# ---------------------------------------------------------------- metrics on new labels
def masked(scores, ev, keep):
    """Drop IGNORE rows: scores {seq: s}, ev {seq: data}, keep {seq: bool mask} -> filtered copies."""
    return ({n: s[keep[n]] for n, s in scores.items()},
            {n: {"label": ev[n]["label"][keep[n]], "window": ev[n]["window"][keep[n]]} for n in ev})


def eval_now():
    """{tg: {seq: data with now labels}} (labels as in now_label, IGNORE kept) and keep masks."""
    ev = lf.eval_data()
    nl = {v2.short(r): now_label(r) for r in MOVING_EVAL}
    for tg in TAGS:
        for n, d in ev[tg].items():
            d["label"] = nl[n]
    return ev, {n: l != IGNORE for n, l in nl.items()}


def val_now():
    _, val = v2.train_data()
    val["label"] = now_label(v2.VAL)
    return val, val["label"] != IGNORE


def now_metrics(scores, ev, keep, val_score, val, vkeep):
    s, e = masked(scores, ev, keep)
    vd = {"label": val["label"][vkeep], "window": val["window"][vkeep]}
    return lf.lowfpr_metrics(s, e, val_score[vkeep], vd)


def summarise(per):
    return {tg: {k: {"mean": float(np.mean([p[tg][k] for p in per])), "std": float(np.std([p[tg][k] for p in per])),
                     "values": [p[tg][k] for p in per]} for k in per[0][tg]} for tg in per[0]}


def score_runs(runs_dir, arms, ev, keep, val, vkeep, seeds=range(5)):
    res = {}
    for arm in arms:
        rs = [dict(np.load(runs_dir / f"{arm}_s{s}.npz")) for s in seeds if (runs_dir / f"{arm}_s{s}.npz").exists()]
        if not rs:
            continue
        per = [{tg: now_metrics({n: r[f"score/{tg}/{n}"] for n in ev[tg]}, ev[tg], keep, r["val_score"], val, vkeep) for tg in TAGS}
               for r in rs]
        res[arm] = summarise(per) | {"seeds": len(rs)}
    return res


def gt_residuals(keep_labels):
    """flow_residual's cached privileged patch scores (drop 0, moving-eval) on the same rows; threshold from
    its train cache (scene13_dyn_test_01 = the validation sequence, every 2nd window)."""
    res = {}
    for name in FR_SCORES:
        s, l, g = [], [], []
        for i, rel in enumerate(MOVING_EVAL):
            P = np.load(FR_CACHE / (rel.replace("/", "__") + ".npz"))
            lab = P["p_label"] if keep_labels == "old" else now_labels(P["p_label"], P["p_indep_px"])
            m = lab != IGNORE
            s.append(P[f"p_{name}"][m]); l.append(lab[m]); g.append(i * 100000 + P["p_win"][m])
        s, l, g = map(np.concatenate, (s, l, g))
        T = np.load(FR_CACHE / (v2.VAL.replace("/", "__") + ".npz"))
        ts, tl = T[f"p_{name}"], T["p_label"]
        r = lf.window_rank(s, g)
        out = {"within_window_auc": v2.window_auc(s, l, g)}
        for f in lf.FPRS:
            k = str(int(f * 100))
            out[f"roc_pooled_{k}"] = lf.recall_at(s, l, lf.thr_at(s, l, f))[0]
            out[f"roc_window_{k}"] = lf.recall_at(r, l, lf.thr_at(r, l, f))[0]
            out[f"val_pooled_{k}"], out[f"val_pooled_{k}_fpr"] = lf.recall_at(s, l, lf.thr_at(ts, tl, f))
        res[name] = {"00": out}
    return res


def fmt(v):
    return f"{v['mean']:.3f} ± {v['std']:.3f}" if isinstance(v, dict) else ("–" if v is None or np.isnan(v) else f"{v:.3f}")


COLS = [("within_window_auc", "within-window AUC"), ("roc_pooled_2", "recall@2% pooled"), ("roc_window_2", "recall@2% window"),
        ("roc_pooled_5", "recall@5% pooled"), ("roc_window_5", "recall@5% window"),
        ("val_pooled_2", "recall at val 2% thr"), ("val_pooled_2_fpr", "realised FPR")]


def table(res, order, tg="00"):
    lines = ["| method | n | " + " | ".join(h for _, h in COLS) + " |", "|---" * (2 + len(COLS)) + "|"]
    for a in order:
        if a in res and tg in res[a]:
            lines.append(f"| {a} | {res[a].get('seeds', '-')} | " + " | ".join(fmt(res[a][tg].get(k, np.nan)) for k, _ in COLS) + " |")
    return lines


def rescore():
    OUT.mkdir(parents=True, exist_ok=True)
    surv = survival()
    ev, keep = eval_now()
    val, vkeep = val_now()
    res = {}
    base = lf.baseline_scores()
    for name in ("count_plus", "count_rel_median", "logreg_ctx"):
        fn = base[name]
        res[name] = {tg: now_metrics({n: fn(d) for n, d in ev[tg].items()}, ev[tg], keep, fn(val), val, vkeep) for tg in TAGS}
    res |= {a + " (r2)": m for a, m in score_runs(Path("results/phase1_v2/runs"), ["cfc", "gru", "cfc_drop", "gru_drop"],
                                                   ev, keep, val, vkeep).items()}
    res |= {a + " (r3)": m for a, m in score_runs(Path("results/phase1_lowfpr/runs"), ["cfc_rank", "gru_rank", "cfc_t_rank", "gru_t_rank"],
                                                   ev, keep, val, vkeep).items()}
    gt_new, gt_old = gt_residuals("now"), gt_residuals("old")
    res |= {f"GT {k}": v for k, v in gt_new.items()}
    out = {"survival": surv, "now_px": NOW_PX, "methods": res, "gt_residuals_old_labels": gt_old}
    (OUT / "rescore_metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    order = ["count_plus", "count_rel_median", "logreg_ctx", "cfc (r2)", "gru (r2)", "cfc_drop (r2)", "gru_drop (r2)",
             "cfc_rank (r3)", "gru_rank (r3)", "cfc_t_rank (r3)", "gru_t_rank (r3)"] + [f"GT {k}" for k in FR_SCORES]
    lines = ["**Survival of old mover patches** (moving now = own motion >= 2 px in the window)", "",
             "| sequence | split | patches | old movers | now movers | survive | indep motion unknown |", "|---|---|---|---|---|---|---|"]
    for n, s in surv.items():
        lines.append(f"| {n} | {s['split']} | {s['patches']} | {s['old_movers']} | {s['now_movers']} | {s['survive']:.1%} | {s['unknown']:.1%} |")
    ev_old = sum(s["old_movers"] for s in surv.values() if s["split"] == "eval")
    ev_new = sum(s["now_movers"] for s in surv.values() if s["split"] == "eval")
    lines += ["", f"Moving-eval: {ev_new} / {ev_old} = {ev_new / ev_old:.1%} of old mover patches survive.", ""]
    for tg in ("00", "50", "90"):
        lines += [f"**Saved models and baselines on 'moving now' labels, drop {tg}%** (moving-eval; GT rows exist at drop 0 only)", ""]
        lines += table(res, order, tg) + [""]
    lines += ["**Same GT residuals on the old (protocol) labels, for reference**", ""] + table(gt_old, list(gt_old)) + [""]
    (OUT / "rescore_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------- retraining (round-2 recipe on new labels)
RECIPE = dict(steps=100, patience=8, epochs=40, lr=1e-3)  # results/phase1_v2 README: --balance --steps 100 --patience 8 --epochs 40 --lr 1e-3


def train(kind, seed, drop):
    """Round-2 recipe (balanced (sequence, class) sampling, BCE, early stopping on validation within-window
    AUC), with IGNORE rows removed from train and validation. Scores every eval row (IGNORE included) so the
    saved run keeps round 2's format: val_score / score/<drop>/<seq> aligned with the phase1_v2 cache."""
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    arm = kind + ("_drop" if drop else "")
    tr, val = v2.train_data(False, seed if drop else None)
    rels = [r for r in MOVING_TRAIN if r != v2.VAL]
    tl = np.concatenate([now_label(r) for r in rels])
    assert len(tl) == len(tr["label"]) and (tl[tl != IGNORE] == tr["label"][tl != IGNORE]).all()
    tr = {k: v[tl != IGNORE] for k, v in tr.items()} | {"label": tl[tl != IGNORE]}
    vl = now_label(v2.VAL)
    vk = vl != IGNORE
    stats = v2.norm_stats(tr)
    cell = tr["seq"] * 2 + tr["label"]
    p_samp = 1.0 / np.bincount(cell)[cell]
    p_samp /= p_samp.sum()
    y = torch.from_numpy(tr["label"].astype(np.float32))
    model = v2.MODELS[kind](tr["x"].shape[-1] + tr["ctx"].shape[-1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=RECIPE["lr"])
    lossf = torch.nn.BCEWithLogitsLoss()

    def fwd(d, idx):
        return model(*(t.to(dev, non_blocking=True) for t in v2.tensors(d, stats, idx)))

    @torch.no_grad()
    def score(d, bs=8192):
        model.eval()
        return torch.cat([fwd(d, slice(i, i + bs)).cpu() for i in range(0, len(d["label"]), bs)]).numpy()

    best, best_state, bad, log, t0 = -1, None, 0, [], time.time()
    for epoch in range(RECIPE["epochs"]):
        model.train()
        tot = 0.0
        for _ in range(RECIPE["steps"]):
            idx = rng.choice(len(y), v2.BATCH, p=p_samp)
            loss = lossf(fwd(tr, idx), y[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        vs = score(val)
        wa = v2.window_auc(vs[vk], vl[vk], val["window"][vk])
        log.append({"epoch": epoch, "loss": tot / RECIPE["steps"], "val_wauc": wa, "s": time.time() - t0})
        print(arm, seed, log[-1], flush=True)
        if wa > best:
            best, bad, best_state = wa, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= RECIPE["patience"]:
                break
    model.load_state_dict(best_state)
    out = {"val_wauc": best, "params": v2.n_params(model), "log": json.dumps(log), "train_s": time.time() - t0,
           "val_score": score(val), "config": json.dumps(RECIPE | {"balance": True, "labels": f"now >= {NOW_PX} px", "device": str(dev)})}
    for r in MOVING_EVAL:  # frozen model, scored once
        for tg, rate in zip(TAGS, DROP_RATES):
            out[f"score/{tg}/{v2.short(r)}"] = score(load(r, rate))
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "runs" / f"{arm}_s{seed}.npz", **out)
    torch.save({"state": {k: v.cpu() for k, v in best_state.items()}, "stats": stats}, OUT / "runs" / f"{arm}_s{seed}.pt")
    print("done", arm, seed, "val_wauc", best, "s", time.time() - t0, flush=True)


ARMS = ["cfc", "gru", "cfc_drop", "gru_drop"]


def welch(x, y, rng, n_boot=10000):
    from scipy.stats import t as tdist
    x, y = np.asarray(x), np.asarray(y)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    t = (x.mean() - y.mean()) / np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    boot = rng.choice(x, (n_boot, len(x))).mean(1) - rng.choice(y, (n_boot, len(y))).mean(1)
    return {"diff": float(x.mean() - y.mean()), "welch_t": float(t), "df": float(df), "p": float(2 * tdist.sf(abs(t), df)),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def report():
    ev, keep = eval_now()
    val, vkeep = val_now()
    res = score_runs(OUT / "runs", ARMS, ev, keep, val, vkeep)
    for a in ARMS:
        rs = [dict(np.load(OUT / "runs" / f"{a}_s{s}.npz")) for s in range(5)]
        res[a]["params"] = int(rs[0]["params"])
        res[a]["val_wauc"] = [float(r["val_wauc"]) for r in rs]
        res[a]["train_s"] = [float(r["train_s"]) for r in rs]
    old = json.loads((OUT / "rescore_metrics.json").read_text(encoding="utf-8"))["methods"]
    rng = np.random.default_rng(0)
    tests = {}
    for a, b in (("cfc", "gru"), ("cfc_drop", "gru_drop")):
        for key in ("within_window_auc", "roc_pooled_2", "roc_window_2"):
            for tg in TAGS:
                tests[f"{a}-{b}|{key}|{tg}"] = welch(res[a][tg][key]["values"], res[b][tg][key]["values"], rng)
    json.dump({"methods": res, "tests": tests}, open(OUT / "metrics.json", "w"), indent=1)
    lines = []
    for key, title in (("within_window_auc", "Within-window AUC"), ("roc_pooled_2", "Recall @ 2% FPR, pooled (ROC point)"),
                       ("roc_window_2", "Recall @ 2% FPR, within-window rank (ROC point)"), ("roc_pooled_5", "Recall @ 5% FPR, pooled"),
                       ("val_pooled_2", "Recall at the validation 2%-FPR threshold"), ("val_pooled_2_fpr", "Realised eval FPR at that threshold")):
        lines += [f"**{title}, moving-eval, 'moving now' labels** (5 seeds, mean ± population std)", "",
                  "| method | params | " + " | ".join(f"drop {t}%" for t in TAGS) + " |", "|---" * (2 + len(TAGS)) + "|"]
        for a in ARMS:
            lines.append(f"| {a} (now-trained) | {res[a]['params']} | " + " | ".join(fmt(res[a][t][key]) for t in TAGS) + " |")
        for a in ("cfc_drop (r2)", "gru_drop (r2)", "count_plus", "count_rel_median"):
            lines.append(f"| {a} | – | " + " | ".join(fmt(old[a][t][key]) for t in TAGS) + " |")
        lines.append("")
    lines += ["**CfC − GRU (Welch t-test, seed-bootstrap 95% CI, n = 5 vs 5)**", "",
              "| pair | metric | drop | diff | t (df) | p | 95% CI |", "|---|---|---|---|---|---|---|"]
    for k, r in tests.items():
        pair, key, tg = k.split("|")
        lines.append(f"| {pair} | {key} | {tg}% | {r['diff']:+.3f} | {r['welch_t']:.2f} ({r['df']:.1f}) | {r['p']:.3f} | [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] |")
    lines += ["", "Validation within-window AUC (now labels) per seed: " + "; ".join(
        f"{a} " + ", ".join(f"{v:.3f}" for v in res[a]["val_wauc"]) for a in ARMS)]
    (OUT / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------- map (B2's event_grid v2 stage)
def run_map(arm):
    import event_grid as eg
    eg.V2_RUNS, eg.V2_ARM, eg.OUT = OUT / "runs", arm, OUT / "map"
    eg.OUT.mkdir(parents=True, exist_ok=True)
    eg.main_v2()


# ---------------------------------------------------------------- k3 false-alarm tolerance (A6's sweep, 'now' oracle)
K3_FA = [0.01, 0.02, 0.05, 0.1]


def now_oracle():
    """fn for grid_noisy_oracle.run_sequence: GT mover pixels of objects moving >= NOW_PX over the 50 ms
    centred on the frame. Also tallies the share of GT mover pixels kept."""
    from liquidmap.moving_now import object_indep_px
    state = {"lut": {}, "kept": 0, "all": 0}

    def fn(seq, i, mk, mover):
        key = str(seq.path)
        if key not in state["lut"]:
            state["lut"] = {key: undistort_lut(seq)}
        near = lambda tq: int(np.argmin(np.abs(seq.frame_ts - tq)))  # noqa: E731
        ts = seq.frame_ts[i]
        ip = object_indep_px(seq, i, near(ts - 0.025), near(ts + 0.025), state["lut"][key])
        ids = [o for o, (v, _) in ip.items() if v >= NOW_PX]
        out = mover & np.isin(seq._mask[mk] // 1000, ids)
        state["kept"] += int(out.sum()); state["all"] += int(mover.sum())
        return out
    return fn, state


def k3_tolerance():
    import grid_noisy_oracle as gn
    from liquidmap.evimo import list_sequences
    sets = {"px_miss0_fa0": ("pixel", (0, 0), [0])} | {f"px_miss0_fa{a:g}": ("pixel", (0, a), gn.SEEDS) for a in K3_FA}
    variants = {"base": {}, "k3": {"k": 3}}
    paths = list_sequences("eval")
    per = {"gt": {}, "now": {}}
    fn, state = now_oracle()
    for si, p in enumerate(paths):
        t1 = time.time()
        per["gt"][p.name], _ = gn.run_sequence(p, sets, 2, si, variants)
        per["now"][p.name], _ = gn.run_sequence(p, sets, 2, si, variants, oracle=fn)
        print(p.name, f"{time.time() - t1:.0f}s", flush=True)

    def obj(src, key):
        g = np.nanmean([r[key]["ghost_ratio"] for r in per[src].values()])
        rec = np.nanmean([r[key]["static_recall_unseen"] for r in per[src].values()])
        return float(g), float(rec), float(rec - g)

    best = max(obj("gt", n)[2] for n in gn.BASELINES)
    res, tol = {}, {}
    fa = [0.0] + K3_FA
    for src in per:
        for vn in variants:
            ob = []
            for a in fa:
                n = "px_miss0_fa0" if a == 0 else f"px_miss0_fa{a:g}"
                o = np.array([obj(src, (n, s, vn)) for s in sets[n][2]])
                res[f"{src}|{vn}|{a:g}"] = {"ghost": o[:, 0].mean(), "recall_unseen": o[:, 1].mean(), "objective": o[:, 2].mean(),
                                            "objective_std": o[:, 2].std()}
                ob.append(o[:, 2].mean())
            t = 0.0 if ob[0] <= best else float("inf")
            if ob[0] > best:
                for (a0, o0), (a1, o1) in zip(zip(fa, ob), zip(fa[1:], ob[1:])):
                    if o1 <= best:
                        t = a0 + (a1 - a0) * (o0 - best) / (o0 - o1)
                        break
            tol[f"{src}|{vn}"] = t
    out = {"sequences": [p.name for p in paths], "best_fixed_objective": best, "fa_tolerance": tol, "results": res,
           "now_share_of_gt_mover_pixels": state["kept"] / max(state["all"], 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "k3_tolerance.json", "w"), indent=1, default=float)
    lines = [f"Eval split ({len(paths)} sequences), GT-depth grid, score = unseen static recall - ghost ratio; best fixed = {best:.3f}. "
             f"'now' oracle keeps {out['now_share_of_gt_mover_pixels']:.1%} of GT mover pixels.", "",
             "| oracle | rule | " + " | ".join(f"FA {a:g}" for a in fa) + " | FA tolerance |", "|---|---|" + "---|" * (len(fa) + 1)]
    for src in per:
        for vn in variants:
            cells = [f"{res[f'{src}|{vn}|{a:g}']['objective']:.3f} ({res[f'{src}|{vn}|{a:g}']['ghost']:.3f} / {res[f'{src}|{vn}|{a:g}']['recall_unseen']:.3f})" for a in fa]
            t = tol[f"{src}|{vn}"]
            lines.append(f"| {src} | {vn} | " + " | ".join(cells) + f" | {'> 0.1' if t == float('inf') else f'{t:.3f}'} |")
    (OUT / "k3_tolerance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "labels":
        build_labels()
    elif mode == "check":
        check()
    elif mode == "rescore":
        rescore()
    elif mode == "train":
        train(sys.argv[2], int(sys.argv[3]), "--drop" in sys.argv)
    elif mode == "report":
        report()
    elif mode == "map":
        run_map(sys.argv[2])
    elif mode == "k3":
        k3_tolerance()
