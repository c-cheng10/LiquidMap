"""Audit B tables, picks and figure (reads results/audit_b; called through `audit_b.py <cmd>`).

    PYTHONPATH=src .venv/Scripts/python scripts/audit_b.py picks            # OOF picks per config -> picks.json
    PYTHONPATH=src .venv/Scripts/python scripts/audit_b.py tables           # tables.md (OOF + eval), stats.json
    PYTHONPATH=src .venv/Scripts/python scripts/audit_b.py figure
"""

import json

import numpy as np

import audit_b as ab

OUT = ab.OUT
SEG_COLS = (("auc", "AUC"), ("ap", "AP"), ("recall@0.02", "recall@2% FA"), ("iou", "IoU"))


def ms(v, f="{:.3f}"):
    v = np.asarray(v, float)
    return (f.format(v.mean()) + " ± " + f.format(v.std())) if len(v) else "–"


def configs_done(min_runs=4):
    out = []
    for c in ab.CONFIGS:
        if len(ab.runs_of(c)) >= min_runs and all((OUT / "map" / f"{r}_oof.json").exists() for r in ab.runs_of(c)):
            out.append(c)
    return out


def per_run_at(cname, key, full=False):
    """{fold: [(removal, loss) per seed]} at one map setting, on each fold model's held-out sequence."""
    out = {}
    for r in ab.runs_of(cname, {0}):
        held = ab.FOLDS[ab.fold_of(r)]
        f = OUT / "map" / f"{r}_oof{'_full' if full is True else ('_' + full if full else '')}.json"
        if not f.exists():
            continue
        none = ab.load(OUT / "map" / f"base_{held}.json")["none"]
        m = ab.load(f)[key]
        out.setdefault(ab.fold_of(r), []).append((ab.removal(m, none), ab.loss_pp(m, none)))
    return out


def paired_boot(a, b, idx=0, n_boot=4000, seed=0):
    """a, b: {fold: [values per seed]} -> (diff of means, Welch p over runs, 95% CI) bootstrapping folds (= held-out
    sequences, shared by both arms) and seeds within each fold."""
    from scipy.stats import ttest_ind
    rng = np.random.default_rng(seed)
    folds = sorted(set(a) & set(b))
    xa = np.array([v[idx] for f in folds for v in a[f]])
    xb = np.array([v[idx] for f in folds for v in b[f]])
    p = float(ttest_ind(xa, xb, equal_var=False).pvalue) if len(xa) > 1 and len(xb) > 1 else np.nan
    mean = lambda d, fs: np.mean([np.mean([v[idx] for v in d[f]]) for f in fs])  # noqa: E731
    d = []
    for _ in range(n_boot):
        fs = [folds[i] for i in rng.integers(len(folds), size=len(folds))]
        da = np.mean([np.mean([a[f][j][idx] for j in rng.integers(len(a[f]), size=len(a[f]))]) for f in fs])
        db = np.mean([np.mean([b[f][j][idx] for j in rng.integers(len(b[f]), size=len(b[f]))]) for f in fs])
        d.append(da - db)
    return float(mean(a, folds) - mean(b, folds)), p, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def seg_rows(cname, which="oof"):
    rs = [ab.seg_of(r, which) for r in ab.runs_of(cname)]
    return [r for r in rs if r]


# ---------------------------------------------------------------- picks (OOF only; never reads eval)
FAMILIES = {
    "g1_rule": lambda k: k.startswith("net_") and k.endswith("_k3_hl0.02"),       # G1's rule family: k3, hl 0.02, thr sweep
    "binary": lambda k: k.startswith("net_"),                                       # threshold x k x half-life
    "soft": lambda k: k.startswith("prob_"),
    "and": lambda k: k.startswith("and_"),
    "or": lambda k: k.startswith("or_"),
}


def picks():
    """Per config: the OOF pick (std sweep, binary), its static x3 pick; for full-sweep configs the pick per family."""
    res = {"c2": ab.c2_pick()[2]}
    bp = ab.base_pairs(ab.FOLDS)
    bs = ab.summarise(bp)
    res["fixed"] = ab.pick(bs, [k for k in bs if k.startswith("fixed_")])
    res["fixed_static3"] = ab.pick(bs, [k for k in bs if k.startswith("fixed_")], objective="static3")
    res["base_summary"] = bs
    cf = {}
    for c in configs_done():
        k, s = ab.cfg_pick(c)
        k3, _ = ab.cfg_pick(c, objective="static3")
        g1, _ = ab.cfg_pick(c, family="net_")
        cf[c] = {"pick": k, "static3": k3, "summary": {kk: s[kk] for kk in {k, k3} if kk}}
        if all((OUT / "map" / f"{r}_oof_full.json").exists() for r in ab.runs_of(c)):
            pf = ab.oof_pairs(c, True)
            sf = ab.summarise(pf)
            cf[c]["full"] = {}
            for fam, fn in FAMILIES.items():
                kk = ab.pick(sf, [x for x in sf if fn(x)])
                cf[c]["full"][fam] = (kk, sf[kk] if kk else None)
            kk = ab.pick(sf)
            cf[c]["full"]["any"] = (kk, sf[kk] if kk else None)
    res["configs"] = cf
    (OUT / "picks.json").write_text(json.dumps(res, indent=1))
    return res


def tables():
    P = json.loads((OUT / "picks.json").read_text())
    L = ["# Audit B tables", "", "All selection numbers are out-of-fold (OOF): each fold model on its held-out sequence (train_0, train_1, "
         "train_2, val_0). Removal = share of no-decay ghosts per mover voxel removed; loss = unseen-static-recall drop (points). "
         "mean ± std over fold models.", ""]
    bs = P["base_summary"]
    L += ["## Baselines on the 4 selection sequences", "", "| setting | removal | loss (pp) |", "|---|---|---|"]
    for k in ["fixed_0.5s", "fixed_1s", "fixed_2s", "fixed_4s", "fixed_8s", P["c2"], "oracle_k1_hl0.02", "oracle_k3_hl0.02"]:
        L.append(f"| {k}{' (pick)' if k in (P['fixed'], P['c2']) else ''} | {bs[k][0]:.0%} | {bs[k][1]:.2f} |")
    L += ["", "## Per config (OOF)", "", "| config | runs | params | " + " | ".join(c for _, c in SEG_COLS) +
          " | map pick (≤ 2 pp) | removal | loss | static×3 pick | removal | loss |", "|---" * (11 + len(SEG_COLS) - 4) + "|"]
    for c, v in P["configs"].items():
        rs = ab.runs_of(c)
        info = ab.load(OUT / "runs" / f"{rs[0]}.json")
        seg = seg_rows(c)
        s, k, k3 = v["summary"], v["pick"], v["static3"]
        L.append(f"| {c} | {len(rs)} | {info['params']} | " + " | ".join(ms([r[m] for r in seg]) for m, _ in SEG_COLS) +
                 f" | {k} | {s[k][0]:.0%} | {s[k][1]:.2f} | {k3} | {s[k3][0]:.0%} | {s[k3][1]:.2f} |" if k else
                 f"| {c} | {len(rs)} | {info['params']} | " + " | ".join(ms([r[m] for r in seg]) for m, _ in SEG_COLS) + " | none feasible | | | | | |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L).encode("ascii", "replace").decode())


def envelope(summ, keys, budget=ab.BUDGET):
    """Removal of the removal-vs-loss frontier at `budget` pp, linearly interpolated between frontier points (a smoother
    read-out than the discrete pick)."""
    pts = sorted((summ[k][1], summ[k][0]) for k in keys)
    xs, ys, best = [], [], -np.inf
    for x, y in pts:
        if y > best:
            xs.append(x), ys.append(y)
            best = y
    if not xs or xs[0] > budget:
        return np.nan
    return float(np.interp(budget, xs, ys))


def run_level(cname, key, full=False):
    """{fold: [(removal, loss)]} at `key` (fold models of all seeds)."""
    return per_run_at(cname, key, full)


def compare(cname, ref="gru"):
    """OOF: removal at each config's own pick, Δ vs ref (paired bootstrap over held-out sequences and seeds)."""
    ka, _ = ab.cfg_pick(cname)
    kb, _ = ab.cfg_pick(ref)
    if not (ka and kb):
        return None
    a, b = run_level(cname, ka), run_level(ref, kb)
    return {"removal": paired_boot(a, b, 0), "loss": paired_boot(a, b, 1)}


# ---------------------------------------------------------------- OOF overview of every config (selection data only)
def oof_overview():
    """Per config: seg (OOF), net-alone pick and frontier at 2 pp, OR-fusion pick and frontier, Δ vs gru (paired
    bootstrap over held-out sequences and seeds, at each config's own pick). Writes oof.json."""
    out = {}
    for c in ab.CONFIGS:
        rs = ab.runs_of(c, {0})
        if len(rs) < 4 or not all((OUT / "map" / f"{r}_oof.json").exists() for r in rs):
            continue
        row = {"runs": len(rs), "params": ab.load(OUT / "runs" / f"{rs[0]}.json")["params"]}
        seg = [ab.seg_of(r) for r in rs]
        row["seg"] = {m: [s[m] for s in seg] for m, _ in SEG_COLS}
        for fam, full in (("net", False), ("or", "or")):
            if not all((OUT / "map" / f"{r}_oof{'_or' if full else ''}.json").exists() for r in rs):
                continue
            s = ab.summarise(ab.oof_pairs(c, full, seeds={0}))   # seed 0: the data the eval choices were frozen on
            k = ab.pick(s)
            row[fam] = {"pick": k, "removal": s[k][0] if k else np.nan, "loss": s[k][1] if k else np.nan, "env2": envelope(s, list(s))}
            if k:
                row[fam]["per_fold"] = per_run_at(c, k, full)
        out[c] = row
    for c, row in out.items():
        for fam in ("net", "or"):
            if c != "gru" and fam in row and fam in out["gru"] and row[fam]["pick"] and out["gru"][fam]["pick"]:
                a = {int(k): v for k, v in row[fam]["per_fold"].items()}
                b = {int(k): v for k, v in out["gru"][fam]["per_fold"].items()}
                row[fam]["vs_gru_removal"] = paired_boot(a, b, 0)
                row[fam]["vs_gru_loss"] = paired_boot(a, b, 1)
    (OUT / "oof.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def oof_table(out=None):
    out = out or json.loads((OUT / "oof.json").read_text())
    L = ["| config | params | AUC | AP | recall@2% | net pick | removal / loss | frontier @2 pp | Δ removal vs gru [95% CI] | "
         "OR-fusion pick | removal / loss | Δ vs gru OR [95% CI] |", "|---" * 12 + "|"]
    for c, r in out.items():
        n, o = r.get("net", {}), r.get("or", {})
        f = lambda d: (f"{d['vs_gru_removal'][0]*100:+.1f} [{d['vs_gru_removal'][2]*100:+.1f}, {d['vs_gru_removal'][3]*100:+.1f}]"  # noqa: E731
                       if "vs_gru_removal" in d else "–")
        L.append(f"| {c} | {r['params']} | {ms(r['seg']['auc'])} | {ms(r['seg']['ap'])} | {ms(r['seg']['recall@0.02'])} | "
                 f"{n.get('pick') or 'none'} | {n.get('removal', np.nan):.0%} / {n.get('loss', np.nan):.2f} | {n.get('env2', np.nan):.0%} | {f(n)} | "
                 f"{o.get('pick', '–')} | {o.get('removal', np.nan):.0%} / {o.get('loss', np.nan):.2f} | {f(o)} |")
    return "\n".join(L)


# ---------------------------------------------------------------- eval choices (all picked on OOF before any eval map is run)
def choices(cnames, extra_full=("gru", "ff", "cfc")):
    """{cname: {label: key}}: net-alone pick and OR-fusion pick for every config; for the full-sweep arms also the G1-rule,
    soft and AND family picks."""
    out = {}
    for c in cnames:
        d = {}
        k, _ = ab.cfg_pick(c)
        if k:
            d["net"] = k
        ko, _ = ab.cfg_pick(c, "or")
        if ko:
            d["or"] = ko
        if c in extra_full:
            s = ab.summarise(ab.oof_pairs(c, True))
            for fam in ("g1_rule", "binary", "soft", "and", "or"):
                kk = ab.pick(s, [x for x in s if FAMILIES[fam](x)])
                if kk:
                    d[f"full_{fam}"] = kk
        out[c] = d
    return out


def run_eval(cnames):
    cnames = cnames.split(",") if isinstance(cnames, str) else cnames
    ch = choices(cnames)
    prev = json.loads((OUT / "eval_choices.json").read_text()) if (OUT / "eval_choices.json").exists() else {}
    for c, d in ch.items():   # a choice, once scored on eval, is frozen
        if c in prev:
            assert all(prev[c].get(l, k) == k for l, k in d.items()), (c, prev[c], d)
    prev |= ch
    (OUT / "eval_choices.json").write_text(json.dumps(prev, indent=1))
    ab.mapeval({c: list(set(d.values())) for c, d in ch.items()})


def eval_summary(cname, key, names=("eval_0", "eval_1")):
    """mean ± std over fold models of the macro over `names` (removal, loss), plus {run: {seq: value}} for stats."""
    e = ab.eval_at(cname, key, names)
    e = {r: v for r, v in e.items() if len(v) == len(names)}
    rem = {r: {n: x[0] for n, x in v.items()} for r, v in e.items()}
    los = {r: {n: x[1] for n, x in v.items()} for r, v in e.items()}
    mr = [np.mean(list(v.values())) for v in rem.values()]
    ml = [np.mean(list(v.values())) for v in los.values()]
    return {"removal": mr, "loss": ml, "rem": rem, "los": los, "per_seq": {n: (float(np.mean([v[n] for v in rem.values()])), float(np.mean([v[n] for v in los.values()]))) for n in names} if rem else {}}


def fmt_eval(s):
    if not s["removal"]:
        return "– / –"
    if len(s["removal"]) == 1:
        return f"{s['removal'][0]:.0%} / {s['loss'][0]:.2f}"
    return f"{np.mean(s['removal']):.0%} ± {np.std(s['removal']):.0%} / {np.mean(s['loss']):.2f} ± {np.std(s['loss']):.2f}"


def figure(rows_json=None):
    """(a) OOF picks per config: removal vs static loss (net alone, and net OR conflict2), with fixed decay and conflict2.
    (b) Eval head-to-head (eval_0 + eval_1): removal with the static loss printed on each bar."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    oof = json.loads((OUT / "oof.json").read_text())
    H = json.loads((OUT / "headline.json").read_text())
    bs = ab.summarise(ab.base_pairs(ab.FOLDS))
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.1, 1]})
    a = ax[0]
    a.axvline(ab.BUDGET, color="0.6", ls="--", lw=1)
    for c, r in oof.items():
        for fam, mk, col in (("net", "o", "#4269d0"), ("or", "^", "#ef8a3a")):
            if fam in r and r[fam]["pick"]:
                a.scatter(r[fam]["loss"], 100 * r[fam]["removal"], marker=mk, color=col, s=36, zorder=3)
                if fam == "net" and c in ("gru", "gru_s3200", "cfc", "gru_depth", "gru_w100", "gru_c5k"):
                    a.annotate(c + (" (GT depth input)" if c == "gru_depth" else ""), (r[fam]["loss"], 100 * r[fam]["removal"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    for k, lab in (("fixed_2s", "fixed 2 s"), (ab.c2_pick()[2], "conflict2")):
        a.scatter(bs[k][1], 100 * bs[k][0], marker="*", s=160, color="k", zorder=4)
        a.annotate(lab, (bs[k][1], 100 * bs[k][0]), fontsize=8, xytext=(5, -10), textcoords="offset points")
    a.scatter([], [], marker="o", color="#4269d0", label="per-pixel net alone (each config's pick)")
    a.scatter([], [], marker="^", color="#ef8a3a", label="net OR conflict2 (each config's pick)")
    a.set_xlabel("unseen static recall lost (points), OOF mean over 4 held-out sequences")
    a.set_ylabel("ghosts removed vs no decay (%)")
    a.set_title("(a) Selection data: every config at its ≤ 2 pp pick")
    a.legend(loc="lower right", fontsize=8, frameon=False)
    b = ax[1]
    labs = [r["label"] for r in H]
    y = np.arange(len(H))[::-1]
    m = [100 * np.mean(r["removal"]) for r in H]
    e = [100 * np.std(r["removal"]) if len(r["removal"]) > 1 else 0 for r in H]
    col = ["#9a9a9a" if r["kind"] == "baseline" else ("#4269d0" if r["kind"] == "net" else "#ef8a3a") for r in H]
    b.barh(y, m, xerr=e, color=col, capsize=3)
    for yi, r, mi, ei in zip(y, H, m, e):
        b.text(mi + ei + 1.5, yi, f"{np.mean(r['loss']):.1f} pp", va="center", fontsize=8)
    b.set_yticks(y, labs, fontsize=8)
    b.set_xlabel("ghosts removed vs no decay (%), eval_0 + eval_1; label = static recall lost")
    b.set_title("(b) Eval, scored once per choice (mean ± std over fold models)")
    b.set_xlim(0, 100)
    for s in ("top", "right"):
        a.spines[s].set_visible(False), b.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "figure.png", dpi=120)
    print("figure written")


def g1_rows(arm_tag, names=("eval_0", "eval_1")):
    """G1 as reported: each G1 run's val_0-picked config on eval (results/pixel/map), as {run: {seq: (removal, loss)}}."""
    import pixel_eval as pe
    out = {}
    for r in pe.runs():
        if not r.startswith(arm_tag + "_s"):
            continue
        k = pe.val_picks(r)["best"]
        for n in names:
            none = ab.load(pe.OUT / "map" / f"base_{n}.json")["none"]
            m = ab.load(pe.OUT / "map" / f"{r}_{n}.json")[k] if k else none
            out.setdefault(r, {})[n] = (ab.removal(m, none), ab.loss_pp(m, none))
    return out


def stat_vs(a, b):
    """a, b: {run: {seq: value}}. Welch over run means (one-sample t vs b's value if b is deterministic) and a bootstrap
    over runs and sequences."""
    from scipy.stats import ttest_1samp
    if len(b) > 1:
        return ab.welch_boot(a, b)
    d, _, lo, hi = ab.welch_boot(a, {**b, "_dup": next(iter(b.values()))})
    ma = np.array([np.mean(list(v.values())) for v in a.values()])
    p = float(ttest_1samp(ma, np.mean(list(next(iter(b.values())).values()))).pvalue) if len(ma) > 1 else np.nan
    return d, p, lo, hi


def headline(opt="gru_s3200", opt_keys=None):
    """Head-to-head on eval (eval_0 + eval_1; slow_0 separately). opt_keys: the frozen OOF picks {'net': key, 'or': key}."""
    ch = json.loads((OUT / "eval_choices.json").read_text())
    opt_keys = opt_keys or ch[opt]
    c2 = ab.c2_pick()[2]
    spec = [("fixed 2 s decay (OOF pick)", "baseline", None, "fixed_2s"), ("conflict2, no classifier (OOF pick)", "baseline", None, c2),
            ("G1 best as reported: ConvGRU w5, val_0 pick", "g1", "gru_w5", None), ("G1 ConvGRU w10 as reported", "g1", "gru_w10", None),
            ("G1 recipe under CV, G1 rule family (k3, hl 0.02)", "net", "gru", ch["gru"]["full_g1_rule"]),
            ("G1 recipe under CV, re-picked rule", "net", "gru", ch["gru"]["net"]),
            ("G1 recipe under CV, OR conflict2", "or", "gru", ch["gru"]["or"]),
            (f"optimised: {opt}, net alone", "net", opt, opt_keys["net"]),
            (f"optimised: {opt}, net OR conflict2", "or", opt, opt_keys["or"])]
    rows = []
    for lab, kind, c, k in spec:
        r = {"label": lab, "kind": "baseline" if kind == "baseline" else ("net" if kind in ("net", "g1") else "or"), "cfg": c, "key": k}
        for names, sfx in ((("eval_0", "eval_1"), ""), (("slow_0",), "_slow")):
            e = g1_rows(c, names) if kind == "g1" else ab.eval_at(c, k, names)
            e = {q: v for q, v in e.items() if len(v) == len(names)}
            r["removal" + sfx] = [float(np.mean([x[0] for x in v.values()])) for v in e.values()]
            r["loss" + sfx] = [float(np.mean([x[1] for x in v.values()])) for v in e.values()]
            r["n" + sfx] = len(e)
            if sfx == "":
                r["_rem"] = {q: {n: x[0] for n, x in v.items()} for q, v in e.items()}
                r["_los"] = {q: {n: x[1] for n, x in v.items()} for q, v in e.items()}
        rows.append(r)
    ref = {x["label"]: x for x in rows}
    for r in rows:
        if r["label"].startswith("optimised"):
            r["vs"] = {o: {"removal": stat_vs(r["_rem"], ref[o]["_rem"]), "loss": stat_vs(r["_los"], ref[o]["_los"])}
                       for o in [x["label"] for x in rows[:5]] + ["G1 recipe under CV, OR conflict2"]}
    for r in rows:
        r.pop("_rem"), r.pop("_los")
    (OUT / "headline.json").write_text(json.dumps(rows, indent=1))
    L = ["| setup | fold models | eval: removal / static loss (pp) | slow_0 control: removal / loss |", "|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['label']} | {r['n']} | {fmt_eval(r)} | {fmt_eval({'removal': r['removal_slow'], 'loss': r['loss_slow']})} |")
    L += ["", "| optimised vs | metric | diff | Welch p | 95% CI (bootstrap: models × sequences) |", "|---|---|---|---|---|"]
    for r in rows:
        for o, d in r.get("vs", {}).items():
            for m, (df, p, lo, hi) in d.items():
                sc = 100 if m == "removal" else 1
                L.append(f"| {r['label']} vs {o} | {m} | {df * sc:+.1f} | {p:.3f} | [{lo * sc:+.1f}, {hi * sc:+.1f}] |")
    return "\n".join(L)


def full_table(arms=("gru", "ff", "cfc")):
    """Item 1: map-side operating point families on OOF (pick, removal / loss) and the same frozen pick on eval."""
    ch = json.loads((OUT / "eval_choices.json").read_text())
    L = ["| arm | family | OOF pick | OOF removal / loss | frontier @ 2 pp | eval removal / loss |", "|---|---|---|---|---|---|"]
    for c in arms:
        s = ab.summarise(ab.oof_pairs(c, True))
        for fam in ("g1_rule", "binary", "soft", "and", "or"):
            keys = [x for x in s if FAMILIES[fam](x)]
            k = ab.pick(s, keys)
            ev = fmt_eval(eval_summary(c, ch[c][f"full_{fam}"])) if f"full_{fam}" in ch.get(c, {}) else "–"
            L.append(f"| {c} | {fam} | {k} | {s[k][0]:.0%} / {s[k][1]:.2f} | {envelope(s, keys):.0%} | {ev} |" if k else f"| {c} | {fam} | none | | | |")
    return "\n".join(L)


def post_eval():
    """Called at the end of every post-loop pass: freeze and score on eval every config whose seed-0 OOF sweeps are
    complete, and score frozen keys for runs added later (e.g. a second seed). One map job at a time (shared workers)."""
    prev = json.loads((OUT / "eval_choices.json").read_text()) if (OUT / "eval_choices.json").exists() else {}
    new = []
    for c in ab.CONFIGS:
        rs = ab.runs_of(c, {0})
        if c in prev or len(rs) < 4:
            continue
        if all((OUT / "map" / f"{r}_oof{x}.json").exists() for r in rs for x in ("", "_or")):
            new.append(c)
    if new:
        ch = choices(new, extra_full=())
        prev |= ch
        (OUT / "eval_choices.json").write_text(json.dumps(prev, indent=1))
    ab.mapeval({c: list(set(d.values())) for c, d in prev.items()})


def drop_table(cnames=("gru", "gru_dropfix", "gru_dropres")):
    """Item 5 (event drop): segmentation on 50%-event-drop test data, held-out fold sequence (OOF) and eval_0+eval_1.
    Δ vs gru: paired bootstrap over folds (seed 0)."""
    rows, per = [], {}
    for c in cnames:
        rs = [r for r in ab.runs_of(c, {0}) if f"{ab.load(OUT / 'runs' / f'{r}.json')['held']}_drop50" in ab.load(OUT / "runs" / f"{r}.json")["hist"]]
        if len(rs) < 4:
            continue
        clean = [ab.seg_of(r) for r in rs]
        held = [ab.seg_of(r, f"{ab.load(OUT / 'runs' / f'{r}.json')['held']}_drop50") for r in rs]
        ev = [ab.seg_of(r, "eval_0_drop50") for r in rs] + [ab.seg_of(r, "eval_1_drop50") for r in rs]
        per[c] = {int(ab.load(OUT / "runs" / f"{r}.json")["fold"]): [(h["ap"], 0.0)] for r, h in zip(rs, held)}
        rows.append((c, clean, held, ev))
    L = ["| config | clean OOF AP | drop50 OOF AUC | drop50 OOF AP | drop50 OOF recall@2% | drop50 eval AP | Δ drop50 OOF AP vs gru [95% CI] |",
         "|---" * 7 + "|"]
    for c, clean, held, ev in rows:
        d = paired_boot(per[c], per["gru"], 0) if c != "gru" and "gru" in per else None
        L.append(f"| {c} | {ms([s['ap'] for s in clean])} | {ms([s['auc'] for s in held])} | {ms([s['ap'] for s in held])} | "
                 f"{ms([s['recall@0.02'] for s in held])} | {ms([s['ap'] for s in ev if s])} | "
                 + (f"{d[0]:+.3f} [{d[2]:+.3f}, {d[3]:+.3f}] (p={d[1]:.2f})" if d else "–") + " |")
    return "\n".join(L)


def config_eval_table():
    """Every config with frozen choices: eval (eval_0 + eval_1) at its frozen net-alone and OR-conflict2 picks, with Welch/
    bootstrap Δ vs gru at gru's own frozen picks. Each config was scored once at its own OOF-frozen keys."""
    ch = json.loads((OUT / "eval_choices.json").read_text())
    oof = json.loads((OUT / "oof.json").read_text()) if (OUT / "oof.json").exists() else {}
    base = {f: eval_summary("gru", ch["gru"][f]) for f in ("net", "or")}
    L = ["| config | models | OOF net removal / loss | eval net removal / loss | Δ eval net removal vs gru [CI] | "
         "OOF OR removal / loss | eval OR removal / loss | Δ eval OR removal vs gru [CI] |", "|---" * 8 + "|"]
    for c in ab.CONFIGS:
        if c not in ch:
            continue
        cells = [c]
        for f in ("net", "or"):
            s = eval_summary(c, ch[c][f])
            o = oof.get(c, {}).get(f, {})
            d = stat_vs(s["rem"], base[f]["rem"]) if c != "gru" and s["rem"] else None
            if f == "net":
                cells.append(str(len(s["removal"])))
            cells += [f"{o.get('removal', np.nan):.0%} / {o.get('loss', np.nan):.2f}" if o else "–", fmt_eval(s) if s["removal"] else "–",
                      f"{d[0]*100:+.1f} [{d[2]*100:+.1f}, {d[3]*100:+.1f}]" if d else "–"]
        L.append("| " + " | ".join(cells) + " |")
    return "\n".join(L)
