"""Audit batch A, items 1 and 4: recomputations from saved metrics and saved scores only (no map or model runs).

    PYTHONPATH=src .venv/Scripts/python scripts/audit_saved.py objectives   # -> results/audit_a/objectives.{json,md}
    PYTHONPATH=src .venv/Scripts/python scripts/audit_saved.py wauc         # -> results/audit_a/wauc.{json,md}
    PYTHONPATH=src .venv/Scripts/python scripts/audit_saved.py bootstrap    # -> results/audit_a/bootstrap.{json,md}
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
OUT = Path("results/audit_a")
MAX_DROP = 0.02
EPS, EPS_REMOVAL = 1e-3, 0.01   # "beats" needs a margin: 0.001 on a score, 1 pp of ghosts removed


# ---------------------------------------------------------------- objectives
OBJ = {"equal": lambda g, u: u - g, "ghost x0.5": lambda g, u: u - 0.5 * g, "ghost x2": lambda g, u: u - 2 * g,
       "ghost x5": lambda g, u: u - 5 * g, "static x3": lambda g, u: 3 * u - g}


def judge(rows, none="none", fixed_names=None):
    """rows {name: (ghost, unseen recall)}. For each objective: best fixed-family row (incl. none) and the score of
    every row. 'conservative': feasible if unseen recall drops <= 2 pp from none; score = share of none's ghosts
    removed (normalisation-free: identical whether ghosts are divided by occupied or by mover voxels)."""
    g0, u0 = rows[none]
    fixed_names = fixed_names or [n for n in rows if n == none or n.startswith("fixed")]
    out = {}
    for on, f in OBJ.items():
        sc = {n: f(*rows[n]) for n in rows}
        best = max(fixed_names, key=sc.get)
        out[on] = {"best_fixed": best, "best_fixed_score": sc[best], "score": sc,
                   "beats": {n: bool(sc[n] > sc[best] + EPS) for n in rows}}
    sc = {n: ((1 - rows[n][0] / g0) if u0 - rows[n][1] <= MAX_DROP + 1e-12 else -np.inf) if g0 > 0 else np.nan
          for n in rows}
    best = max(fixed_names, key=lambda n: sc[n])
    out["conservative"] = {"best_fixed": best, "best_fixed_score": sc[best], "score": sc,
                           "beats": {n: bool(sc[n] > sc[best] + EPS_REMOVAL) for n in rows}}
    return out


def objectives():
    res, lines = {}, ["# Item 1: verdicts under other map objectives (saved metrics only)", ""]
    # A1: fixed half-life pick on train
    a1 = json.load(open("results/grid/metrics.json"))
    cfg = list(a1["settings"]["configs"])

    def a1rows(split, key="ghost_ratio"):
        return {n: (np.nanmean([r["summary"][n][key] for r in a1[split].values()]),
                    np.nanmean([r["summary"][n]["static_recall_unseen"] for r in a1[split].values()])) for n in cfg}
    tr, ev = a1rows("train"), a1rows("eval")
    fam = [n for n in cfg if n == "none" or n.startswith("fixed")]
    jt = judge(tr, fixed_names=fam)
    orig = max([n for n in cfg if n.startswith("fixed")],
               key=lambda n: np.nanmean([r["summary"][n]["static_recall"] for r in a1["train"].values()])
               - np.nanmean([r["summary"][n]["ghost_ratio"] for r in a1["train"].values()]))
    res["a1_fixed_pick"] = {"original_objective_pick": orig, **{on: jt[on]["best_fixed"] for on in jt}}
    lines += ["## A1 fixed-decay pick on train (#25)", "",
              f"Original pick (static recall incl. in-view − ghost, fixed family only): **{orig}**.", "",
              "| objective | train pick (none allowed) | eval ghost ratio | eval unseen recall | eval ghosts removed vs none |",
              "|---|---|---|---|---|"]
    for on in jt:
        p = jt[on]["best_fixed"]
        lines.append(f"| {on} | {p} | {ev[p][0]:.3f} | {ev[p][1]:.3f} | {1 - ev[p][0] / ev['none'][0]:.0%} |")
    lines.append(f"| (original) | {orig} | {ev[orig][0]:.3f} | {ev[orig][1]:.3f} | {1 - ev[orig][0] / ev['none'][0]:.0%} |")
    lines += ["", "Fixed family on train (ghost ratio / unseen recall): " + ", ".join(f"{n} {tr[n][0]:.3f}/{tr[n][1]:.3f}" for n in fam), ""]

    # A6 rows (eval) and variants
    a6 = json.load(open("results/grid_noise/metrics.json"))["rows"]
    rows = {n: (r["ghost_ratio"][0], r["static_recall_unseen"][0]) for n, r in a6.items()}
    j6 = judge(rows)
    key_rows = ["oracle_clean", "px_miss0_fa0.005", "px_miss0_fa0.01", "px_miss0_fa0.02", "px_miss0.5_fa0", "px_miss0.25_fa0.01", "patch_flip0", "patch_flip0.1"]
    res["a6"] = {on: {"best_fixed": j6[on]["best_fixed"], "beats": {n: j6[on]["beats"][n] for n in key_rows}} for on in j6}
    lines += ["## A6 noisy-oracle rows, base rule (eval; the split A6 used)", "",
              "Yes = beats the best of none/fixed under that objective by > 0.001. conservative = removes > 1 pp more of no-decay's ghosts "
              "than the best fixed setting while losing ≤ 2 pp unseen recall.", "",
              "| row | " + " | ".join(j6) + " |", "|---|" + "---|" * len(j6)]
    for n in key_rows:
        lines.append(f"| {n} | " + " | ".join("yes" if j6[on]["beats"][n] else "no" for on in j6) + " |")
    lines.append("| *best fixed* | " + " | ".join(j6[on]["best_fixed"] for on in j6) + " |")

    var = json.load(open("results/grid_noise/variants.json"))
    vres = {tuple(k.split("|")): v for k, v in var["results"].items()}
    vrows = {f"{vn}|{n}": (r["ghost"], r["recall_unseen"]) for (vn, n), r in vres.items()}
    vrows.update({n: rows[n] for n in rows if n == "none" or n.startswith("fixed")})
    jv = judge(vrows)
    lines += ["", "### Decay variants (A6 --variants, eval): FA tolerance and perfect-patch verdict per objective", "",
              "| variant | " + " | ".join(f"{on}: tol / patch" for on in jv) + " |", "|---|" + "---|" * len(jv)]
    fa = [0, 0.01, 0.02, 0.05, 0.1, 0.25]
    res["variants"] = {}
    for vn in var["settings"]["variants"]:
        cells = []
        for on in jv:
            best = jv[on]["best_fixed_score"]
            ob = [jv[on]["score"][f"{vn}|px_miss0_fa0" if a == 0 else f"{vn}|px_miss0_fa{a:g}"] for a in fa]
            tol = tolerance(fa, ob, best)
            pp = jv[on]["beats"][f"{vn}|patch_flip0"]
            res["variants"].setdefault(vn, {})[on] = {"tolerance": tol, "perfect_patch_beats": pp}
            cells.append(f"{'>0.25' if tol == np.inf else f'{tol:.3f}'} / {'yes' if pp else 'no'}")
        lines.append(f"| {vn} | " + " | ".join(cells) + " |")
    lines.append("| *best fixed* | " + " | ".join(jv[on]["best_fixed"] for on in jv) + " |")
    lines.append("")

    # classifier maps (EVIMO2 event map and GT-depth map): phase1_now map + event_grid round 2
    for label, f in [("phase1_now map (now-trained cfc_drop)", "results/phase1_now/map/metrics.json"),
                     ("event_grid round 2 (r2 cfc_drop)", "results/event_grid/metrics.json")]:
        m = json.load(open(f))["round2"]["results"]
        for src in ("gt", "event"):
            names = ["none", "fixed_2s", "oracle_k3"] + [p for p in ("v2", "v2iou", "v2rank")]
            rr = {}
            for n in names:
                if n in ("none", "fixed_2s", "oracle_k3"):
                    rr[n] = tuple(np.mean([r["summary"][src][n][k] for r in m.values()]) for k in ("ghost_ratio", "static_recall_unseen"))
                else:
                    rr[n] = tuple(np.mean([np.mean([r["summary"][src][f"{n}_s{sd}_k3"][k] for r in m.values()]) for sd in range(5)])
                                  for k in ("ghost_ratio", "static_recall_unseen"))
            jj = judge(rr)
            res.setdefault("classifier_maps", {})[f"{label}|{src}"] = {on: {"best_fixed": jj[on]["best_fixed"],
                                                                            "beats": jj[on]["beats"]} for on in jj}
            lines += [f"### {label}, {src} map (3 moving-eval sequences)", "",
                      "| row | ghost / unseen | " + " | ".join(jj) + " |", "|---|---|" + "---|" * len(jj)]
            for n in rr:
                lines.append(f"| {n} | {rr[n][0]:.3f} / {rr[n][1]:.3f} | " + " | ".join("yes" if jj[on]["beats"][n] else "no" for on in jj) + " |")
            lines.append("")

    # sim (GT depth) and sim_v2e: ghost ratio and ghosts per mover voxel
    for ds in ("sim", "sim_v2e"):
        m = json.load(open(f"results/{ds}/map_metrics.json"))
        arm = m["arm"]
        for seq, r in m["results"].items():
            s = r["summary"]
            names = ["none", "fixed_2s", "oracle_k3", "now_oracle_k3", "patch_r1_fa0.02_k3", "patch_r0.5_fa0.02_k3"]
            rr = {n: (s[n]["ghost_ratio"], s[n]["static_recall_unseen"]) for n in names}
            ks = [k for k in s if k.startswith(f"{arm}_s") and k.endswith("_fpr0.02_k3")]
            rr[f"{arm} k3 (2%)"] = tuple(np.mean([s[k][x] for k in ks]) for x in ("ghost_ratio", "static_recall_unseen"))
            jj = judge(rr)
            gpm = {n: s[n]["ghost_per_mover"] for n in names} | {f"{arm} k3 (2%)": np.mean([s[k]["ghost_per_mover"] for k in ks])}
            res.setdefault("sim_maps", {})[f"{ds}|{seq}"] = {on: {"best_fixed": jj[on]["best_fixed"], "beats": jj[on]["beats"]} for on in jj}
            lines += [f"### {ds} {seq} (GT depth)", "", "| row | ghost ratio / ghosts per mover voxel / unseen | " + " | ".join(jj) + " |",
                      "|---|---|" + "---|" * len(jj)]
            for n in rr:
                lines.append(f"| {n} | {rr[n][0]:.4f} / {gpm[n]:.3f} / {rr[n][1]:.3f} | " + " | ".join("yes" if jj[on]["beats"][n] else "no" for on in jj) + " |")
            lines.append("")

    # M3ED
    m = json.load(open("results/m3ed/map.json"))
    for seq, r in m.items():
        s = r["summary"]
        rr = {n: (v["ghost_ratio"], v["static_recall_unseen"]) for n, v in s.items() if not n.startswith(("cfc_drop_s1", "cfc_drop_s2", "cfc_drop_s3", "cfc_drop_s4"))}
        jj = judge(rr)
        res.setdefault("m3ed", {})[seq] = {on: {"best_fixed": jj[on]["best_fixed"], "beats": jj[on]["beats"]} for on in jj}
        lines += [f"### M3ED {seq}", "", "| row | ghost / unseen | " + " | ".join(jj) + " |", "|---|---|" + "---|" * len(jj)]
        for n in rr:
            lines.append(f"| {n} | {rr[n][0]:.3f} / {rr[n][1]:.3f} | " + " | ".join("yes" if jj[on]["beats"][n] else "no" for on in jj) + " |")
        lines.append("")
    (OUT / "objectives.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "objectives.json").write_text(json.dumps(res, indent=1, default=float))
    print("\n".join(lines))


def tolerance(fa, ob, best):
    if ob[0] <= best:
        return 0.0
    for (a0, o0), (a1, o1) in zip(zip(fa, ob), zip(fa[1:], ob[1:])):
        if o1 <= best:
            return a0 + (a1 - a0) * (o0 - best) / (o0 - o1)
    return np.inf


# ---------------------------------------------------------------- scores + labels
def auc_pairs(s, l):
    """(AUC, n_pos * n_neg) with ties counted half."""
    from scipy.stats import rankdata
    p, n = int(l.sum()), int((~l).sum())
    if p == 0 or n == 0:
        return np.nan, 0
    r = rankdata(s)
    return (r[l].sum() - p * (p + 1) / 2) / (p * n), p * n


def per_window(score, label, window):
    """Per window with both classes: (auc, pairs, n_pos). label bool."""
    out = []
    for w in np.unique(window):
        m = window == w
        a, pr = auc_pairs(score[m], label[m])
        if pr:
            out.append((a, pr, int(label[m].sum())))
    return np.array(out)


def evimo_sets():
    """{dataset: (runs dir, arms pairs, {seq: (label (-1 ignore), window)}, val (label, window), seq names)}"""
    import phase1_now as pn
    import phase1_train_v2 as v2
    from liquidmap.phase1_data_v2 import MOVING_EVAL, cache_file
    old = {v2.short(r): (np.load(cache_file(r, 0.0))["label"].astype(np.int8), np.load(cache_file(r, 0.0))["window"]) for r in MOVING_EVAL}
    now = {v2.short(r): (pn.now_label(r), old[v2.short(r)][1]) for r in MOVING_EVAL}
    vz = np.load(cache_file(v2.VAL, 0.0))
    return {"round2 (phase1_v2, old labels)": (Path("results/phase1_v2/runs"), old, (vz["label"].astype(np.int8), vz["window"]),
                                                ["00", "25", "50", "75", "90"]),
            "phase1_now (now labels)": (Path("results/phase1_now/runs"), now, (pn.now_label(v2.VAL), vz["window"]),
                                        ["00", "25", "50", "75", "90"])}


def sim_sets():
    out = {}
    for ds, env in (("sim", {}), ("sim_v2e", {"LIQUIDSIM_ROOT": "D:/datasets/liquidsim_v2e",
                                               "LIQUIDSIM_CACHE": "D:/datasets/liquidmap_cache/sim_v2e"})):
        code = ("import json,sys,numpy as np;sys.path.insert(0,'scripts');import sim_eval as s;"
                "o={n:(s.now_label(n).tolist(),s.d2.load(n,0.0)['window'].tolist()) for n in s.EVAL+[s.VAL]};"
                "json.dump(o,open(sys.argv[1],'w'))")
        f = Path(f"D:/datasets/liquidmap_cache/audit/labels_{ds}.json")
        if not f.exists():
            import subprocess
            f.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, "-c", code, str(f)], env=os.environ | env | {"PYTHONPATH": "src"}, check=True)
        o = json.load(open(f))
        lab = {n: (np.array(v[0], np.int8), np.array(v[1])) for n, v in o.items()}
        val = lab.pop("val_0")
        out[ds] = (Path(f"results/{ds}/runs"), lab, val, ["00", "50", "90"])
    return out


def load_runs(runs, arm):
    out = {}
    for f in sorted(runs.glob(f"{arm}_s*.npz")):
        if f.stem.endswith("_test"):
            continue
        sd = f.stem.rsplit("_s", 1)[1]
        if not sd.isdigit():
            continue
        r = dict(np.load(f))
        t = runs / f"{arm}_s{sd}_test.npz"
        if t.exists():
            r |= dict(np.load(t))
        out[int(sd)] = r
    return out


def wauc():
    """#12: unweighted within-window AUC (the protocol) vs pair-weighted (every within-window pos/neg pair counts
    once), plus static FPR in mover-free windows vs mixed windows at the val 2% threshold."""
    sets = evimo_sets() | sim_sets()
    res, lines = {}, ["# Item 1 (#12): within-window AUC, unweighted vs pair-weighted, and false alarms in mover-free windows", "",
                      "Drop 0%. FPR at each seed's validation 2%-FPR threshold, split by eval windows with / without a positive. "
                      "Mean ± std over seeds.", "",
                      "| data | arm | seeds | wAUC (protocol) | wAUC pair-weighted | pooled AUC | FPR, mover-free windows | FPR, mixed windows |",
                      "|---|---|---|---|---|---|---|---|"]
    for ds, (runs, lab, val, tags) in sets.items():
        for arm in ("cfc", "gru", "cfc_drop", "gru_drop"):
            rs = load_runs(runs, arm)
            if not rs:
                continue
            vals = []
            for sd, r in rs.items():
                vl = val[0]
                thr = float(np.quantile(r["val_score"][vl == 0], 0.98))
                pw, ss, ll, free_fp, mix_fp = [], [], [], [0, 0], [0, 0]
                for n, (l, w) in lab.items():
                    k = next(kk for kk in r if kk.startswith("score/00/") and kk.split("/")[-1].startswith(n))
                    s = r[k]
                    keep = l != -1
                    s_, l_, w_ = s[keep], l[keep] == 1, w[keep]
                    pw.append(per_window(s_, l_, w_))
                    ss.append(s_); ll.append(l_)
                    haspos = np.isin(w_, np.unique(w_[l_]))
                    neg = ~l_
                    free_fp[0] += int((s_[neg & ~haspos] > thr).sum()); free_fp[1] += int((neg & ~haspos).sum())
                    mix_fp[0] += int((s_[neg & haspos] > thr).sum()); mix_fp[1] += int((neg & haspos).sum())
                P = np.concatenate(pw)
                vals.append([np.mean(P[:, 0]), np.sum(P[:, 0] * P[:, 1]) / P[:, 1].sum(), auc_pairs(np.concatenate(ss), np.concatenate(ll))[0],
                             free_fp[0] / max(free_fp[1], 1), mix_fp[0] / max(mix_fp[1], 1)])
            v = np.array(vals)
            res[f"{ds}|{arm}"] = {"per_seed": v.tolist(), "mean": v.mean(0).tolist()}
            lines.append(f"| {ds} | {arm} | {len(v)} | " + " | ".join(f"{m:.3f} ± {s:.3f}" for m, s in zip(v.mean(0), v.std(0))) + " |")
    lines += ["", "CfC − GRU (mean over seeds):", "", "| data | pair | wAUC (protocol) | wAUC pair-weighted | pooled AUC |", "|---|---|---|---|---|"]
    for ds in sets:
        for a, b in (("cfc", "gru"), ("cfc_drop", "gru_drop")):
            if f"{ds}|{a}" in res and f"{ds}|{b}" in res:
                d = np.subtract(res[f"{ds}|{a}"]["mean"], res[f"{ds}|{b}"]["mean"])
                lines.append(f"| {ds} | {a} − {b} | {d[0]:+.3f} | {d[1]:+.3f} | {d[2]:+.3f} |")
    (OUT / "wauc.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "wauc.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines))


# ---------------------------------------------------------------- item 4: cluster bootstrap of CfC - GRU
def bootstrap(n_boot=4000):
    """Within-window AUC difference (CfC - GRU, seed means) with three resampling schemes:
    seed (the original), window cluster (windows resampled within sequence, seeds fixed), window+seed
    (both), and sequence (sequences resampled, then windows within). Per-window AUCs are precomputed, so a
    resample is a reweighting of window AUCs (exact for the unweighted protocol metric)."""
    rng = np.random.default_rng(0)
    sets = evimo_sets() | sim_sets()
    res, lines = {}, ["# Item 4: bootstrap of the CfC − GRU within-window AUC gap", "",
                      "95% percentile CIs, 4,000 resamples. 'seed' = the original seed bootstrap; 'window' = windows "
                      "resampled within each sequence (seed means fixed); 'window+seed' = both; 'sequence' = eval sequences "
                      "resampled with replacement, windows within them. Bold = CI excludes 0.", "",
                      "| data | pair | drop | diff | seed CI | window CI | window+seed CI | sequence CI |", "|---|---|---|---|---|---|---|---|"]
    for ds, (runs, lab, val, tags) in sets.items():
        for a, b in (("cfc", "gru"), ("cfc_drop", "gru_drop")):
            ra, rb = load_runs(runs, a), load_runs(runs, b)
            if not ra or not rb:
                continue
            for tg in tags:
                # A[s, j]: per-window AUC for seed s, window j (windows concatenated over sequences); seq id per window
                def mat(rs):
                    rows, seqid = [], None
                    for r in rs.values():
                        cols, sid = [], []
                        for si, (n, (l, w)) in enumerate(lab.items()):
                            k = next(kk for kk in r if kk.startswith(f"score/{tg}/") and kk.split("/")[-1].startswith(n))
                            keep = l != -1
                            P = per_window(r[k][keep], l[keep] == 1, w[keep])
                            cols.append(P[:, 0]); sid.append(np.full(len(P), si))
                        rows.append(np.concatenate(cols)); seqid = np.concatenate(sid)
                    return np.array(rows), seqid
                A, sid = mat(ra)
                B, _ = mat(rb)
                diff = A.mean() - B.mean()
                nw = A.shape[1]
                seqs = np.unique(sid)
                idx_by_seq = [np.flatnonzero(sid == s) for s in seqs]
                boots = {"seed": [], "window": [], "window+seed": [], "sequence": []}
                for _ in range(n_boot):
                    wi = np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by_seq])
                    sa, sb = rng.integers(0, len(A), len(A)), rng.integers(0, len(B), len(B))
                    boots["seed"].append(A[sa].mean() - B[sb].mean())
                    boots["window"].append(A[:, wi].mean() - B[:, wi].mean())
                    boots["window+seed"].append(A[sa][:, wi].mean() - B[sb][:, wi].mean())
                    ss = rng.choice(len(seqs), len(seqs))
                    wj = np.concatenate([rng.choice(idx_by_seq[s], len(idx_by_seq[s])) for s in ss])
                    boots["sequence"].append(A[:, wj].mean() - B[:, wj].mean())
                ci = {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in boots.items()}
                res[f"{ds}|{a}-{b}|{tg}"] = {"diff": diff, "ci": ci, "n_windows": nw, "seeds": [len(A), len(B)]}
                fmt = lambda c: (f"**[{c[0]:+.3f}, {c[1]:+.3f}]**" if c[0] > 0 or c[1] < 0 else f"[{c[0]:+.3f}, {c[1]:+.3f}]")  # noqa: E731
                lines.append(f"| {ds} | {a} − {b} | {tg}% | {diff:+.3f} | " + " | ".join(fmt(ci[k]) for k in boots) + " |")
                print(lines[-1], flush=True)
    (OUT / "bootstrap.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "bootstrap.json").write_text(json.dumps(res, indent=1))




def nowpx():
    """#11: 'moving now' threshold at 1/2/4/8 px. Survival of protocol movers and the classifier ranking on saved
    scores (round-2 and phase1_now runs, drop 0, moving-eval)."""
    import phase1_now as pn
    import phase1_train_v2 as v2
    from liquidmap.phase1_data_v2 import MOVING_EVAL, MOVING_TRAIN, cache_file
    TH = [1, 2, 4, 8]
    lab = {}
    for r in MOVING_TRAIN + MOVING_EVAL:
        z = np.load(cache_file(r, 0.0))
        ip = np.nan_to_num(np.load(pn.indep_file(r)), nan=-1)
        lab[v2.short(r)] = (z["label"], ip, z["window"])
    lines = ["# Item 8: 'moving now' threshold 1 / 2 / 4 / 8 px", "", "Survival = share of protocol mover patches kept as movers.", "",
             "| split | " + " | ".join(f"{t} px" for t in TH) + " |", "|---|" + "---|" * len(TH)]
    res = {"survival": {}}
    for split, rels in (("train", MOVING_TRAIN), ("eval", MOVING_EVAL)):
        cells = []
        for t in TH:
            old = sum(int((lab[v2.short(r)][0] == 1).sum()) for r in rels)
            new = sum(int(((lab[v2.short(r)][0] == 1) & (lab[v2.short(r)][1] >= t)).sum()) for r in rels)
            res["survival"][f"{split}|{t}"] = new / old
            cells.append(f"{100 * new / old:.0f}% ({new})")
        lines.append(f"| {split} | " + " | ".join(cells) + " |")
    lines += ["", "Classifier ranking on moving-eval at each threshold (drop 0; mean over seeds): within-window AUC / pooled recall@2% FPR", "",
              "| arm | " + " | ".join(f"{t} px" for t in TH) + " |", "|---|" + "---|" * len(TH)]
    arms = [("r2 cfc", "results/phase1_v2/runs", "cfc"), ("r2 gru", "results/phase1_v2/runs", "gru"),
            ("r2 cfc_drop", "results/phase1_v2/runs", "cfc_drop"), ("r2 gru_drop", "results/phase1_v2/runs", "gru_drop"),
            ("now cfc", "results/phase1_now/runs", "cfc"), ("now gru", "results/phase1_now/runs", "gru"),
            ("now cfc_drop", "results/phase1_now/runs", "cfc_drop"), ("now gru_drop", "results/phase1_now/runs", "gru_drop")]
    ev = [v2.short(r) for r in MOVING_EVAL]
    for an, rd, arm in arms:
        rs = load_runs(Path(rd), arm)
        cells = []
        for t in TH:
            wa, rc = [], []
            for r in rs.values():
                P, S, L = [], [], []
                for n in ev:
                    l0, ip, w = lab[n]
                    l = np.where(l0 == 1, np.where(ip >= t, 1, -1), 0)
                    keep = l != -1
                    s = r[f"score/00/{n}"][keep]
                    P.append(per_window(s, l[keep] == 1, w[keep])); S.append(s); L.append(l[keep] == 1)
                s, l = np.concatenate(S), np.concatenate(L)
                thr = np.quantile(s[~l], 0.98)
                wa.append(np.mean(np.concatenate(P)[:, 0])); rc.append((s[l] > thr).mean())
            res[f"{an}|{t}"] = [float(np.mean(wa)), float(np.mean(rc))]
            cells.append(f"{np.mean(wa):.3f} / {np.mean(rc):.3f}")
        lines.append(f"| {an} | " + " | ".join(cells) + " |")
    lines.append("")
    for t in TH:
        order = sorted([a[0] for a in arms], key=lambda a: -res[f"{a}|{t}"][0])
        lines.append(f"- {t} px, ranking by within-window AUC: " + " > ".join(order))
    (OUT / "nowpx.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "nowpx.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines))




def handcheck(n_show=24):
    """AUDIT bug 12: are top false alarms next to movers (hands/arms are not Vicon-tracked, so they would be
    labelled static)? Top-scoring static patches of the now-trained cfc_drop s0 on moving-eval: distance to the
    nearest GT mover pixel (window-centre mask) vs all static patches, plus a montage of their events."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import distance_transform_edt
    import phase1_now as pn
    import phase1_train_v2 as v2
    from liquidmap.evimo import Sequence
    from liquidmap.phase1_baselines import events, window_bounds
    from liquidmap.phase1_data_v2 import DATA, MOVING_EVAL, cache_file
    r = np.load("results/phase1_now/runs/cfc_drop_s0.npz")
    rows, lines = [], ["# Bug 12 check: top false alarms vs distance to movers", ""]
    for rel in MOVING_EVAL:
        n = v2.short(rel)
        z = np.load(cache_file(rel, 0.0))
        s = r[f"score/00/{n}"]
        lab = pn.now_label(rel)
        seq = Sequence(DATA / rel)
        wb = window_bounds(seq)
        st = np.flatnonzero(z["label"] == 0)
        thr = np.quantile(s[st], 0.98)
        cache = {}
        for i in st:
            w, p = int(z["window"][i]), int(z["patch"][i])
            if w not in cache:
                fi = int(np.argmin(np.abs(seq.frame_ts - wb[w].mean())))
                mm = seq.mover_mask(fi)
                cache[w] = (distance_transform_edt(~mm) if mm.any() else np.full(mm.shape, 1e3), fi)
            dist = cache[w][0][(p // 32) * 20:(p // 32) * 20 + 20, (p % 32) * 20:(p % 32) * 20 + 20].min()
            rows.append((n, w, p, float(s[i]), bool(s[i] > thr), float(dist), rel))
    a = np.array([(x[4], x[5]) for x in rows])
    fa, d = a[:, 0].astype(bool), a[:, 1]
    lines += [f"Static patches: {len(rows)}; flagged at the eval 2% threshold: {fa.sum()}.", "",
              "| distance from patch to nearest GT mover pixel | share of all static patches | share of top-2% false alarms |", "|---|---|---|"]
    for lo, hi in ((0, 1), (1, 20), (20, 60), (60, 1e9)):
        m = (d >= lo) & (d < hi)
        lines.append(f"| {lo}–{'∞' if hi > 1e8 else hi} px | {m.mean():.1%} | {m[fa].mean():.1%} |")
    top = sorted([x for x in rows if x[4]], key=lambda x: -x[3])[:n_show]
    fig, axes = plt.subplots(4, 6, figsize=(15, 10))
    for ax, (n, w, p, sc, _, dist, rel) in zip(axes.ravel(), top):
        seq = Sequence(DATA / rel)
        t0, t1 = window_bounds(seq)[w]
        t, x, y, _ = events(seq, t0, t1)
        cy, cx = (p // 32) * 20 + 10, (p % 32) * 20 + 10
        y0, x0 = max(cy - 50, 0), max(cx - 50, 0)
        img = np.zeros((100, 100))
        m = (x >= x0) & (x < x0 + 100) & (y >= y0) & (y < y0 + 100)
        np.add.at(img, (y[m] - y0, x[m] - x0), 1)
        fi = int(np.argmin(np.abs(seq.frame_ts - 0.5 * (t0 + t1))))
        mm = seq.mover_mask(fi)[y0:y0 + 100, x0:x0 + 100]
        ax.imshow(np.log1p(img), cmap="gray")
        if mm.any():
            ax.contour(mm, levels=[0.5], colors="r", linewidths=0.8)
        ax.add_patch(plt.Rectangle((cx - 10 - x0, cy - 10 - y0), 20, 20, fill=False, ec="y"))
        ax.set_title(f"{n[:12]} w{w} d={dist:.0f}px", fontsize=7)
        ax.axis("off")
    fig.suptitle("Top false-alarm patches (yellow) of now-trained cfc_drop s0 on moving-eval; events over the 50 ms window, red = GT mover mask")
    fig.tight_layout()
    fig.savefig(OUT / "bug12_false_alarms.png", dpi=90)
    (OUT / "bug12.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    {"objectives": objectives, "wauc": wauc, "bootstrap": bootstrap, "nowpx": nowpx, "handcheck": handcheck}[sys.argv[1]]()
