"""Workstream E2: the Phase 1 classifier and the Phase 2 voxel map on synthetic fast-drone event data.

Data: scripts/sim (Isaac Sim render at 500 Hz -> own ESIM-style events), loaded by liquidmap.simdata.
Everything reuses the EVIMO2 pipeline unchanged: phase1_data_v2.build (patch packets + context) through a
monkeypatched loader, moving_now's 2 px 'moving now' rule, phase1_now's training recipe, grid.py's voxel grid
and grid_noisy_oracle's k3 decay.

    PYTHONPATH=src .venv/Scripts/python scripts/sim_eval.py check            # simdata self-check, every sequence
    PYTHONPATH=src .venv/Scripts/python scripts/sim_eval.py build            # patch caches (drop 0/50/90) + now labels
    PYTHONPATH=src .venv/Scripts/python scripts/sim_eval.py zeroshot         # saved EVIMO2 models (phase1_now) on sim
    PYTHONPATH=src .venv/Scripts/python scripts/sim_eval.py train cfc 0 [--drop]
    PYTHONPATH=src .venv/Scripts/python scripts/sim_eval.py report           # sim-trained arms, H1 at speed
    PYTHONPATH=src .venv/Scripts/python scripts/sim_eval.py map              # GT-depth grid: decay modes + classifier k3
    PYTHONPATH=src .venv/Scripts/python scripts/sim_eval.py figure
"""

import functools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "sim"))
import liquidmap.phase1_data_v2 as d2  # noqa: E402
from liquidmap import simdata  # noqa: E402
from liquidmap.moving_now import IGNORE, NOW_PX, now_labels, object_indep_px  # noqa: E402
from liquidmap.phase1_baselines import PATCH, events, undistort_lut, window_bounds  # noqa: E402

# the round-2 data builder, pointed at the sim sequences (module globals read at call time; spawn-safe)
CACHE = Path(os.environ.get("LIQUIDSIM_CACHE", "D:/datasets/liquidmap_cache/sim"))
EVIMO_GLOBALS = (d2.Sequence, d2.DATA, d2.CACHE)
d2.Sequence, d2.DATA, d2.CACHE = simdata.Sequence, simdata.ROOT, CACHE


@functools.lru_cache(1)
def evimo_val():
    """EVIMO2 validation sequence (round-2 cache) with 'moving now' labels, for zero-shot thresholds."""
    import phase1_now as pn
    import phase1_train_v2 as v2
    sim = (d2.Sequence, d2.DATA, d2.CACHE)
    d2.Sequence, d2.DATA, d2.CACHE = EVIMO_GLOBALS
    try:
        return d2.load(v2.VAL, 0.0) | {"label": pn.now_label(v2.VAL)}
    finally:
        d2.Sequence, d2.DATA, d2.CACHE = sim

OUT = Path(os.environ.get("LIQUIDSIM_OUT", "results/sim"))   # v2e run: LIQUIDSIM_ROOT/_CACHE/_OUT
DROPS = (0.0, 0.5, 0.9)
TAGS = [d2.tag(r) for r in DROPS]
TRAIN, VAL, EVAL, SLOW = simdata.SPLITS["train"], simdata.SPLITS["val"][0], simdata.SPLITS["eval"], simdata.SPLITS["slow"]
TEST = EVAL + SLOW
GROUPS = {"fast": EVAL, "slow": SLOW}


# ---------------------------------------------------------------- data
def indep_file(name):
    return CACHE / "indep_px" / f"{name}.npy"


def build_indep(name):
    """Per cache row: median independent motion (px) of the patch's mover events over its 50 ms window.
    Exact per-event object ids (not the window-centre mask, which misses fast movers); object motion from
    moving_now.object_indep_px (GT object + camera poses minus ego-motion), frames nearest t0 / mid / t1."""
    f = indep_file(name)
    if f.exists():
        return name
    z = d2.load(name, 0.0)
    seq = simdata.Sequence(simdata.path(name))
    lut, wb = undistort_lut(seq), window_bounds(seq)
    near = lambda tq: int(np.argmin(np.abs(seq.frame_ts - tq)))  # noqa: E731
    nc = seq.width // PATCH
    out = np.full(len(z["label"]), np.nan)
    for w in np.unique(z["window"][z["label"] == 1]):
        t0, t1 = wb[w]
        t, x, y, _ = events(seq, t0, t1)
        ids = seq.event_ids(t, x, y)
        ip = object_indep_px(seq, near(0.5 * (t0 + t1)), near(t0), near(t1), lut)
        ev = np.array([ip.get(o, (np.nan,))[0] for o in range(ids.max() + 1)])[ids]
        ev[ids == 0] = np.nan
        gid = (y // PATCH) * nc + x // PATCH
        m = np.flatnonzero(z["window"] == w)
        for r in m[z["label"][m] == 1]:
            v = ev[(gid == z["patch"][r]) & (ids > 0)]
            if np.isfinite(v).any():
                out[r] = np.nanmedian(v)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, out)
    return name


def _job(a):
    d2.load(*a)
    return a


def build(names=None, workers=8):
    from multiprocessing import Pool
    names = names or TRAIN + [VAL] + TEST
    jobs = [(n, r) for n in names for r in DROPS]
    jobs = [j for j in jobs if not d2.cache_file(*j).exists()]
    jobs.sort(key=lambda j: -simdata.Sequence(simdata.path(j[0])).t.shape[0])
    with Pool(workers) as pool:
        for j in pool.imap_unordered(_job, jobs):
            print("built", j, flush=True)
        for n in pool.imap_unordered(build_indep, names):
            print("indep", n, flush=True)


def now_label(name):
    return now_labels(d2.load(name, 0.0)["label"], np.load(indep_file(name)))


def stats():
    out = {}
    for n in TRAIN + [VAL] + TEST:
        z = d2.load(n, 0.0)
        s = json.loads((simdata.path(n) / "stats.json").read_text())
        nl = now_label(n)
        out[n] = {"speed_mps": s["camera_speed_mps"], "mev_per_s": s["mev_per_s"], "events_M": s["events"] / 1e6,
                  "mover_event_share": s["mover_event_share"], "windows": int(len(np.unique(z["window"]))),
                  "patches": int(len(z["label"])), "mover_patches": int((z["label"] == 1).sum()),
                  "now_movers": int((nl == 1).sum()), "ignored": int((nl == IGNORE).sum())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_stats.json").write_text(json.dumps(out, indent=1))
    lines = ["| sequence | speed (m/s) | events (M) | Mev/s | mover events | windows | labelled patches | mover patches | moving now | ignored |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in out.items():
        lines.append(f"| {n} | {r['speed_mps']} | {r['events_M']:.1f} | {r['mev_per_s']:.1f} | {r['mover_event_share']:.1%} | {r['windows']} | "
                     f"{r['patches']} | {r['mover_patches']} ({r['mover_patches'] / r['patches']:.1%}) | {r['now_movers']} | {r['ignored']} |")
    (OUT / "data_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def test_data():
    """{tag: {seq: data}} with 'moving now' labels (IGNORE kept) for the test sequences, and keep masks."""
    nl = {n: now_label(n) for n in TEST}
    ev = {tg: {n: d2.load(n, r) | {"label": nl[n]} for n in TEST} for tg, r in zip(TAGS, DROPS)}
    return ev, {n: l != IGNORE for n, l in nl.items()}


# ---------------------------------------------------------------- metrics
def group_metrics(scores, ev, keep, val_score, val_lab, val_win):
    """lowfpr metrics per group (fast / slow) after dropping IGNORE rows. val_* define the deployable threshold."""
    import phase1_lowfpr as lf
    vk = val_lab != IGNORE
    vd = {"label": val_lab[vk], "window": val_win[vk]}
    out = {}
    for g, names in GROUPS.items():
        s = {n: scores[n][keep[n]] for n in names}
        e = {n: {"label": ev[n]["label"][keep[n]], "window": ev[n]["window"][keep[n]]} for n in names}
        out[g] = lf.lowfpr_metrics(s, e, val_score[vk], vd)
    return out


def summarise(per):
    """per: list over seeds of {tag: {group: {metric: v}}} -> mean/std/values."""
    return {tg: {g: {k: {"mean": float(np.mean([p[tg][g][k] for p in per])), "std": float(np.std([p[tg][g][k] for p in per])),
                         "values": [p[tg][g][k] for p in per]} for k in per[0][tg][g]} for g in per[0][tg]} for tg in per[0]}


def load_model(pt, kind):
    import torch
    import phase1_train_v2 as v2
    ck = torch.load(pt, weights_only=False)
    m = v2.MODELS[kind](20)
    m.load_state_dict(ck["state"])
    return m.eval(), ck["stats"]


def score(model, d, stats, dev="cpu", bs=8192):
    import torch
    import phase1_train_v2 as v2
    model.to(dev)
    with torch.no_grad():
        return torch.cat([model(*(t.to(dev) for t in v2.tensors(d, stats, slice(i, i + bs)))).cpu()
                          for i in range(0, len(d["label"]), bs)]).numpy()


def baselines(ev, keep, val):
    """Event count and count relative to the window median (round 2's simple baselines), no training."""
    fns = {"count_plus": lambda d: d["count"].astype(float), "count_rel_median": lambda d: d["ctx"][:, 0].astype(float)}
    return {k: {tg: group_metrics({n: f(d) for n, d in ev[tg].items()}, ev[tg], keep, f(val), val["label"], val["window"]) for tg in TAGS}
            for k, f in fns.items()}


def zeroshot():
    """Saved phase1_now (EVIMO2-trained, 'moving now' labels) checkpoints, scored once on sim. The val threshold is
    the EVIMO2 validation sequence's (a true zero-shot deployment); the ROC-point recalls need no threshold."""
    ev, keep = test_data()
    val_evimo = evimo_val()
    res = {}
    for arm in ("cfc", "gru", "cfc_drop", "gru_drop"):
        per = []
        for sd in range(5):
            model, st = load_model(Path("results/phase1_now/runs") / f"{arm}_s{sd}.pt", arm.split("_")[0])
            r = np.load(Path("results/phase1_now/runs") / f"{arm}_s{sd}.npz")
            vl = val_evimo["label"].copy()
            per.append({tg: group_metrics({n: score(model, d, st) for n, d in ev[tg].items()}, ev[tg], keep,
                                          r["val_score"], vl, val_evimo["window"]) for tg in TAGS})
            print("zeroshot", arm, sd, {g: round(per[-1]["00"][g]["within_window_auc"], 3) for g in GROUPS}, flush=True)
        res[arm] = summarise(per)
    val = d2.load(VAL, 0.0) | {"label": now_label(VAL)}
    res |= baselines(ev, keep, val)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "zeroshot_metrics.json").write_text(json.dumps(res, indent=1))
    lines = table(res, list(res), "Zero-shot: EVIMO2-trained models (results/phase1_now/runs) on sim, 'moving now' labels")
    (OUT / "zeroshot_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


COLS = [("within_window_auc", "within-window AUC"), ("roc_pooled_2", "recall@2% pooled"), ("roc_window_2", "recall@2% window"),
        ("roc_pooled_5", "recall@5% pooled"), ("val_pooled_2", "recall at val 2% thr"), ("val_pooled_2_fpr", "realised FPR")]


def fmt(v):
    return f"{v['mean']:.3f} ± {v['std']:.3f}" if "std" in v and v["std"] > 0 else f"{v['mean'] if isinstance(v, dict) else v:.3f}"


def table(res, order, title):
    lines = []
    for tg in TAGS:
        lines += [f"**{title}, drop {tg}%**", "", "| method | speed | " + " | ".join(h for _, h in COLS) + " |", "|---|---|" + "---|" * len(COLS)]
        for a in order:
            for g in GROUPS:
                r = res[a][tg][g]
                lines.append(f"| {a} | {g} | " + " | ".join(fmt(r[k]) if isinstance(r[k], dict) else f"{r[k]:.3f}" for k, _ in COLS) + " |")
        lines.append("")
    return lines


# ---------------------------------------------------------------- training (phase1_now recipe on sim)
def at_random_rates(name, seed):
    """Drop-trained arms: each sample at one rate drawn from DROPS (0/50/90 here; EVIMO2 used 0/25/50/75/90)."""
    d = d2.load(name, 0.0)
    which = np.random.default_rng([seed, len(d["label"])]).integers(0, len(DROPS), len(d["label"]))
    for i, rate in enumerate(DROPS[1:], 1):
        e = d2.load(name, rate)
        assert (e["label"] == d["label"]).all() and (e["window"] == d["window"]).all()
        for k in ("x", "n", "count", "ctx"):
            d[k][which == i] = e[k][which == i]
    return d


def train(kind, seed, drop):
    import torch
    import phase1_now as pn
    import phase1_train_v2 as v2
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    arm = kind + ("_drop" if drop else "")
    parts = [at_random_rates(n, seed) if drop else d2.load(n, 0.0) for n in TRAIN]
    tr = {k: np.concatenate([p[k] for p in parts]) for k in ("x", "n", "count", "ctx")}
    tr["label"] = np.concatenate([now_label(n) for n in TRAIN])
    tr["seq"] = np.concatenate([np.full(len(p["label"]), i) for i, p in enumerate(parts)])
    tr = {k: v[tr["label"] != IGNORE] for k, v in tr.items()}
    val = d2.load(VAL, 0.0) | {"label": now_label(VAL)}
    vk = val["label"] != IGNORE
    stats_ = v2.norm_stats(tr)
    cell = tr["seq"] * 2 + tr["label"]
    p_samp = 1.0 / np.bincount(cell)[cell]
    p_samp /= p_samp.sum()
    y = torch.from_numpy(tr["label"].astype(np.float32))
    model = v2.MODELS[kind](tr["x"].shape[-1] + tr["ctx"].shape[-1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=pn.RECIPE["lr"])
    lossf = torch.nn.BCEWithLogitsLoss()
    best, best_state, bad, log, t0 = -1, None, 0, [], time.time()
    for epoch in range(pn.RECIPE["epochs"]):
        model.train()
        tot = 0.0
        for _ in range(pn.RECIPE["steps"]):
            idx = rng.choice(len(y), v2.BATCH, p=p_samp)
            loss = lossf(model(*(t.to(dev) for t in v2.tensors(tr, stats_, idx))), y[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        vs = score(model, val, stats_, dev)
        wa = v2.window_auc(vs[vk], val["label"][vk], val["window"][vk])
        log.append({"epoch": epoch, "loss": tot / pn.RECIPE["steps"], "val_wauc": wa, "s": time.time() - t0})
        print(arm, seed, log[-1], flush=True)
        if wa > best:
            best, bad, best_state = wa, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= pn.RECIPE["patience"]:
                break
    model.load_state_dict(best_state)
    out = {"val_wauc": best, "params": v2.n_params(model), "log": json.dumps(log), "train_s": time.time() - t0,
           "val_score": score(model, val, stats_, dev), "config": json.dumps(pn.RECIPE | {"balance": True, "drops": DROPS})}
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "runs" / f"{arm}_s{seed}.npz", **out)
    torch.save({"state": {k: v.cpu() for k, v in best_state.items()}, "stats": stats_}, OUT / "runs" / f"{arm}_s{seed}.pt")
    print("done", arm, seed, "val_wauc", best, "s", time.time() - t0, flush=True)


ARMS = ["cfc", "gru", "cfc_drop", "gru_drop"]


def score_test():
    """Frozen checkpoints scored once on the test sequences (eval x2 + slow), every drop rate -> runs/<run>_test.npz.
    Separate from train() so training could start before the test caches existed."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = {(n, tg): d2.load(n, r) for n in TEST for tg, r in zip(TAGS, DROPS)}
    for pt in sorted((OUT / "runs").glob("*.pt")):
        f = pt.with_name(pt.stem + "_test.npz")
        if f.exists():
            continue
        model, st = load_model(pt, pt.stem.split("_")[0])
        np.savez(f, **{f"score/{tg}/{n}": score(model, d, st, dev) for (n, tg), d in data.items()})
        print("scored", pt.stem, flush=True)


def report():
    import phase1_now as pn
    ev, keep = test_data()
    val = d2.load(VAL, 0.0) | {"label": now_label(VAL)}
    res, info = {}, {}
    for arm in ARMS:
        rs = [dict(np.load(f)) | dict(np.load(f.with_name(f.stem + "_test.npz")))
              for f in sorted((OUT / "runs").glob(f"{arm}_s?.npz"))]
        if not rs:
            continue
        per = [{tg: group_metrics({n: r[f"score/{tg}/{n}"] for n in TEST}, ev[tg], keep, r["val_score"], val["label"], val["window"])
                for tg in TAGS} for r in rs]
        res[arm] = summarise(per)
        info[arm] = {"seeds": len(rs), "params": int(rs[0]["params"]), "val_wauc": [float(r["val_wauc"]) for r in rs],
                     "train_s": [float(r["train_s"]) for r in rs], "best_epoch": [int(np.argmax([e["val_wauc"] for e in json.loads(str(r["log"]))])) for r in rs]}
    res |= baselines(ev, keep, val)
    rng = np.random.default_rng(0)
    tests = {}
    for a, b in (("cfc", "gru"), ("cfc_drop", "gru_drop")):
        if a in res and b in res:
            for key in ("within_window_auc", "roc_pooled_2", "roc_window_2"):
                for tg in TAGS:
                    for g in GROUPS:
                        tests[f"{a}-{b}|{key}|{tg}|{g}"] = pn.welch(res[a][tg][g][key]["values"], res[b][tg][g][key]["values"], rng)
    (OUT / "trained_metrics.json").write_text(json.dumps({"methods": res, "info": info, "tests": tests}, indent=1))
    lines = table(res, [a for a in ARMS if a in res] + ["count_plus", "count_rel_median"], "Sim-trained (sim train x3, early stop on sim val), 'moving now' labels")
    lines += ["**CfC − GRU (Welch t, seed-bootstrap 95% CI, n = 5 vs 5)**", "", "| pair | metric | drop | speed | diff | p | 95% CI |", "|---|---|---|---|---|---|---|"]
    for k, r in tests.items():
        pair, key, tg, g = k.split("|")
        lines.append(f"| {pair} | {key} | {tg}% | {g} | {r['diff']:+.3f} | {r['p']:.3f} | [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] |")
    lines += ["", "Per arm: params, val within-window AUC per seed, best epoch per seed: " + "; ".join(
        f"{a} {i['params']} / " + ", ".join(f"{v:.3f}" for v in i["val_wauc"]) + f" / {i['best_epoch']}" for a, i in info.items())]
    (OUT / "trained_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------- map (GT depth + poses, A1 grid, A6 k3)
VOXEL, STRIDE, FRAME_STEP, EVAL_EVERY, MAX_DEPTH = 0.1, 4, 3, 2, 20.0
FIXED_HL, VAL_FPR = 2.0, 0.02
FA_SWEEP = (0.01, 0.05, 0.1, 0.25)               # pixel false alarms on top of perfect recall
PATCH_SWEEP = ((1.0, 0.02), (1.0, 0.05), (1.0, 0.1), (0.5, 0.02), (0.5, 0.05), (0.25, 0.02))   # (patch recall, patch FPR)


def patch_flags(name, arm, seeds, fprs=(VAL_FPR,)):
    """{(arm, seed, fpr): {window: bool [24, 32]}} from saved run scores at drop 0; threshold = fpr static-patch
    false alarms on the run's validation scores (sim val for sim-trained arms, EVIMO2 val for zero-shot)."""
    z = d2.load(name, 0.0)
    out = {}
    for sd in seeds:
        if arm.startswith("zs_"):
            a = arm[3:]
            model, st = load_model(Path("results/phase1_now/runs") / f"{a}_s{sd}.pt", a.split("_")[0])
            sc = score(model, z, st)
            vs = np.load(Path("results/phase1_now/runs") / f"{a}_s{sd}.npz")["val_score"]
            vl = evimo_val()["label"]
        else:
            r = dict(np.load(OUT / "runs" / f"{arm}_s{sd}.npz")) | dict(np.load(OUT / "runs" / f"{arm}_s{sd}_test.npz"))
            sc, vs, vl = r[f"score/00/{name}"], r["val_score"], now_label(VAL)
        for f in fprs:
            thr = float(np.quantile(vs[vl == 0], 1 - f))
            per = {}
            for w in np.unique(z["window"]):
                m = z["window"] == w
                a_ = np.zeros(24 * 32, bool)
                a_[z["patch"][m]] = sc[m] > thr
                per[int(w)] = a_.reshape(24, 32)
            out[(arm, sd, f)] = per
    return out


def run_map(name, flags, seed=0):
    import grid_noisy_oracle as gn
    from liquidmap.grid import VoxelGrid, frame_voxels, metrics, neighbours, pixel_rays
    seq = simdata.Sequence(simdata.path(name))
    rays, u, v = pixel_rays(seq.K, None, seq.width, seq.height, STRIDE)
    full = pixel_rays(seq.K, None, seq.width, seq.height, 1)
    import scene as S   # arena bounds
    lo, hi = np.array([-S.W / 2 - 0.5, -S.H / 2 - 0.5, -0.3]), np.array([S.W / 2 + 0.5, S.H / 2 + 0.5, S.WALL_H + 0.5])
    lut = undistort_lut(seq)
    t_first = float(window_bounds(seq)[0, 0])
    grids = {"none": VoxelGrid(lo, hi, VOXEL), f"fixed_{FIXED_HL:g}s": VoxelGrid(lo, hi, VOXEL, half_life=FIXED_HL),
             "oracle": VoxelGrid(lo, hi, VOXEL, mover_half_life=gn.MOVER_HL)}
    noisy = {"oracle_k3": "gt", "now_oracle_k3": "now"} | {f"oracle_k3_fa{a:g}": ("fa", a) for a in FA_SWEEP} \
        | {f"patch_r{r:g}_fa{a:g}_k3": ("patch", r, a) for r, a in PATCH_SWEEP} | {f"{k[0]}_s{k[1]}_fpr{k[2]:g}_k3": k for k in flags}
    ngrids = {k: gn.NoisyOracleGrid(lo, hi, VOXEL, k=3) for k in noisy}
    g0 = grids["none"]
    series = {k: [] for k in list(grids) + list(ngrids)}
    conf = {k: np.zeros(4) for k in flags}
    rng = np.random.default_rng(seed)
    near = lambda tq: int(np.argmin(np.abs(seq.frame_ts - tq)))  # noqa: E731
    keep_final, pdraw = None, (None, None)
    for k, i in enumerate(range(0, len(seq.frames), FRAME_STEP)):
        depth = seq.depth_m(i)
        depth[depth > MAX_DEPTH] = 0
        m = seq.mask(i)
        mover = m > 0
        T = seq.frames[i].T_wc
        ts = seq.frame_ts[i]
        fv = frame_voxels(g0, depth, mover, T, rays, u, v, full_rays=full)
        h, inv, sel = gn.lattice_hits(g0, depth, T, rays, u, v)
        assert np.array_equal(h, fv["hit"])
        is_eval = k % EVAL_EVERY == 0
        cur = neighbours(g0, fv["cur_mover"]) if is_eval else None
        for n, g in grids.items():
            g.integrate(ts, fv)
            if is_eval:
                series[n].append(metrics(g, fv, ts, cur) | {"cur": len(cur)})
        w = int((ts - t_first) // 0.05) - 1   # causal: last full 50 ms window before the frame
        ip = object_indep_px(seq, i, near(ts - 0.025), near(ts + 0.025), lut)
        labs = {"gt": mover, "now": mover & np.isin(m, [o for o, (vv, _) in ip.items() if vv >= NOW_PX])}
        valid = depth[v, u] > 0
        vd = depth > 0
        nvalid = vd.reshape(24, PATCH, 32, PATCH).sum((1, 3))
        plab = ((mover & vd).reshape(24, PATCH, 32, PATCH).sum((1, 3)) >= 0.5 * nvalid) & (nvalid > 0)   # A6's patch rule
        if pdraw[0] != w:   # one draw per 50 ms window, like a classifier's output
            pdraw = (w, rng.random((24, 32)))
        for key, src in noisy.items():
            if src in ("gt", "now"):
                lat = labs[src][v, u]
            elif src[0] == "fa":
                lat = mover[v, u] | (rng.random(len(u)) < src[1])
            elif src[0] == "patch":
                pm = np.where(plab, pdraw[1] < src[1], pdraw[1] < src[2])
                lat = np.kron(pm, np.ones((PATCH, PATCH), bool))[v, u]
            else:
                pm = flags[src].get(w, np.zeros((24, 32), bool))
                lat = np.kron(pm, np.ones((PATCH, PATCH), bool))[v, u]
                gl = mover[v, u]
                conf[src] += [(lat & gl & valid).sum(), (lat & ~gl & valid).sum(), (gl & valid).sum(), (~gl & valid).sum()]
            ngrids[key].integrate(ts, fv, gn.hit_flags(len(h), inv, sel, lat))
            if is_eval:
                series[key].append(metrics(ngrids[key], fv, ts, cur) | {"cur": len(cur)})
        keep_final = (fv, cur if cur is not None else neighbours(g0, fv["cur_mover"]))
    summ = {n: {mm: float(np.nanmean([s[mm] for s in ss])) for mm in ("ghost_ratio", "ghost", "cur", "static_recall_unseen", "static_recall", "occupied")}
            for n, ss in series.items()}
    for n in summ:
        summ[n]["objective"] = summ[n]["static_recall_unseen"] - summ[n]["ghost_ratio"]
        # the arena is large and the movers small, so ghost_ratio (over all occupied voxels) is small by construction;
        # ghosts per current mover voxel compares better across scenes
        summ[n]["ghost_per_mover"] = summ[n]["ghost"] / max(summ[n]["cur"], 1)
    pix = {f"{k[0]}_s{k[1]}_fpr{k[2]:g}_k3": {"pixel_tpr": c[0] / max(c[2], 1), "pixel_fpr": c[1] / max(c[3], 1)} for k, c in conf.items()}
    P = np.array([f.T_wc[:3, 3] for f in seq.frames])
    info = {"travel_m": float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()), "frames": len(range(0, len(seq.frames), FRAME_STEP)),
            "grid_shape": list(g0.shape)}
    final = {"grids": {n: grids[n] for n in grids} | ngrids, "cur": keep_final[1], "traj": P}
    return summ, pix, info, final


def best_arm():
    """Sim-trained arm with the best mean sim-validation within-window AUC (picked on validation only)."""
    info = json.loads((OUT / "trained_metrics.json").read_text())["info"]
    return max(info, key=lambda a: np.mean(info[a]["val_wauc"]))


def main_map(names):
    """One process per sequence is fine: each writes map_<name>.json; `maptable` merges them."""
    import pickle
    arm = best_arm()
    print("map classifier:", arm, flush=True)
    for name in names:
        tic = time.time()
        flags = patch_flags(name, arm, range(5), (0.02, 0.05)) | patch_flags(name, "zs_cfc_drop", range(5))
        summ, pix, info, final = run_map(name, flags)
        if name == EVAL[0]:   # only the figure's grids (all 31 would be ~3.7 GB)
            final["grids"] = {k: final["grids"][k] for k in FIG_GRIDS(arm)}
            with open(CACHE / f"final_{name}.pkl", "wb") as fh:
                pickle.dump({"final": final}, fh)
        (OUT / f"map_{name}.json").write_text(json.dumps({"summary": summ, "classifier_pixels": pix, "info": info}, indent=1))
        print(name, f"{time.time() - tic:.0f}s", {k: round(v["ghost_per_mover"], 3) for k, v in summ.items() if "_s" not in k}, flush=True)


def FIG_GRIDS(arm):
    return ["none", "oracle_k3", f"{arm}_s0_fpr0.02_k3", f"fixed_{FIXED_HL:g}s"]


def merge_map():
    arm = best_arm()
    res = {n: json.loads((OUT / f"map_{n}.json").read_text()) for n in EVAL + SLOW}
    (OUT / "map_metrics.json").write_text(json.dumps({"arm": arm, "voxel_m": VOXEL, "frame_step": FRAME_STEP, "results": res}, indent=1))
    map_table(res, arm)


def map_table(res, arm):
    rows = ["none", f"fixed_{FIXED_HL:g}s", "oracle", "oracle_k3", "now_oracle_k3"] + [f"oracle_k3_fa{a:g}" for a in FA_SWEEP] \
        + [f"patch_r{r:g}_fa{a:g}_k3" for r, a in PATCH_SWEEP]
    cls = [(f"{arm}", 0.02), (f"{arm}", 0.05), ("zs_cfc_drop", 0.02)]
    lines = ["| decay | " + " | ".join(f"{n}: ghost ratio / ghosts per mover voxel / unseen static recall" for n in res) + " |", "|---|" + "---|" * len(res)]
    for r in rows:
        lines.append(f"| {r} | " + " | ".join("{ghost_ratio:.4f} / {ghost_per_mover:.3f} / {static_recall_unseen:.3f}".format(**res[n]["summary"][r]) for n in res) + " |")
    for a, f in cls:
        cells = []
        for n in res:
            ks = [k for k in res[n]["summary"] if k.startswith(f"{a}_s") and k.endswith(f"_fpr{f:g}_k3")]
            g = [res[n]["summary"][k]["ghost_ratio"] for k in ks]
            gm = [res[n]["summary"][k]["ghost_per_mover"] for k in ks]
            rc = [res[n]["summary"][k]["static_recall_unseen"] for k in ks]
            tp = [res[n]["classifier_pixels"][k]["pixel_tpr"] for k in ks]
            fp = [res[n]["classifier_pixels"][k]["pixel_fpr"] for k in ks]
            cells.append(f"{np.mean(g):.4f} / {np.mean(gm):.3f} ± {np.std(gm):.3f} / {np.mean(rc):.3f} (pixel TPR {np.mean(tp):.2f}, FPR {np.mean(fp):.3f})")
        lines.append(f"| {a} k3, {f:.0%} val FPR thr | " + " | ".join(cells) + " |")
    (OUT / "map_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------- figure
def figure(name=None):
    import pickle
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    name = name or EVAL[0]
    seq = simdata.Sequence(simdata.path(name))
    gz = np.load(simdata.path(name) / "dataset_gray.npz")
    fi = max(range(0, len(seq.frames), 10), key=lambda i: int((seq.mask(i) > 0).sum()))   # frame with the most mover pixels
    ts = seq.frame_ts[fi]
    t, x, y, p = events(seq, ts - 0.01, ts)
    ev = np.zeros((480, 640, 3))
    ev[y[p > 0], x[p > 0], 0] = 1
    ev[y[p < 0], x[p < 0], 2] = 1
    fin = pickle.load(open(CACHE / f"final_{name}.pkl", "rb"))["final"]
    fig = plt.figure(figsize=(16, 8.5))
    for k, (img, title) in enumerate([(gz[f"gray_{fi:010d}"], f"render (grey), t = {ts:.2f} s"), (ev, "events, last 10 ms (red ON, blue OFF)"),
                                      (seq.mask(fi), "exact mover mask (instance ids)"), (seq.depth_m(fi), "GT depth (m)")]):
        ax = fig.add_subplot(2, 4, k + 1)
        ax.imshow(img, cmap="gray" if k == 0 else "viridis" if k > 1 else None)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    arm = json.loads((OUT / "map_metrics.json").read_text())["arm"]
    panels = [("none", "no decay"), ("oracle_k3", "oracle k3"), (f"{arm}_s0_fpr0.02_k3", f"sim-trained {arm} k3 (seed 0)"), ("fixed_2s", "fixed 2 s")]
    cur = np.zeros(len(fin["grids"]["none"].L), bool)
    cur[fin["cur"]] = True
    for k, (key, title) in enumerate(panels):
        g = fin["grids"][key]
        occ = np.flatnonzero(g.occupied())
        xyz = g.centers(occ)
        ghost = g.mover[occ] & ~cur[occ]
        sl = (xyz[:, 2] > 0.3) & (xyz[:, 2] < 2.5)   # horizontal slab: walls, boxes, movers; no floor
        ax = fig.add_subplot(2, 4, 5 + k)
        o = np.argsort(ghost[sl])
        ax.scatter(xyz[sl][o, 0], xyz[sl][o, 1], s=0.5, c=np.where(ghost[sl][o, None], [[0.85, 0.1, 0.1]], [[0.5, 0.5, 0.5]]))
        ax.plot(fin["traj"][:, 0], fin["traj"][:, 1], "k-", lw=0.8)
        ax.set_aspect("equal")
        ax.set_title(f"{title}: {int(ghost.sum())} ghost / {len(occ)} occupied", fontsize=9)
        ax.tick_params(labelsize=6)
    fig.suptitle(f"{name}: top row one frame; bottom row final GT-depth map, "
                 "top-down slab z 0.3-2.5 m (red = ghost voxels left by movers, black = camera path)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "figure.png", dpi=100)
    print("wrote", OUT / "figure.png")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check":
        for n in TRAIN + [VAL] + TEST:
            simdata.self_check(n)
    elif mode == "build":
        build(sys.argv[2:], workers=len(sys.argv[2:]) * 3 if sys.argv[2:] else 8)
    elif mode == "stats":
        stats()
    elif mode == "zeroshot":
        zeroshot()
    elif mode == "train":
        train(sys.argv[2], int(sys.argv[3]), "--drop" in sys.argv)
    elif mode == "score":
        score_test()
    elif mode == "report":
        report()
    elif mode == "map":
        main_map(sys.argv[2:] or EVAL + SLOW)
    elif mode == "maptable":
        merge_map()
    elif mode == "figure":
        figure()
