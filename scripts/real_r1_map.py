"""R1 map stage: audit A's EVIMO2 map (A1 geometry, 3 cm voxels, 30 Hz, moving-now ghosts, unseen static recall over
3 s) on a compact voxel set, with the per-pixel net's flags as a label source. `selfcheck` reproduces audit A's saved
eval numbers (none, fixed 2 s, conflict2, now-oracle with the k3/hl 0.25 rule). Called through scripts/real_r1.py.
"""

import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import audit_b as ab  # noqa: E402
import pixel_eval as pe  # noqa: E402
import real_r1 as r1  # noqa: E402
from liquidmap import pixelnet as pn  # noqa: E402

R, RC = r1.R, r1.RC
L_OCC, KWIN = 0.4, 0.25
C2 = (10, 0.5)                                      # audit A's EVIMO2-train conflict2 pick: n 10, park 0.5 s (k1, hl 0.02)
THRS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5)
THRS_OR = THRS + (0.7,)
KH = [(k, hl) for k in (1, 2, 3) for hl in (0.02, 0.25)]
AB_KEYS = {"net": "net_t0.02_k2_hl0.02", "or": "or_t0.7_k1_hl0.02"}     # audit B's frozen sim picks
BUDGET = 2.0


# ---------------------------------------------------------------- geometry + GT state (once per sequence, cached)
def geom(name):
    """audit_a.run's per-frame geometry and shared GT state, recorded on the compact set of voxels the sequence ever
    hits or carves. Per frame: hit/free ids, lattice->hit map, conflict2 flags, now-oracle lattice labels; per eval frame
    (every 3rd): the voxel sets behind ghost, ghost_moved, static_recall and static_recall_unseen."""
    f = RC / "geom" / f"{name}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    import audit_a as aa
    from grid_noisy_oracle import lattice_hits
    from liquidmap.grid import frame_voxels, neighbours, pixel_rays
    from liquidmap.moving_now import NOW_PX, object_indep_px
    from liquidmap.phase1_baselines import undistort_lut
    seq, lo, hi, it, voxel = aa.evimo_source(r1.PATHS[name])
    g0 = aa.Geom(lo, hi, voxel)
    sh = aa.Shared(g0.n)
    rays, u, v = pixel_rays(seq.K, seq.D, seq.width, seq.height, 4)
    assert np.array_equal((u, v), pe.lattice())
    full = pixel_rays(seq.K, seq.D, seq.width, seq.height, 1)
    lut = undistort_lut(seq)
    movers = seq.movers
    near = lambda tq: int(np.argmin(np.abs(seq.frame_ts - tq)))  # noqa: E731
    frames = []
    for k, (i, t, depth, ids) in enumerate(it()):
        mover = np.isin(ids, list(movers)) if movers else np.zeros(ids.shape, bool)
        T = seq.frames[i].T_wc
        fv = frame_voxels(g0, depth, mover, T, rays, u, v, full_rays=full)
        hi_, inv, sel = lattice_hits(g0, depth, T, rays, u, v)
        assert np.array_equal(hi_, fv["hit"])
        h = fv["hit"]
        nh = len(h)
        now_ids = set()
        ts = seq.frame_ts[i]
        try:
            ip = object_indep_px(seq, i, near(ts - 0.025), near(ts + 0.025), lut)
            now_ids = {o for o, (vv, _) in ip.items() if vv >= NOW_PX}
        except KeyError:
            pass
        dyn = sh.dyn.setdefault(C2[0], np.full(len(sh.n_fsh), -np.inf, np.float32))    # Labels.hit("conflict2")
        dyn[h[sh.n_fsh[h] >= C2[0]]] = t
        fr = {"t": t, "ts": float(seq.frames[i].ts), "hit": h, "free": fv["free"], "inv": inv.astype(np.int32), "sel": sel.astype(np.int32),
              "c2": t - dyn[h] <= C2[1], "now": (mover & np.isin(ids, list(now_ids)))[v, u], "ev": None}
        sh.mover[h] = fv["hit_mover"]                                      # shared GT state, as audit_a.run
        sh.last_static_hit[h[~fv["hit_mover"]]] = t
        sh.last_free[fv["free"]] = t
        sh.n_free[fv["free"]] += 1
        sh.n_fsh[h] = 0
        sh.n_fsh[fv["free"]] += 1
        mh = h[fv["hit_mover"]]
        if len(mh):
            oid = np.zeros(nh, np.int32)
            lid = ids[v, u][sel]
            okm = np.isin(lid, list(movers))
            np.maximum.at(oid, inv[okm], lid[okm])
            oh = oid[fv["hit_mover"]]
            sh.obj[mh] = oh
            cw = g0.centers(mh)
            for o in np.unique(oh):
                Two = aa.T_wo(seq, i, o)
                m = oh == o
                if Two is None:
                    sh.obj[mh[m]] = -1
                    continue
                Ti = np.linalg.inv(Two)
                sh.p_obj[mh[m]] = cw[m] @ Ti[:3, :3].T + Ti[:3, 3]
        frames.append(fr)
        if k % 3:
            continue
        cur = neighbours(g0, fv["cur_mover"], 1)
        mv_idx = np.flatnonzero(sh.mover)
        moved = np.zeros(g0.n, bool)
        if len(mv_idx):
            oo = sh.obj[mv_idx]
            mvd = np.ones(len(mv_idx), bool)
            cw = g0.centers(mv_idx)
            for o in np.unique(oo):
                m = oo == o
                Two = aa.T_wo(seq, i, o) if o > 0 else None
                if Two is None:
                    continue
                p = sh.p_obj[mv_idx[m]] @ Two[:3, :3].T + Two[:3, 3]
                mvd[m] = np.linalg.norm(p - cw[m], axis=1) > aa.MOVED_VOX * voxel
            moved[mv_idx] = mvd
        cm = np.zeros(g0.n, bool)
        cm[cur] = True
        hit_now = np.zeros(g0.n, bool)
        hit_now[h] = True
        recent = sh.last_static_hit >= t - 3.0
        ghost = np.flatnonzero(sh.mover & ~cm)
        fr["ev"] = {"ghost": ghost, "ghost_moved": ghost[moved[ghost]], "recent": np.flatnonzero(recent),
                    "mem": np.flatnonzero(recent & ~hit_now), "cur": len(cur)}
    ids = np.unique(np.concatenate([np.concatenate([fr["hit"], fr["free"]]) for fr in frames]))
    loc = lambda a: np.searchsorted(ids, a).astype(np.int32)  # noqa: E731
    for fr in frames:
        fr["hit"], fr["free"] = loc(fr["hit"]), loc(fr["free"])
        if fr["ev"]:
            for kk in ("ghost", "ghost_moved", "recent", "mem"):
                assert np.isin(fr["ev"][kk], ids).all()
                fr["ev"][kk] = loc(fr["ev"][kk])
    out = {"frames": frames, "n": len(ids)}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out, protocol=4))
    print("geom", name, len(frames), "frames", len(ids), "voxels", flush=True)
    return out


def geom_all(*names):
    for n in names or (r1.MOVING + r1.STATIC + r1.EVALN):
        geom(n)


# ---------------------------------------------------------------- net scores per map frame
def frame_scores(run, name, ts):
    """[n_frames, n_lattice] uint8: max score over the windows ending in the last 30 ms before the frame (else the
    latest), at lattice points with an event within 1 half-res px (audit_b.frame_scores on R1's caches)."""
    c = r1.cached(r1.cdir(name))
    u, v = pe.lattice()
    ev = (np.asarray(c.X[:, 0]) > 0) | (np.asarray(c.X[:, 1]) > 0)
    near = ev.copy()
    near[:, 1:] |= ev[:, :-1]
    near[:, :-1] |= ev[:, 1:]
    ev = near.copy()
    near[:, :, 1:] |= ev[:, :, :-1]
    near[:, :, :-1] |= ev[:, :, 1:]
    P = np.load(RC / "preds" / run / f"{name}.npy", mmap_mode="r")
    S = np.asarray(P)[:, v // 2, u // 2] * near[:, v // 2, u // 2]
    out = np.zeros((len(ts), len(u)), np.uint8)
    for j, (uni, _) in enumerate(pe.window_index(c.t1, ts)):
        if len(uni):
            out[j] = S[uni].max(0)
    return out


# ---------------------------------------------------------------- engine
def hit_flags(nh, inv, sel, lab):
    hm = np.zeros(nh, bool)
    hm[inv[lab[sel]]] = True
    return hm


def map_run(name, specs, scores=None):
    """specs {key: spec}: ("plain", half_life or None) | ("k", k, hl, src), src ("net", run, lvl) | ("or", run, lvl) |
    ("c2",) | ("now",). audit_a.Grid semantics (A1 log-odds defaults, kwin 0.25). Returns audit_a.run's per-grid means."""
    G = geom(name)
    n = G["n"]
    st = {}
    for k, sp in specs.items():
        st[k] = {"L": np.zeros(n, np.float32)}
        if sp[0] == "k":
            st[k] |= {"pred": np.zeros(n, bool), "mcount": np.zeros(n, np.int16), "last": np.full(n, -np.inf, np.float32)}
    rows = {k: [] for k in specs}
    t_prev = None
    for j, fr in enumerate(G["frames"]):
        t, h, free, inv, sel = fr["t"], fr["hit"], fr["free"], fr["inv"], fr["sel"]
        nh = len(h)
        dt = 0.0 if t_prev is None else t - t_prev
        t_prev = t
        memo = {}

        def flags(src):
            if src not in memo:
                if src[0] == "c2":
                    memo[src] = fr["c2"]
                elif src[0] == "now":
                    memo[src] = hit_flags(nh, inv, sel, fr["now"])
                elif src[0] == "net":
                    memo[src] = hit_flags(nh, inv, sel, scores[src[1]][j] >= src[2])
                else:
                    memo[src] = flags(("net", src[1], src[2])) | fr["c2"]
            return memo[src]
        for k, sp in specs.items():
            s = st[k]
            L = s["L"]
            if dt > 0:
                if sp[0] == "plain" and sp[1] is not None:
                    L *= np.float32(0.5 ** (dt / sp[1]))
                elif sp[0] == "k":
                    idx = np.flatnonzero(s["pred"] & (s["mcount"] >= sp[1]))
                    L[idx] *= np.float32(0.5) ** np.float32(dt / sp[2])
            L[free] = np.maximum(L[free] - 0.4, -2.0)
            L[h] = np.minimum(L[h] + 0.85, 3.5)
            if sp[0] == "k":
                fl = flags(sp[3])
                s["pred"][h] = fl
                mh = h[fl]
                s["mcount"][mh] = np.where(t - s["last"][mh] <= KWIN, s["mcount"][mh] + 1, 1)
                s["last"][mh] = t
                s["mcount"][h[~fl]] = 0
        e = fr["ev"]
        if e is None:
            continue
        for k in specs:
            occ = st[k]["L"] > L_OCC
            no = int(occ.sum())
            gh, gm = int(occ[e["ghost"]].sum()), int(occ[e["ghost_moved"]].sum())
            rows[k].append({"occupied": no, "ghost": gh, "ghost_moved": gm, "cur": e["cur"],
                            "static_recall": float(occ[e["recent"]].mean()) if len(e["recent"]) else np.nan,
                            "static_recall_unseen": float(occ[e["mem"]].mean()) if len(e["mem"]) else np.nan,
                            "ghost_ratio": gh / max(no, 1), "ghost_moved_ratio": gm / max(no, 1)})
    return {k: {m: float(np.nanmean([r[m] for r in rr])) for m in rr[0]} for k, rr in rows.items()}


def level(p):
    return int(round(np.sqrt(p) * 255))


def base_specs():
    s = {"none": ("plain", None)} | {f"fixed_{h:g}s": ("plain", h) for h in (0.5, 1.0, 2.0, 4.0)}
    s |= {"c2_k1_hl0.02": ("k", 1, 0.02, ("c2",)), "c2_k3_hl0.25": ("k", 3, 0.25, ("c2",)),
          "now_k3_hl0.25": ("k", 3, 0.25, ("now",)), "now_k1_hl0.02": ("k", 1, 0.02, ("now",))}
    return s


def spec(key, run):
    """net_t{p}_k{k}_hl{hl} / or_t{p}_k{k}_hl{hl} -> engine spec."""
    fam, t, k, hl = key.split("_")
    return ("k", int(k[1:]), float(hl[2:]), (fam, run, level(float(t[1:]))))


def sel_specs(run):
    s = {f"net_t{t:g}_k{k}_hl{hl:g}": None for t in THRS for k, hl in KH}
    s |= {f"or_t{t:g}_k{k}_hl{hl:g}": None for t in THRS_OR for k, hl in KH}
    return {k: spec(k, run) for k in s}


def selfcheck():
    """Compact engine == audit A's saved eval numbers (final_evimo_moving, scene13_dyn_test_05)."""
    ref = json.loads(Path("D:/datasets/liquidmap_cache/audit/final_evimo_moving/scene13_dyn_test_05_000000.json").read_text())
    ours = map_run("scene13_dyn_test_05", base_specs())
    for a, b in (("none", "none"), ("fixed_2s", "fixed_2s"), ("c2_k1_hl0.02", "conflict2"), ("now_k3_hl0.25", "new|now_clean")):
        for m in ("ghost_moved_ratio", "ghost_ratio", "static_recall_unseen", "static_recall", "occupied"):
            assert abs(ours[a][m] - ref[b][m]) <= 1e-6 * max(1, abs(ref[b][m])), (a, m, ours[a][m], ref[b][m])
    print("selfcheck ok: none / fixed 2 s / conflict2 / now-oracle k3 hl0.25 reproduce audit A on scene13_dyn_test_05")


# ---------------------------------------------------------------- jobs
def _job(a):
    name, run, specs, outf = a
    if outf.exists():
        return
    tic = time.time()
    G = geom(name)
    sc = {run: frame_scores(run, name, [fr["ts"] for fr in G["frames"]])} if run else None
    res = map_run(name, specs, sc)
    outf.parent.mkdir(parents=True, exist_ok=True)
    outf.write_text(json.dumps(res))
    print("map", outf.name, f"{time.time() - tic:.0f}s", flush=True)


def pool_jobs(jobs):
    from multiprocessing import Pool
    jobs = [j for j in jobs if not j[3].exists()]
    w = int(os.environ.get("LIQUIDMAP_MAP_WORKERS", 1))
    if w <= 1:
        for j in jobs:
            if r1.paused():
                print("paused", flush=True)
                return
            _job(j)
        return
    with Pool(w) as p:
        list(p.imap_unordered(_job, jobs))


def sel_seqs(run):
    return r1.held_of(run) + r1.STATIC


def mapsel():
    """Base maps on every selection + eval sequence (model-free) and the selection sweep for every model."""
    pool_jobs([(n, None, base_specs(), RC / "map" / "base" / f"{n}.json") for n in r1.MOVING + r1.STATIC + r1.EVALN])
    pool_jobs([(n, run, sel_specs(run), RC / "map" / "sel" / f"{run}__{n}.json") for arm in r1.ARMS for run in r1.runs_of(arm) for n in sel_seqs(run)])


def load(f):
    return json.loads(Path(f).read_text())


def base(n):
    return load(RC / "map" / "base" / f"{n}.json")


def macro_rd(per_seq, key):
    """per_seq {seq: result dict incl. 'none'} -> (removal, loss pp): audit A's macro (ratio of sequence means)."""
    g0 = np.nanmean([r["none"]["ghost_moved_ratio"] for r in per_seq.values()])
    gm = np.nanmean([r[key]["ghost_moved_ratio"] for r in per_seq.values()])
    r0 = np.nanmean([r["none"]["static_recall_unseen"] for r in per_seq.values()])
    rk = np.nanmean([r[key]["static_recall_unseen"] for r in per_seq.values()])
    return float(1 - gm / g0) if g0 > 0 else np.nan, float(100 * (r0 - rk))


def arm_table(arm, seqs, src="sel", seeds=None):
    """{seq: {key: metrics averaged over the arm's models that have seq, 'none': ...}}."""
    out = {}
    for n in seqs:
        rs = [load(f) for run in r1.runs_of(arm, seeds) if (f := RC / "map" / src / f"{run}__{n}.json").exists()]
        if not rs:
            continue
        keys = set.intersection(*[set(r) for r in rs])
        out[n] = {k: {m: float(np.mean([r[k][m] for r in rs])) for m in ("ghost_moved_ratio", "static_recall_unseen", "ghost_ratio")} for k in keys}
        out[n]["none"] = base(n)["none"]
    return out


def picks():
    """Per arm: conservative picks (max OOF+static-train removal at <= 2 pp mean loss) for net alone and net OR conflict2."""
    sel = r1.MOVING + r1.STATIC
    out = {"_base": {}}
    bt = {n: base(n) for n in sel}
    for k in base_specs():
        out["_base"][k] = macro_rd(bt, k)
    for arm in r1.ARMS:
        t = arm_table(arm, sel)
        assert set(t) == set(sel), (arm, set(sel) - set(t))
        keys = set.intersection(*[set(v) for v in t.values()]) - {"none"}
        summ = {k: macro_rd(t, k) for k in keys}
        p = {}
        for fam in ("net", "or"):
            ok = [k for k in summ if k.startswith(fam + "_") and summ[k][1] <= BUDGET]
            p[fam] = max(ok, key=lambda k: (round(summ[k][0], 4), -summ[k][1])) if ok else None
        out[arm] = {"picks": p, "summ": summ, "n_models": len(r1.runs_of(arm))}
    (R / "picks.json").write_text(json.dumps(out, indent=1))
    return out


def select():
    mapsel()
    p = picks()
    for arm in r1.ARMS:
        print(arm, {f: (k, [round(x, 3) for x in p[arm]["summ"][k]]) for f, k in p[arm]["picks"].items() if k})
    print("base", {k: [round(x, 3) for x in v] for k, v in p["_base"].items()})


# ---------------------------------------------------------------- final: eval maps (once), segmentation, M3ED, stats
def eval_choices():
    """Frozen per-arm keys scored on eval: the R1 picks plus audit B's frozen sim keys. Written once, never changed."""
    p = load(R / "picks.json")
    ch = {arm: sorted({p[arm]["picks"]["net"], p[arm]["picks"]["or"], *AB_KEYS.values()} - {None}) for arm in r1.ARMS}
    f = R / "eval_choices.json"
    if f.exists():
        assert load(f) == ch, "frozen eval choices changed"
    else:
        f.write_text(json.dumps(ch, indent=1))
    return ch


def mapeval():
    ch = eval_choices()
    pool_jobs([(n, run, {k: spec(k, run) for k in ch[arm]}, RC / "map" / "eval" / f"{run}__{n}.json")
               for arm in r1.ARMS for run in r1.runs_of(arm) for n in r1.EVALN])


def mats(arm, key, seqs, src="eval", seeds=None):
    """-> (runs, GM [n_models, n_seqs] ghost_moved_ratio, UN unseen recall, G0 [n_seqs], U0). arm None: base map key."""
    G0 = np.array([base(n)["none"]["ghost_moved_ratio"] for n in seqs])
    U0 = np.array([base(n)["none"]["static_recall_unseen"] for n in seqs])
    if arm is None:
        rows = [[base(n)[key] for n in seqs]]
        runs = ["base"]
    else:
        runs = r1.runs_of(arm, seeds)
        rows = [[load(RC / "map" / src / f"{r}__{n}.json")[key] for n in seqs] for r in runs]
    GM = np.array([[m["ghost_moved_ratio"] for m in row] for row in rows])
    UN = np.array([[m["static_recall_unseen"] for m in row] for row in rows])
    return runs, GM, UN, G0, U0


def per_model(M, si=None):
    runs, GM, UN, G0, U0 = M
    si = np.arange(len(G0)) if si is None else si
    rem = 1 - np.nanmean(GM[:, si], 1) / np.nanmean(G0[si])
    loss = 100 * (np.nanmean(U0[si]) - np.nanmean(UN[:, si], 1))
    return rem, loss


def compare(A, B, n_boot=4000, seed=0):
    """Δ (A - B) of mean per-model macro removal (pp) and loss (pp): Welch on model values (one-sample t if B is
    deterministic), and a bootstrap over models (within arm) and sequences (shared)."""
    from scipy.stats import ttest_1samp, ttest_ind
    rng = np.random.default_rng(seed)
    out = {}
    for j, nm in enumerate(("removal", "loss")):
        a, b = per_model(A)[j] * (100 if j == 0 else 1), per_model(B)[j] * (100 if j == 0 else 1)
        if len(b) > 1:
            p = float(ttest_ind(a, b, equal_var=False).pvalue)
        else:
            p = float(ttest_1samp(a, b[0]).pvalue) if len(a) > 1 else np.nan
        ns = len(A[3])
        d = []
        for _ in range(n_boot):
            si = rng.integers(ns, size=ns)
            ia, ib = rng.integers(len(a), size=len(a)), rng.integers(len(b), size=len(b))
            va = per_model(tuple(x[ia] if k in (1, 2) else x for k, x in enumerate(A)), si)[j]
            vb = per_model(tuple(x[ib] if k in (1, 2) else x for k, x in enumerate(B)), si)[j]
            d.append((va.mean() - vb.mean()) * (100 if j == 0 else 1))
        out[nm] = (float(a.mean() - b.mean()), p, float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5)))
    return out


def hist_of(run, names):
    """Event-pixel score histograms (ev_pos / ev_neg) pooled over sequences."""
    h = {"ev_pos": np.zeros(256), "ev_neg": np.zeros(256)}
    for n in names:
        P = np.load(RC / "preds" / run / f"{n}.npy")
        Y = np.asarray(r1.cached(r1.cdir(n)).Y)
        hh = pe.hists(P, Y)
        h["ev_pos"] += hh["ev_pos"]
        h["ev_neg"] += hh["ev_neg"]
    return h


def segmentation():
    """AUC, AP, IoU / F1 at the OOF-F1 threshold, recall @ 2% FA (eval ROC) on EVIMO2 eval event pixels."""
    f = R / "seg.json"
    out = load(f) if f.exists() else {}
    for arm in r1.ARMS:
        for run in r1.runs_of(arm):
            if run in out:
                continue
            hv = hist_of(run, r1.held_of(run))
            o = {"oof": pe.seg_metrics(hv, hv)}
            for tag, names in (("eval10", r1.EVALN), ("moving3", r1.MEVALN), ("eval8", r1.EVAL8N)):
                o[tag] = pe.seg_metrics(hist_of(run, names), hv)
            vn = hv["ev_neg"]
            fa = vn[::-1].cumsum()[::-1] / vn.sum()
            o["thr_oof_fa2"] = int(np.argmax(fa <= 0.02)) if (fa <= 0.02).any() else 255   # unreachable: the top level
            out[run] = o
            print("seg", run, round(o["moving3"]["auc"], 3), flush=True)
    f.write_text(json.dumps(out, indent=1))
    return out


def m3ed():
    """Static-pixel false-alarm rate on M3ED fast_flight_1 at each model's thresholds (net pick, OR pick's net
    threshold, OOF 2% FA). raw / matched (sim train event rate, G1's) / matched_evimo (EVIMO2 train event rate)."""
    p, seg = load(R / "picks.json"), load(R / "seg.json")
    out = {}
    for arm in r1.ARMS:
        thr = {fam: level(float(p[arm]["picks"][fam].split("_")[1][1:])) for fam in ("net", "or")}
        for run in r1.runs_of(arm):
            o = {}
            for v in ("raw", "matched", "matched_evimo"):
                P = np.load(RC / "preds" / run / f"m3ed_{v}.npy")
                Y = np.asarray(r1.cached(r1.m3ed_dir(v)).Y)
                cand, stat = pe._level_hist(P, Y)
                fa = stat[::-1].cumsum()[::-1] / stat.sum()
                cf = cand[::-1].cumsum()[::-1] / cand.sum()
                ts = thr | {"oof_fa2": seg[run]["thr_oof_fa2"]}
                o[v] = {f"static_fa@{k}": float(fa[t]) for k, t in ts.items()} | {f"cand_flag@{k}": float(cf[t]) for k, t in ts.items()}
            out[run] = o
    (R / "m3ed.json").write_text(json.dumps(out, indent=1))
    return out


def final():
    mapeval()
    segmentation()
    m3ed()
    report()


def ms(v, f="{:.1f}"):
    v = np.asarray(v, float)
    return f.format(v.mean()) + ("" if len(v) < 2 else " ± " + f.format(v.std(ddof=1)))


SETUP_NAMES = {"net": "net alone (R1 pick)", "or": "net OR conflict2 (R1 pick)", "abnet": "net alone, audit-B sim key", "abor": "net OR conflict2, audit-B sim key"}
ARM_NAMES = {"real": "EVIMO2 only", "sim": "sim only", "ft": "sim → EVIMO2 fine-tune"}


def setups():
    p = load(R / "picks.json")
    rows = [("fixed 2 s decay (audit A train pick)", None, "fixed_2s"), ("conflict2 alone (audit A train pick)", None, "c2_k1_hl0.02"),
            ("now-oracle labels, k3 hl 0.25 (reference, not deployable)", None, "now_k3_hl0.25")]
    for arm in r1.ARMS:
        for fam, key in (("net", p[arm]["picks"]["net"]), ("or", p[arm]["picks"]["or"]), ("abnet", AB_KEYS["net"]), ("abor", AB_KEYS["or"])):
            rows.append((f"{ARM_NAMES[arm]}: {SETUP_NAMES[fam]}", arm, key))
    return rows


def report():
    """tables.md + results.json (eval maps, comparisons, segmentation, M3ED)."""
    p, seg, m3 = load(R / "picks.json"), load(R / "seg.json"), load(R / "m3ed.json")
    res = {"picks": {a: p[a]["picks"] for a in r1.ARMS}, "eval": {}, "compare": {}, "seg": {}, "m3ed": {}}
    L = ["# R1 tables (generated by `scripts/real_r1.py report`)", ""]
    # selection
    L += ["## Selection (OOF moving-train + static-train maps, 14 sequences; picks at <= 2 pp mean loss)", "",
          "| arm | models | net pick | OOF removal / loss | OR pick | OOF removal / loss |", "|---|---|---|---|---|---|"]
    for a in r1.ARMS:
        pk, sm = p[a]["picks"], p[a]["summ"]
        L.append(f"| {ARM_NAMES[a]} | {p[a]['n_models']} | `{pk['net']}` | {100 * sm[pk['net']][0]:.0f}% / {sm[pk['net']][1]:.2f} | "
                 f"`{pk['or']}` | {100 * sm[pk['or']][0]:.0f}% / {sm[pk['or']][1]:.2f} |")
    for k in ("fixed_2s", "c2_k1_hl0.02", "now_k3_hl0.25"):
        L.append(f"| base `{k}` | – | | {100 * p['_base'][k][0]:.0f}% / {p['_base'][k][1]:.2f} | | |")
    # eval maps
    for tag, seqs in (("eval8", r1.EVAL8N), ("moving3", r1.MEVALN), ("eval10", r1.EVALN)):
        L += ["", f"## Eval map, scored once: {tag} ({len(seqs)} sequences); removal / unseen-static loss (pp), mean ± sd over models", "",
              "| setup | models | removal | loss (pp) | within 2 pp? |", "|---|---|---|---|---|"]
        res["eval"][tag] = {}
        for nm, arm, key in setups():
            M = mats(arm, key, seqs)
            rem, loss = per_model(M)
            res["eval"][tag][nm] = {"key": key, "removal": rem.tolist(), "loss": loss.tolist()}
            L.append(f"| {nm} | {len(rem)} | {ms(100 * rem, '{:.0f}')}% | {ms(loss, '{:.2f}')} | {'yes' if loss.mean() <= BUDGET else '**no**'} |")
        # per-sequence removal (mean over models)
        L += ["", f"Per sequence ({tag}), removal % / loss pp:", "", "| setup | " + " | ".join(s.replace("_dyn_test", "") for s in seqs) + " |",
              "|---|" + "---|" * len(seqs)]
        for nm, arm, key in setups():
            M = mats(arm, key, seqs)
            cells = []
            for s in range(len(seqs)):
                r_, l_ = per_model(M, np.array([s]))
                cells.append(f"{100 * np.nanmean(r_):.0f} / {np.nanmean(l_):.1f}" if np.isfinite(np.nanmean(r_)) else f"– / {np.nanmean(l_):.1f}")
            L.append(f"| {nm} | " + " | ".join(cells) + " |")
    # comparisons
    fx, c2 = (None, "fixed_2s"), (None, "c2_k1_hl0.02")
    comps = []
    for a in r1.ARMS:
        for fam in ("or", "net"):
            k = (a, p[a]["picks"][fam])
            comps += [(f"{ARM_NAMES[a]} {fam} vs fixed 2 s", k, fx), (f"{ARM_NAMES[a]} {fam} vs conflict2", k, c2)]
        comps.append((f"{ARM_NAMES[a]} OR vs net alone", (a, p[a]["picks"]["or"]), (a, p[a]["picks"]["net"])))
    for fam in ("or", "net"):
        for a, b in (("real", "sim"), ("ft", "sim"), ("ft", "real")):
            comps.append((f"{fam}: {ARM_NAMES[a]} vs {ARM_NAMES[b]}", (a, p[a]["picks"][fam]), (b, p[b]["picks"][fam])))
    for tag, seqs in (("eval8", r1.EVAL8N), ("moving3", r1.MEVALN)):
        L += ["", f"## Comparisons on {tag}: Δ removal / Δ loss (pp); Welch p (one-sample t vs deterministic baselines); 95% CI from a models × sequences bootstrap", "",
              "| comparison | Δ removal | p | CI | Δ loss | p | CI |", "|---|---|---|---|---|---|---|"]
        res["compare"][tag] = {}
        for nm, A, B in comps:
            c = compare(mats(*A, seqs), mats(*B, seqs))
            res["compare"][tag][nm] = c
            r_, l_ = c["removal"], c["loss"]
            L.append(f"| {nm} | {r_[0]:+.1f} | {r_[1]:.3g} | [{r_[2]:+.1f}, {r_[3]:+.1f}] | {l_[0]:+.2f} | {l_[1]:.3g} | [{l_[2]:+.2f}, {l_[3]:+.2f}] |")
    # segmentation
    L += ["", "## Segmentation, EVIMO2 event pixels (moving-now labels, paused movers ignored); thresholds from each model's OOF", "",
          "| arm | split | models | AUC | AP | IoU @ OOF-F1 thr | F1 | recall @ 2% FA |", "|---|---|---|---|---|---|---|---|"]
    for a in r1.ARMS:
        rs = r1.runs_of(a)
        res["seg"][a] = {}
        for split in ("oof", "moving3", "eval8", "eval10"):
            v = {m: [seg[r][split][m] for r in rs] for m in ("auc", "ap", "iou", "f1", "recall@0.02")}
            res["seg"][a][split] = v
            L.append(f"| {ARM_NAMES[a]} | {split} | {len(rs)} | {ms(v['auc'], '{:.3f}')} | {ms(v['ap'], '{:.3f}')} | {ms(v['iou'], '{:.3f}')} | "
                     f"{ms(v['f1'], '{:.3f}')} | {ms(v['recall@0.02'], '{:.3f}')} |")
    from scipy.stats import ttest_ind
    L += ["", "AUC on moving3, Welch: " + "; ".join(f"{a} vs {b} Δ {np.mean(res['seg'][a]['moving3']['auc']) - np.mean(res['seg'][b]['moving3']['auc']):+.3f} "
                                                   f"p {ttest_ind(res['seg'][a]['moving3']['auc'], res['seg'][b]['moving3']['auc'], equal_var=False).pvalue:.3g}"
                                                   for a, b in (("real", "sim"), ("ft", "sim"), ("ft", "real")))]
    # M3ED
    L += ["", "## M3ED falcon fast_flight_1: share of static (non-person/vehicle) event pixels flagged", "",
          "| arm | event rate | models | @ net pick thr | @ OR pick's net thr | @ OOF 2% FA thr | candidate px flagged @ OOF 2% |", "|---|---|---|---|---|---|---|"]
    for a in r1.ARMS:
        rs = r1.runs_of(a)
        res["m3ed"][a] = {}
        for v in ("raw", "matched", "matched_evimo"):
            d = {k: [m3[r][v][k] for r in rs] for k in m3[rs[0]][v]}
            res["m3ed"][a][v] = d
            L.append(f"| {ARM_NAMES[a]} | {v} | {len(rs)} | {ms(100 * np.array(d['static_fa@net']))}% | {ms(100 * np.array(d['static_fa@or']))}% | "
                     f"{ms(100 * np.array(d['static_fa@oof_fa2']))}% | {ms(100 * np.array(d['cand_flag@oof_fa2']))}% |")
    (R / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (R / "results.json").write_text(json.dumps(res, indent=1))
    print("report written", R / "tables.md")


COLORS = {"real": "#257de0", "sim": "#f47230", "ft": "#00b894"}       # dataviz default categorical slots 1-3


def figure():
    """Eval removal vs static loss (eval8, moving3) per setup, and M3ED static false alarms per arm."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res, p = load(R / "results.json"), load(R / "picks.json")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    for ax, tag, title in ((axs[0], "eval8", "EVIMO2 eval, 8 imo sequences"), (axs[1], "moving3", "EVIMO2 moving-eval, 3 sequences")):
        ax.axvspan(BUDGET, 8, color="#efefef", zorder=0)
        for nm, d in res["eval"][tag].items():
            rem, loss = 100 * np.array(d["removal"]), np.array(d["loss"])
            if "audit-B" in nm:
                continue
            arm = next((a for a in r1.ARMS if nm.startswith(ARM_NAMES[a] + ":")), None)
            if arm is None:
                ax.scatter(loss.mean(), rem.mean(), marker="s", s=60, color="#666666", zorder=3)
                ax.annotate(nm.split(" (")[0].replace(" labels, k3 hl 0.25", ""), (loss.mean(), rem.mean()), xytext=(6, -3), textcoords="offset points", fontsize=8, color="#666666")
                continue
            orf = "OR" in nm
            ax.errorbar(loss.mean(), rem.mean(), xerr=loss.std(ddof=1), yerr=rem.std(ddof=1), fmt="o" if orf else "^", ms=8, color=COLORS[arm],
                        mfc=COLORS[arm] if orf else "white", mew=2, elinewidth=1, capsize=0, zorder=4)
        ax.set_xlim(-0.5, 8)
        ax.axvline(BUDGET, color="#999999", lw=1, ls="--")
        ax.set_xlabel("unseen static recall lost vs no decay (pp)")
        ax.set_ylabel("moved ghosts removed (%)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COLORS[a], marker="o", ls="", ms=8, label=ARM_NAMES[a]) for a in r1.ARMS]
    h += [Line2D([], [], color="#191919", marker="o", ls="", ms=8, label="net OR conflict2"),
          Line2D([], [], color="#191919", marker="^", mfc="white", ls="", ms=8, label="net alone"),
          Line2D([], [], color="#666666", marker="s", ls="", ms=7, label="no classifier / oracle")]
    axs[0].legend(handles=h, fontsize=8, loc="upper right", frameon=True, framealpha=0.9)
    ax = axs[2]
    xs = np.arange(len(r1.ARMS))
    for j, (v, lab) in enumerate((("matched", "rate matched to sim train"), ("matched_evimo", "rate matched to EVIMO2 train"), ("raw", "raw rate"))):
        vals = [100 * np.array(res["m3ed"][a][v]["static_fa@oof_fa2"]) for a in r1.ARMS]
        ax.bar(xs + (j - 1) * 0.27, [x.mean() for x in vals], 0.25, color=[COLORS[a] for a in r1.ARMS], alpha=[1.0, 0.65, 0.35][j], edgecolor="white", lw=2)
        for k, x in enumerate(vals):   # every model as a dot: the spread is the story
            ax.scatter(np.full(len(x), xs[k] + (j - 1) * 0.27), x, s=10, color="#191919", zorder=3)
    ax.axhline(2, color="#999999", lw=1, ls="--")
    ax.set_ylim(0, 100)
    ax.set_xticks(xs, [ARM_NAMES[a] for a in r1.ARMS], fontsize=8)
    ax.set_ylabel("M3ED static event pixels flagged (%)")
    ax.set_title("M3ED fast_flight_1 static false alarms at OOF 2% FA thr\n(per arm: sim-rate / EVIMO2-rate / raw; dots = models)", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(R / "figure.png", dpi=130)
    print("figure", R / "figure.png")
