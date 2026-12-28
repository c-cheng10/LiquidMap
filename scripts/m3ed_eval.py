"""E1: M3ED falcon at drone speed: classifier false alarms and map ghosting (results/m3ed/README.md).

    PYTHONPATH=src .venv/Scripts/python scripts/m3ed_eval.py download   # parallel, resumable _data.h5 download
    PYTHONPATH=src .venv/Scripts/python scripts/m3ed_eval.py check      # m3ed loader self-check
    PYTHONPATH=src .venv/Scripts/python scripts/m3ed_eval.py speed      # speed stats, M3ED vs EVIMO2
    PYTHONPATH=src .venv/Scripts/python scripts/m3ed_eval.py features   # patch samples for every GT frame's 50 ms window
    PYTHONPATH=src .venv/Scripts/python scripts/m3ed_eval.py fa         # false alarms of saved CfC / GRU / count (CUDA)
    PYTHONPATH=src .venv/Scripts/python scripts/m3ed_eval.py map        # voxel grid ghosting with GT depth, 3 segments
    PYTHONPATH=src .venv/Scripts/python scripts/m3ed_eval.py figure

Unit as Phase 1: 50 ms windows (here the one ending at each 10 Hz GT frame), 20x20 patches on the events
downsampled 2x to 640x360 (K scaled to match), >= 20 events per patch. Patch label: candidate mover if >= 50% of
its semantically labelled events fall on person/vehicle pixels (no true mover labels exist), static otherwise.
"""

import json
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
OUT = Path("results/m3ed")
CACHE = Path("D:/datasets/liquidmap_cache/m3ed")
RUNS = Path("results/phase1_now/runs")
ARMS = ["cfc_drop", "gru_drop"]   # phase1_now's best (validation-picked) recipe, both cells
SEEDS = range(5)
VAL_FPR = 0.02
DS = 2                            # 1280x720 -> 640x360


# ---------------------------------------------------------------- download
def download(name="falcon_outdoor_day_fast_flight_1", kind="data", piece=32 << 20, threads=12):
    """Whole-file download in 32 MB range pieces on parallel connections; finished pieces are logged to
    <file>.done so a rerun resumes. Size checked against the HTTP Content-Length."""
    from liquidmap.m3ed import ROOT, URL
    url = f"{URL}/{name}/{name}_{kind}.h5"
    dst = ROOT / f"{name}_{kind}.h5"
    part, done_f = dst.with_suffix(".h5.part"), dst.with_suffix(".h5.done")
    size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60).headers["Content-Length"])
    if dst.exists() and dst.stat().st_size == size:
        print("have", dst, size)
        return
    if not part.exists():
        with open(part, "wb") as f:
            f.truncate(size)
    done = {int(s) for s in done_f.read_text().split()} if done_f.exists() else set()
    todo = [i for i in range((size + piece - 1) // piece) if i not in done]
    lock, t0, got = threading.Lock(), time.time(), [0]
    fh = open(part, "r+b")
    log = open(done_f, "a")

    def go(i):
        a, b = i * piece, min((i + 1) * piece, size)
        for k in range(20):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}"})
                data = urllib.request.urlopen(req, timeout=120).read()
                assert len(data) == b - a
                break
            except Exception as e:
                print("retry", i, k, e, flush=True)
                time.sleep(5 * (k + 1))
        else:
            raise RuntimeError(f"piece {i} failed")
        with lock:
            fh.seek(a)
            fh.write(data)
            fh.flush()
            log.write(f"{i}\n")
            log.flush()
            got[0] += len(data)
            n = len(done) + got[0] // piece
            if n % 20 == 0:
                print(f"{n} pieces, {got[0] / 1e6 / (time.time() - t0):.1f} MB/s", flush=True)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(go, todo))
    fh.close()
    log.close()
    assert part.stat().st_size == size
    part.rename(dst)
    print("done", dst, size, f"{time.time() - t0:.0f}s")




# ---------------------------------------------------------------- speed
def evimo_speeds():
    """EVIMO2 moving-train + moving-eval: speeds at 10 Hz (like M3ED's GT), the median GT depth of every kept
    frame and the focal length (px)."""
    from liquidmap.evimo import Sequence as ESeq
    from liquidmap.m3ed import pose_speeds
    from liquidmap.phase1_data_v2 import DATA, MOVING_EVAL, MOVING_TRAIN
    v, w, z = [], [], []
    for rel in MOVING_TRAIN + MOVING_EVAL:
        s = ESeq(DATA / rel)
        T = np.array([f.T_wc for f in s.frames])
        keep = [0]
        for i in range(1, len(s.frame_ts)):   # every frame >= 0.1 s after the last kept one
            if s.frame_ts[i] - s.frame_ts[keep[-1]] >= 0.0999:
                keep.append(i)
        ts, T = s.frame_ts[keep], T[keep]
        ok = np.diff(ts) < 0.15   # Vicon gaps
        a, b = pose_speeds(ts, T)
        dep = np.array([np.median(d[d > 0]) if (d := s.depth_m(i)).any() else np.nan for i in keep[:-1]])
        v.append(a[ok]); w.append(b[ok]); z.append(dep[ok])
    return np.concatenate(v), np.concatenate(w), np.concatenate(z), float(s.K[0, 0])


def speed():
    import h5py
    from liquidmap.m3ed import ROOT, pose_speeds

    def stats(v, w, z, f):
        # image motion over one 50 ms window in the classifier's pixels: translation ~ f v / depth, rotation ~ f w
        tr, rot = f * v / z * 0.05, f * np.radians(w) * 0.05
        q = lambda a: (float(np.nanmedian(a)), float(np.nanpercentile(a, 90)))  # noqa: E731
        return {"n": int(len(v)), "v_median": float(np.median(v)), "v_p90": float(np.percentile(v, 90)), "v_max": float(v.max()),
                "w_median": float(np.median(w)), "w_p90": float(np.percentile(w, 90)), "w_max": float(w.max()),
                "depth_median": float(np.nanmedian(z)), "focal_px": f, "trans_px_50ms": q(tr), "rot_px_50ms": q(rot)}
    out = {}
    for k in (1, 2):
        f = h5py.File(ROOT / f"falcon_outdoor_day_fast_flight_{k}_pose_gt.h5", "r")
        v, w = pose_speeds(f["ts"][:] * 1e-6, np.linalg.inv(f["Cn_T_C0"][:]))
        z = np.full(len(v), np.nan)
        if k == 1:   # depth downloaded for the chosen sequence only
            dh = h5py.File(ROOT / f"falcon_outdoor_day_fast_flight_{k}_depth_gt.h5", "r")["depth/prophesee/left"]
            for i in range(len(v)):
                dd = dh[i][::4, ::4]
                dd = dd[np.isfinite(dd) & (dd > 0)]
                z[i] = np.median(dd) if len(dd) else np.nan
        out[f"M3ED fast_flight_{k}"] = stats(v, w, z, 1033.4 / DS)   # classifier view: 640x360, f halved
    out["EVIMO2 moving train+eval (10 Hz)"] = stats(*evimo_speeds())
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "speed.json", "w"), indent=1)
    print("| data | v median | v p90 | v max | w median | w p90 | w max | median depth | translation px/50 ms (med, p90) | rotation px/50 ms (med, p90) |")
    for k, s in out.items():
        print(f"| {k} | {s['v_median']:.2f} | {s['v_p90']:.2f} | {s['v_max']:.2f} | {s['w_median']:.1f} | {s['w_p90']:.1f} | {s['w_max']:.1f} | "
              f"{s['depth_median']:.2f} | {s['trans_px_50ms'][0]:.1f}, {s['trans_px_50ms'][1]:.1f} | {s['rot_px_50ms'][0]:.1f}, {s['rot_px_50ms'][1]:.1f} |")


# ---------------------------------------------------------------- patch samples
class View:
    """The camera seen by the classifier: events binned 2x, K scaled (pixel centres kept), same distortion."""
    def __init__(self, seq):
        self.K = seq.K.copy()
        self.K[:2, :2] /= DS
        self.K[:2, 2] = (seq.K[:2, 2] + 0.5) / DS - 0.5
        self.D = seq.D
        self.width, self.height = seq.width // DS, seq.height // DS


def evimo_ref():
    """EVIMO2 validation sequence (drop 0): median event count of scored patches, and its samples."""
    from liquidmap.phase1_data_v2 import load
    import phase1_train_v2 as v2
    d = load(v2.VAL, 0.0)
    return float(np.median(d["count"])), d


def window_samples(seq, view, i, keep_frac_fn, seed=0):
    """Samples of the 50 ms window ending at GT frame i. keep_frac_fn(patch counts) -> fraction of events the
    model sees (1 = raw). Labels use every event, as in Phase 1."""
    from liquidmap.phase1_baselines import PATCH
    from liquidmap.phase1_data import MAX_PACKETS, MIN_EVENTS, N_FEAT, packetise
    from liquidmap.phase1_data_v2 import N_CTX, window_context
    t1 = seq.frame_ts[i]
    t0 = t1 - 0.05
    t, x, y, p = seq.events(t0, t1)
    cand = seq.candidate_mask(0.5 * (t0 + t1))
    lab = cand[y, x]
    x, y = x // DS, y // DS
    gx = view.width // PATCH
    pid = (y // PATCH) * gx + x // PATCH
    n_all = gx * (view.height // PATCH)
    cnt = np.bincount(pid, minlength=n_all)
    n_lab = np.bincount(pid[lab >= 0], minlength=n_all)
    n_c = np.bincount(pid[lab == 1], minlength=n_all)
    scored = np.flatnonzero(cnt >= MIN_EVENTS)
    frac = keep_frac_fn(cnt[scored])
    seen = np.random.default_rng([seed, i]).random(len(t)) < frac
    gyro_cam = seq.gyro_at
    w_imu = gyro_cam(np.array([0.5 * (t0 + t1)]))[0]
    ctx = window_context(view, t[seen], x[seen], y[seen], w_imu, np.random.default_rng([seed, i, 1])) \
        if seen.sum() > 1 else np.zeros((n_all, N_CTX))
    order = np.argsort(pid, kind="stable")
    starts = np.searchsorted(pid[order], scored)
    X, N, C = np.zeros((len(scored), MAX_PACKETS, N_FEAT), np.float16), [], []
    for j, k in enumerate(scored):
        idx = order[starts[j]:starts[j] + cnt[k]]
        sub = idx[seen[idx]]
        f, m = packetise(view, t0, t[sub], x[sub], y[sub], p[sub], (k % gx) * PATCH, (k // gx) * PATCH, gyro_cam)
        X[j] = f; N.append(m); C.append(len(sub))
    label = np.where(n_lab[scored] >= MIN_EVENTS, (2 * n_c[scored] >= n_lab[scored]).astype(np.int8), -1).astype(np.int8)
    return {"x": X, "n": np.array(N, np.int16), "count": np.array(C, np.int32), "ctx": ctx[scored].astype(np.float32),
            "label": label, "window": np.full(len(scored), i, np.int32), "patch": scored.astype(np.int16),
            "raw_count": cnt[scored].astype(np.int32), "n_events": np.full(len(scored), len(t), np.int32), "frac": np.full(len(scored), frac, np.float32)}


VARIANTS = ("raw", "matched")


def _feat_job(args):
    i0, i1, ref_med = args
    from liquidmap.m3ed import Sequence
    seq = Sequence()
    view = View(seq)
    out = {}
    for var in VARIANTS:
        # matched: thin events so the window's median scored-patch count equals EVIMO2's (label-free, deployable)
        fn = (lambda c: 1.0) if var == "raw" else (lambda c: min(1.0, ref_med / max(np.median(c), 1)) if len(c) else 1.0)
        parts = [window_samples(seq, view, i, fn) for i in range(i0, i1)]
        out[var] = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
    return i0, out


def features(workers=10):
    from multiprocessing import Pool
    from liquidmap.m3ed import Sequence
    seq = Sequence()
    ref_med, _ = evimo_ref()
    first = int(np.searchsorted(seq.frame_ts, max(seq.frame_ts[0], seq.sem_ts[0]) + 0.05))
    jobs = [(a, min(a + 25, len(seq.frame_ts)), ref_med) for a in range(first, len(seq.frame_ts), 25)]
    CACHE.mkdir(parents=True, exist_ok=True)
    res = {}
    t0 = time.time()
    with Pool(workers) as pool:
        for i0, out in pool.imap_unordered(_feat_job, jobs):
            res[i0] = out
            print("windows from", i0, f"{time.time() - t0:.0f}s", flush=True)
    for var in VARIANTS:
        parts = [res[k][var] for k in sorted(res)]
        np.savez(CACHE / f"samples_{var}.npz", **{k: np.concatenate([d[k] for d in parts]) for k in parts[0]},
                 ref_median_count=ref_med)
    print("saved", CACHE, f"{time.time() - t0:.0f}s")


# ---------------------------------------------------------------- false alarms
def load_model(arm, seed):
    import torch
    import phase1_train_v2 as v2
    ck = torch.load(RUNS / f"{arm}_s{seed}.pt", weights_only=False)
    (mx, _), (mc, _) = ck["stats"]
    model = v2.MODELS[arm.split("_")[0]](len(mx) + len(mc))
    model.load_state_dict(ck["state"])
    return model.eval(), ck["stats"]


def model_score(arm, seed, d):
    import torch
    import phase1_train_v2 as v2
    model, stats = load_model(arm, seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    out = []
    with torch.no_grad():
        for a in range(0, len(d["label"]), 8192):
            out.append(model(*(t.to(dev) for t in v2.tensors(d, stats, slice(a, a + 8192)))).cpu())
    return torch.cat(out).numpy()


def frame_speed(seq):
    """Camera linear (m/s) and angular (deg/s) speed at each GT frame (centred differences)."""
    from liquidmap.m3ed import pose_speeds
    v, w = pose_speeds(seq.frame_ts, seq.T_wc)
    pad = lambda a: np.r_[a[0], 0.5 * (a[1:] + a[:-1]), a[-1]]  # noqa: E731
    return pad(v), pad(w)


def methods_on(d, vd):
    """{method: (m3ed score, evimo2 val score)}; models at every seed, plus the two count baselines."""
    out = {"event count": (d["count"].astype(float), vd["count"].astype(float)),
           "count / window median": (d["ctx"][:, 0].astype(float), vd["ctx"][:, 0].astype(float))}
    for arm in ARMS:
        for sd in SEEDS:
            out[f"{arm}_s{sd}"] = (model_score(arm, sd, d), np.load(RUNS / f"{arm}_s{sd}.npz")["val_score"])
    return out


def fa():
    import phase1_lowfpr as lf
    import phase1_now as pn
    import phase1_train_v2 as v2
    from liquidmap.m3ed import Sequence
    from liquidmap.moving_now import IGNORE
    from liquidmap.phase1_baselines import roc_auc
    vl = pn.now_label(v2.VAL)
    vk = vl != IGNORE
    _, vd = evimo_ref()
    seq = Sequence()
    fv, fw = frame_speed(seq)
    ev_eval = json.load(open("results/phase1_now/metrics.json"))["methods"]
    ev_base = json.load(open("results/phase1_now/rescore_metrics.json"))["methods"]
    ref_eval = {"cfc_drop": ev_eval["cfc_drop"]["00"]["val_pooled_2_fpr"]["mean"], "gru_drop": ev_eval["gru_drop"]["00"]["val_pooled_2_fpr"]["mean"],
                "event count": ev_base["count_plus"]["00"]["val_pooled_2_fpr"], "count / window median": ev_base["count_rel_median"]["00"]["val_pooled_2_fpr"]}
    res, dists = {}, {}
    for var in VARIANTS:
        d = dict(np.load(CACHE / f"samples_{var}.npz"))
        st, cd = d["label"] == 0, d["label"] == 1
        sp = fv[d["window"]]
        bins = [0, 1, 3, 100]
        per = {}
        for name, (s, vs) in methods_on(d, vd).items():
            thr = lf.thr_at(vs[vk], vl[vk], VAL_FPR)
            fl = s > thr
            r = {"thr": thr, "fa_static": float(fl[st].mean()), "flag_candidate": float(fl[cd].mean()),
                 "auc_candidate_vs_static": roc_auc(s[st | cd], cd[st | cd]),
                 "fa_by_speed": [float(fl[st & (sp >= a) & (sp < b)].mean()) for a, b in zip(bins[:-1], bins[1:])],
                 "n_by_speed": [int((st & (sp >= a) & (sp < b)).sum()) for a, b in zip(bins[:-1], bins[1:])],
                 "corr_fa_speed": float(np.corrcoef(*np.array([(fv[w], fl[st & (d["window"] == w)].mean())
                                                                for w in np.unique(d["window"][st])]).T)[0, 1]),
                 "m3ed_static_q": np.quantile(s[st], [0.1, 0.5, 0.9, 0.98]).tolist(),
                 "evimo_val_static_q": np.quantile(vs[vk & (vl == 0)], [0.1, 0.5, 0.9, 0.98]).tolist()}
            per[name] = r
            dists[f"{var}|{name}"] = (s[st], vs[vk & (vl == 0)], thr)
        for arm in ARMS:   # seed mean / std
            rs = [per[f"{arm}_s{sd}"] for sd in SEEDS]
            per[arm] = {k: (np.mean([r[k] for r in rs], 0).tolist(), np.std([r[k] for r in rs], 0).tolist())
                        for k in ("fa_static", "flag_candidate", "auc_candidate_vs_static", "fa_by_speed", "corr_fa_speed")}
        res[var] = {"methods": per, "n_static": int(st.sum()), "n_candidate": int(cd.sum()), "n_ignore": int((d["label"] == -1).sum()),
                    "n_windows": int(len(np.unique(d["window"]))), "median_raw_count": float(np.median(d["raw_count"])),
                    "median_seen_count": float(np.median(d["count"])), "median_keep_frac": float(np.median(d["frac"])),
                    "evimo_val_median_count": float(np.median(vd["count"])), "speed_bins_mps": bins}
    res["feature_gap"] = feature_gap(vd)
    res["evimo_eval_realised_fpr"] = ref_eval
    json.dump(res, open(OUT / "fa.json", "w"), indent=1)
    np.savez_compressed(CACHE / "fa_dists.npz", **{k + "|" + j: v for k, (a, b, t) in dists.items() for j, v in (("m3ed", a), ("evimo", b), ("thr", np.array(t)))})
    fa_table(res)


FEATS = {"pk gap log1p ms": 0, "pk ON frac": 1, "pk spread": 4, "pk |rot flow| px/ms": (8, 9), "pk |obs vel| px/ms": (10, 11)}


def feature_gap(vd):
    """Per-sample feature summaries: median on EVIMO2 val static vs M3ED static, and the share of M3ED samples
    outside EVIMO2's 1-99% range."""
    from liquidmap.phase1_data_v2 import CTX_NAMES

    def summ(d):
        x, n = d["x"].astype(np.float32), d["n"]
        m = (np.arange(x.shape[1])[None] < n[:, None])[..., None]
        mean = (x * m).sum(1) / np.maximum(n[:, None], 1)
        out = {}
        for k, j in FEATS.items():
            out[k] = mean[:, j] if isinstance(j, int) else np.linalg.norm(mean[:, list(j)], axis=1)
        out["n packets"] = n.astype(float)
        out["log1p count"] = np.log1p(d["count"])
        for i, c in enumerate(CTX_NAMES):
            out["ctx " + c] = d["ctx"][:, i].astype(float)
        return out
    ref = summ({k: v[vd["label"] == 0] for k, v in vd.items() if k in ("x", "n", "count", "ctx")})
    out = {}
    for var in VARIANTS:
        d = dict(np.load(CACHE / f"samples_{var}.npz"))
        m = summ({k: d[k][d["label"] == 0] for k in ("x", "n", "count", "ctx")})
        for k in ref:
            lo, hi = np.percentile(ref[k], [1, 99])
            out.setdefault(k, {"evimo_median": float(np.median(ref[k])), "evimo_p1_p99": [float(lo), float(hi)]})
            out[k][var] = {"median": float(np.median(m[k])), "outside": float(((m[k] < lo) | (m[k] > hi)).mean())}
    return out


def fa_table(res):
    lines = []
    for var in VARIANTS:
        r = res[var]
        lines += [f"**{var}** ({r['n_windows']} windows, {r['n_static']} static / {r['n_candidate']} candidate / {r['n_ignore']} ignored patches; "
                  f"median events per scored patch: raw {r['median_raw_count']:.0f}, seen {r['median_seen_count']:.0f}, EVIMO2 val {r['evimo_val_median_count']:.0f})", "",
                  "| method | static patches flagged (FA) | FA < 1 m/s | FA 1-3 m/s | FA > 3 m/s | candidate patches flagged | AUC candidate vs static | EVIMO2 eval FPR at same thr |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, lab in (("cfc_drop", "CfC drop-trained (now)"), ("gru_drop", "GRU drop-trained (now)"), ("event count", "event count"),
                          ("count / window median", "count / window median")):
            m = r["methods"][name]
            ref = res["evimo_eval_realised_fpr"][name]
            if name in ARMS:
                (fa, fas), (fc, fcs), (au, aus), (bs, _) = m["fa_static"], m["flag_candidate"], m["auc_candidate_vs_static"], m["fa_by_speed"]
                lines.append(f"| {lab} | {fa:.3f} ± {fas:.3f} | {bs[0]:.3f} | {bs[1]:.3f} | {bs[2]:.3f} | {fc:.3f} ± {fcs:.3f} | {au:.3f} ± {aus:.3f} | {ref:.3f} |")
            else:
                bs = m["fa_by_speed"]
                lines.append(f"| {lab} | {m['fa_static']:.3f} | {bs[0]:.3f} | {bs[1]:.3f} | {bs[2]:.3f} | {m['flag_candidate']:.3f} | {m['auc_candidate_vs_static']:.3f} | {ref:.3f} |")
        lines.append("")
    m = res["raw"]["methods"]["event count"]["n_by_speed"]
    lines += [f"Static patches per speed bin: {m}.", "", "**Feature gap, static patches** (median; share of M3ED samples outside EVIMO2 val's 1-99% range)", "",
              "| feature | EVIMO2 val median [p1, p99] | M3ED raw median (outside) | M3ED matched median (outside) |", "|---|---|---|---|"]
    for k, g in res["feature_gap"].items():
        lines.append(f"| {k} | {g['evimo_median']:.3g} [{g['evimo_p1_p99'][0]:.3g}, {g['evimo_p1_p99'][1]:.3g}] | "
                     f"{g['raw']['median']:.3g} ({g['raw']['outside']:.0%}) | {g['matched']['median']:.3g} ({g['matched']['outside']:.0%}) |")
    (OUT / "fa_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------- map
VOXEL = 0.5          # m; outdoor depth is 11-50 m (A1 used 3 cm at 1-3 m indoors)
SEG_FRAMES = 100     # 10 s at 10 Hz
MAP_VARIANT = "matched"


def segments(seq):
    """Non-overlapping 10 s blocks (GT frames) with semantics: the slowest (pre-takeoff hover), the slowest
    flying one (mean > 0.5 m/s), the median and the fastest."""
    fv, _ = frame_speed(seq)
    first = int(np.searchsorted(seq.frame_ts, seq.sem_ts[0] + 0.05))
    blocks = [np.arange(a, a + SEG_FRAMES) for a in range(first, len(seq.frame_ts) - SEG_FRAMES + 1, SEG_FRAMES)]
    mean = np.array([fv[b].mean() for b in blocks])
    order = np.argsort(mean)
    fly = [k for k in order if mean[k] > 0.5]
    return {"hover": blocks[order[0]], "slow": blocks[fly[0]], "median": blocks[order[len(order) // 2]], "fast": blocks[order[-1]]}


def classifier_flags(var=MAP_VARIANT):
    """{method: {frame i: patch flags [18, 32]}} at the EVIMO2-validation 2%-FPR threshold."""
    import phase1_lowfpr as lf
    import phase1_now as pn
    import phase1_train_v2 as v2
    from liquidmap.moving_now import IGNORE
    vl = pn.now_label(v2.VAL)
    vk = vl != IGNORE
    _, vd = evimo_ref()
    d = dict(np.load(CACHE / f"samples_{var}.npz"))
    meth = methods_on(d, vd)
    keep = [f"cfc_drop_s{sd}" for sd in SEEDS] + ["gru_drop_s0", "count / window median"]
    out = {}
    for name in keep:
        s, vs = meth[name]
        fl = s > lf.thr_at(vs[vk], vl[vk], VAL_FPR)
        per = {}
        for w in np.unique(d["window"]):
            m = d["window"] == w
            a = np.zeros(18 * 32, bool)
            a[d["patch"][m]] = fl[m]
            per[int(w)] = a.reshape(18, 32)
        out[name] = per
    return out


def run_segment(seq, frames, flags, keep_final=False):
    import grid_noisy_oracle as gn
    from liquidmap.grid import VoxelGrid, frame_voxels, metrics, neighbours, pixel_rays
    rays, u, v = pixel_rays(seq.K, seq.D, seq.width, seq.height, 1)
    pts = [seq.T_wc[frames][:, :3, 3]]
    for i in frames[::5]:
        dd = seq.depth_m(i)[v, u]
        T = seq.T_wc[i]
        pts.append(T[:3, 3] + (rays[dd > 0] @ T[:3, :3].T) * dd[dd > 0, None])
    pts = np.concatenate(pts)
    lo, hi = np.percentile(pts, 0.5, 0) - 1.0, np.percentile(pts, 99.5, 0) + 1.0
    up = np.ones((40, 40), bool)
    modes = {"none": lambda: VoxelGrid(lo, hi, VOXEL), "fixed_0.5s": lambda: VoxelGrid(lo, hi, VOXEL, half_life=0.5),
             "fixed_2s": lambda: VoxelGrid(lo, hi, VOXEL, half_life=2.0),
             "candidate": lambda: gn.NoisyOracleGrid(lo, hi, VOXEL, k=0), "candidate_k3": lambda: gn.NoisyOracleGrid(lo, hi, VOXEL, k=3)}
    modes |= {f"{k}_k3": (lambda: gn.NoisyOracleGrid(lo, hi, VOXEL, k=3)) for k in flags}
    grids = {m: f() for m, f in modes.items()}
    g0 = grids["none"]
    series = {m: [] for m in grids}
    t_start = seq.frame_ts[frames[0]]
    for i in frames:
        depth = seq.depth_m(i)
        cand = seq.candidate_mask(seq.frame_ts[i]) == 1
        T = seq.T_wc[i]
        t = seq.frame_ts[i] - t_start
        fv = frame_voxels(g0, depth, cand, T, rays, u, v)   # full lattice, so cur_mover covers every candidate pixel
        cur = neighbours(g0, fv["cur_mover"])
        h, inv, sel = gn.lattice_hits(g0, depth, T, rays, u, v)
        assert np.array_equal(h, fv["hit"])
        pix = {"candidate": cand} | {k: np.kron(f.get(int(i), np.zeros((18, 32), bool)), up) for k, f in flags.items()}
        for m, g in grids.items():
            if isinstance(g, gn.NoisyOracleGrid):
                key = "candidate" if m.startswith("candidate") else m.removesuffix("_k3")
                g.integrate(t, fv, gn.hit_flags(len(h), inv, sel, pix[key][v, u]))
            else:
                g.integrate(t, fv)
            series[m].append(metrics(g, fv, t, cur))
    summ = {m: {k: float(np.nanmean([x[k] for x in ss[10:]])) for k in ("ghost_ratio", "ghost", "occupied", "static_recall", "static_recall_unseen")}
            for m, ss in series.items()}   # skip the first second (empty map)
    info = {"grid_shape": list(g0.shape), "voxels": int(np.prod(g0.shape)), "lo": lo.tolist(), "hi": hi.tolist(),
            "travel_m": float(np.linalg.norm(np.diff(seq.T_wc[frames][:, :3, 3], axis=0), axis=1).sum()),
            "candidate_px_share": float(np.mean([(seq.candidate_mask(seq.frame_ts[i]) == 1).mean() for i in frames[::10]]))}
    final = {"grids": grids, "cur": cur, "traj": seq.T_wc[frames][:, :3, 3]} if keep_final else None
    return summ, series, info, final


def map_():
    from liquidmap.m3ed import Sequence
    seq = Sequence()
    fv, fw = frame_speed(seq)
    flags = classifier_flags()
    res = {}
    for name, frames in segments(seq).items():
        t0 = time.time()
        summ, series, info, final = run_segment(seq, frames, flags, keep_final=name == "fast")
        info |= {"frames": [int(frames[0]), int(frames[-1])], "t": [float(seq.frame_ts[frames[0]]), float(seq.frame_ts[frames[-1]])],
                 "v_mean": float(fv[frames].mean()), "v_max": float(fv[frames].max()), "w_mean": float(fw[frames].mean())}
        res[name] = {"summary": summ, "info": info, "series": {m: [x["ghost_ratio"] for x in s] for m, s in series.items()}}
        print(name, info["v_mean"], f"{time.time() - t0:.0f}s", {m: (round(s["ghost_ratio"], 3), round(s["static_recall_unseen"], 3)) for m, s in summ.items()}, flush=True)
        if final is not None:
            save_final(final, seq, frames)
        del final
    json.dump(res, open(OUT / "map.json", "w"), indent=1)
    map_table(res)


def save_final(final, seq, frames):
    """Top-down occupancy of the fast segment's final maps (for the figure)."""
    out = {"traj": final["traj"]}
    for m in ("none", "fixed_2s", "candidate_k3", "cfc_drop_s0_k3"):
        g = final["grids"][m]
        occ = np.flatnonzero(g.occupied())
        cur = np.zeros(len(g.L), bool)
        cur[final["cur"]] = True
        out[m + "|xyz"] = g.centers(occ)
        out[m + "|ghost"] = (g.mover & ~cur)[occ]
    np.savez_compressed(CACHE / "final_fast.npz", **out)


MAP_ROWS = [("none", "no decay"), ("fixed_0.5s", "fixed 0.5 s"), ("fixed_2s", "fixed 2 s (A1 pick)"),
            ("candidate", "candidate-oracle (semantics car/person, k0)"), ("candidate_k3", "candidate-oracle k3"),
            ("cfc", "CfC-k3 (cfc_drop now, 5 seeds)"), ("gru_drop_s0_k3", "GRU-k3 (gru_drop now, seed 0)"),
            ("count / window median_k3", "count/median-k3")]


def map_table(res):
    lines = ["| decay | " + " | ".join(f"{n}: ghost ratio / unseen static recall" for n in res) + " |", "|---" * (1 + len(res)) + "|"]
    for key, lab in MAP_ROWS:
        cells = []
        for n, r in res.items():
            s = r["summary"]
            if key == "cfc":
                g = [s[f"cfc_drop_s{sd}_k3"]["ghost_ratio"] for sd in SEEDS]
                rc = [s[f"cfc_drop_s{sd}_k3"]["static_recall_unseen"] for sd in SEEDS]
                cells.append(f"{np.mean(g):.3f} ± {np.std(g):.3f} / {np.mean(rc):.3f} ± {np.std(rc):.3f}")
            else:
                cells.append(f"{s[key]['ghost_ratio']:.3f} / {s[key]['static_recall_unseen']:.3f}")
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    lines += ["", "| segment | frames | speed mean / max (m/s) | ang. speed mean (deg/s) | travel (m) | grid | candidate pixel share |", "|---|---|---|---|---|---|---|"]
    for n, r in res.items():
        i = r["info"]
        lines.append(f"| {n} | {i['frames'][0]}-{i['frames'][1]} | {i['v_mean']:.2f} / {i['v_max']:.2f} | {i['w_mean']:.1f} | {i['travel_m']:.0f} | "
                     f"{'x'.join(map(str, i['grid_shape']))} @ {VOXEL} m | {i['candidate_px_share']:.4f} |")
    (OUT / "map_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------- figure
def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from liquidmap.m3ed import Sequence
    seq = Sequence()
    fv, _ = frame_speed(seq)
    segs = segments(seq)
    flags = classifier_flags()["cfc_drop_s0"]
    d = dict(np.load(CACHE / f"samples_{MAP_VARIANT}.npz"))
    st = d["label"] == 0
    wins = np.unique(d["window"])
    fa_w = np.array([np.mean([flags[w].ravel()[q] for q in d["patch"][(d["window"] == w) & st]]) if ((d["window"] == w) & st).any() else np.nan
                     for w in wins])
    fig, ax = plt.subplots(2, 3, figsize=(19, 10))
    # (a) events of the fastest window + semantics candidates + CfC flags
    i = int(segs["fast"][np.argmax(fv[segs["fast"]])])
    t, x, y, p = seq.events(seq.frame_ts[i] - 0.05, seq.frame_ts[i])
    img = np.zeros((seq.height // DS, seq.width // DS))
    np.add.at(img, (y // DS, x // DS), 1)
    a = ax[0, 0]
    a.imshow(np.log1p(img), cmap="gray")
    cand = seq.candidate_mask(seq.frame_ts[i] - 0.025)[::DS, ::DS] == 1
    a.imshow(np.ma.masked_where(~cand, cand), cmap="cool", alpha=0.6)
    for q in np.flatnonzero(flags.get(i, np.zeros((18, 32), bool)).ravel()):
        r, c = divmod(q, 32)
        a.add_patch(plt.Rectangle((c * 20 - 0.5, r * 20 - 0.5), 20, 20, fill=False, ec="red", lw=1.5))
    a.set_title(f"(a) 50 ms of events at {fv[i]:.1f} m/s ({len(t) / 1e6:.1f} M events, binned 640x360)\n"
                "cyan = semantics car/person, red = CfC flags at EVIMO2 2% thr", fontsize=10)
    a.axis("off")
    # (b) score distributions
    z = np.load(CACHE / "fa_dists.npz")
    a = ax[0, 1]
    for var, c in (("raw", "tab:orange"), ("matched", "tab:blue")):
        a.hist(z[f"{var}|cfc_drop_s0|m3ed"], 80, density=True, histtype="step", color=c, lw=1.5, label=f"M3ED static, {var}")
    a.hist(z["raw|cfc_drop_s0|evimo"], 80, density=True, histtype="step", color="k", lw=1.5, label="EVIMO2 val static")
    a.axvline(float(z["raw|cfc_drop_s0|thr"]), color="r", ls="--", label="EVIMO2 val 2% FPR thr")
    a.set_xlabel("CfC logit (cfc_drop now-trained, seed 0)")
    a.legend(fontsize=8)
    a.set_title("(b) static-patch score distributions", fontsize=10)
    # (c) speed and per-window static false alarms over the flight
    a = ax[0, 2]
    a.plot(seq.frame_ts - seq.frame_ts[0], fv, color="0.4", label="speed (m/s)")
    for n, b in segs.items():
        a.axvspan(seq.frame_ts[b[0]] - seq.frame_ts[0], seq.frame_ts[b[-1]] - seq.frame_ts[0], color={"hover": "b", "slow": "g", "median": "y", "fast": "r"}[n], alpha=0.15)
    a2 = a.twinx()
    a2.plot(seq.frame_ts[wins] - seq.frame_ts[0], fa_w, ".", ms=3, color="tab:red", label="CfC FA per window")
    a2.set_ylabel("share of static patches flagged", color="tab:red")
    a.set_xlabel("time (s)")
    a.set_ylabel("speed (m/s)")
    a.set_title("(c) speed and CfC false alarms per window (shaded: map segments)", fontsize=10)
    # (d-f) map slices, fast segment
    f = np.load(CACHE / "final_fast.npz")
    tr = f["traj"]
    for a, m, lab in ((ax[1, 0], "none", "no decay"), (ax[1, 1], "candidate_k3", "candidate-oracle k3"), (ax[1, 2], "cfc_drop_s0_k3", "CfC-k3 (seed 0)")):
        xyz, gh = f[m + "|xyz"], f[m + "|ghost"]
        a.scatter(xyz[~gh, 0], xyz[~gh, 2], s=0.3, c=xyz[~gh, 1], cmap="viridis")
        a.scatter(xyz[gh, 0], xyz[gh, 2], s=1.5, c="red")
        a.plot(tr[:, 0], tr[:, 2], "k-", lw=1)
        a.set_aspect("equal")
        a.set_title(f"({'def'[[ax[1, 0], ax[1, 1], ax[1, 2]].index(a)]}) fast segment final map, {lab}: {len(xyz)} occupied, "
                    f"{gh.sum()} ghost (red)", fontsize=10)
        a.set_xlabel("x (m, C0 frame)")
        a.set_ylabel("z (m)")
    plt.tight_layout()
    plt.savefig(OUT / "m3ed_events_and_map.png", dpi=90)
    print("saved", OUT / "m3ed_events_and_map.png")
if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "download":
        download()
    elif mode == "check":
        from liquidmap.m3ed import Sequence, self_check
        print(self_check(Sequence()), "ok")
    else:
        globals()[{"map": "map_"}.get(mode, mode)]()
