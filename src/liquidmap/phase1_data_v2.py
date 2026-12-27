"""Phase 1 round 2 data: round-1 packet sequences + per-window context features (moving-camera protocol).

Each sample = one labelled (50 ms window, 20x20 patch), same unit and label rule as round 1. The packet
sequence is round 1's (phase1_data.packetise, 12 features, uneven gaps kept for the CfC). New: a context
vector per patch, computed only from the events the model sees (after drop), comparing the patch with
the rest of its window:

 0 log1p(count) - window median of log1p(count)         (reference set: patches with >= REF_MIN events)
 1 log(count / window mean count)
 2 imu_resid - window median   (A3's imu_resid: log sharpness gain of the gyro rotation warp, R_CI/IMU_DT)
 3 log sharpness gain of the best residual translation on top of the IMU warp - window median
 4 |f - f_med| / (median_ref |f - f_med| + 30 px/s): the patch's residual flow f (best translation
   after the IMU warp) against the window's median residual flow (translational ego-motion, roughly)
 5 |f| / (median_ref |f| + 30)
 6 log1p(count)  (raw)
 7 |IMU-predicted rotational flow| at the patch centre (px/ms): how much ego-rotation there is
"""

from pathlib import Path

import numpy as np

from liquidmap.evimo import Sequence
from liquidmap.phase1_baselines import (IMU_DT, PATCH, R_CI, events, patch_sharpness, to_pix,
                                        undistort_lut, warp_rotation, window_bounds)
from liquidmap.phase1_data import (MAX_PACKETS, N_FEAT, WINDOW_S, camera_travel_m, packetise, rot_flow,
                                   window_patches)

DATA = Path("D:/datasets/evimo2/npz/left_camera")
CACHE = Path("D:/datasets/liquidmap_cache/phase1_v2")
MOVING_TRAIN = ["imo/train/scene13_dyn_test_01_000000", "imo/train/scene13_dyn_test_02_000000",
                "imo/train/scene14_dyn_test_00_000000", "imo/train/scene14_dyn_test_01_000000",
                "imo/train/scene15_dyn_test_03_000000", "imo_ll/train/scene16_d_dyn_test_00_000000",
                "imo_ll/train/scene16_d_dyn_test_02_000000"]
MOVING_EVAL = ["imo/eval/scene13_dyn_test_05_000000", "imo_ll/eval/scene16_d_dyn_test_01_000001",
               "imo_ll/eval/scene16_d_dyn_test_04_000000"]
# optional extra training data: the train sequences whose camera barely moves (not in the protocol lists)
STATIC_TRAIN = ["imo/train/scene13_dyn_test_03_000000", "imo/train/scene14_dyn_test_02_000000",
                "imo/train/scene15_dyn_test_00_000000", "imo/train/scene15_dyn_test_04_000000",
                "imo/train/scene15_dyn_test_06_000000", "imo/train/scene6_dyn_train_03_000000",
                "imo_ll/train/scene16_d_dyn_test_03_000000"]
DROP_RATES = (0.0, 0.25, 0.5, 0.75, 0.9)
N_CTX = 8
CTX_NAMES = ["count_rel_median", "count_rel_mean", "imu_resid_rel", "flow_gain_rel", "flow_dev_rel",
             "flow_mag_rel", "log_count", "rot_flow_mag"]
REF_MIN = 3          # patches with at least this many seen events form the window's reference set
CAP = 300            # events per patch used for sharpness (A3's per_patch_cap)
_g = np.arange(-600, 601, 150.0)   # A3's residual-flow grid (px/s)
FLOW_GRID = np.stack(np.meshgrid(_g, _g), -1).reshape(-1, 2)


def tag(r):
    return f"{int(round(r * 100)):02d}"


def window_context(seq, t, x, y, w_imu, rng):
    """[n_patches_total, N_CTX] context for every patch of one window from the seen events (t, x, y)."""
    nc = seq.width // PATCH
    n_all = nc * (seq.height // PATCH)
    pid_all = (y // PATCH) * nc + x // PATCH
    count = np.bincount(pid_all, minlength=n_all).astype(np.float64)
    ctx = np.zeros((n_all, N_CTX))
    ctx[:, 6] = np.log1p(count)
    cy, cx = np.divmod(np.arange(n_all), nc)
    ctx[:, 7] = np.linalg.norm(rot_flow(seq.K, cx * PATCH + PATCH / 2, cy * PATCH + PATCH / 2, w_imu[None]), axis=1) / 1000
    ref = count >= REF_MIN
    if ref.sum() < 2:
        return ctx
    lc = np.log1p(count)
    ctx[:, 0] = lc - np.median(lc[ref])
    ctx[:, 1] = np.log(np.maximum(count, 0.5) / count[ref].mean())

    # sharpness on at most CAP random events per patch (A3's trick), patches remapped to a compact range
    perm = rng.permutation(len(t))
    o = perm[np.argsort(pid_all[perm], kind="stable")]
    first = np.searchsorted(pid_all[o], pid_all[o])
    keep = np.sort(o[np.arange(len(o)) - first < CAP])
    t, x, y, pid_all = t[keep], x[keep], y[keep], pid_all[keep]
    present, comp = np.unique(pid_all, return_inverse=True)
    n_p = len(present)
    lut = undistort_lut(seq)
    bearing = np.concatenate([lut[y, x], np.ones((len(t), 1))], 1)
    dt = t - 0.5 * (t[0] + t[-1])
    s_raw = patch_sharpness(np.stack([x, y], 1).astype(np.float64), comp, n_p)
    uv = to_pix(warp_rotation(bearing, dt, w_imu), seq.K)
    s_imu = patch_sharpness(uv, comp, n_p)
    best, f_best = s_imu.copy(), np.zeros((n_p, 2))
    for f in FLOW_GRID:
        s = patch_sharpness(uv + dt[:, None] * f[None], comp, n_p)
        better = s > best
        best[better], f_best[better] = s[better], f
    r = ref[present]
    resid, gain = np.log(s_imu / s_raw), np.log(best / s_imu)
    f_med = np.median(f_best[r], 0)
    dev = np.linalg.norm(f_best - f_med, axis=1)
    mag = np.linalg.norm(f_best, axis=1)
    ctx[present, 2] = resid - np.median(resid[r])
    ctx[present, 3] = gain - np.median(gain[r])
    ctx[present, 4] = dev / (np.median(dev[r]) + 30)
    ctx[present, 5] = mag / (np.median(mag[r]) + 30)
    return ctx


def build(rel, rate, seed=0):
    """Samples of one sequence at one drop rate. Same per-event uniform draw as round 1 (nested drops)."""
    seq = Sequence(DATA / rel)
    gyro_cam = lambda tt: seq.gyro_at(tt + IMU_DT) @ R_CI.T
    gx = seq.width // PATCH
    X, N, C, CTX, Y, W, P = [], [], [], [], [], [], []
    for w, (t0, t1) in enumerate(window_bounds(seq, WINDOW_S)):
        t, x, y, p = events(seq, t0, t1)
        if not len(t):
            continue
        lab = seq.event_labels(t, x, y)
        u = np.random.default_rng([seed, w]).random(len(t))
        pats = list(window_patches(seq, t0, t, x, y, lab))
        if not pats:
            continue
        seen = u >= rate
        w_imu = gyro_cam(np.array([0.5 * (t0 + t1)]))[0]
        ctx = window_context(seq, t[seen], x[seen], y[seen], w_imu, np.random.default_rng([seed, w, 1])) \
            if seen.sum() > 1 else np.zeros((gx * (seq.height // PATCH), N_CTX))
        for k, idx, label in pats:
            sub = idx[seen[idx]]
            f, m = packetise(seq, t0, t[sub], x[sub], y[sub], p[sub], (k % gx) * PATCH, (k // gx) * PATCH, gyro_cam)
            X.append(f.astype(np.float16)); N.append(m); C.append(len(sub)); CTX.append(ctx[k])
            Y.append(label); W.append(w); P.append(k)
    return {"x": np.stack(X) if X else np.zeros((0, MAX_PACKETS, N_FEAT), np.float16),
            "n": np.array(N, np.int16), "count": np.array(C, np.int32),
            "ctx": np.array(CTX, np.float32).reshape(-1, N_CTX), "label": np.array(Y, np.int8),
            "window": np.array(W, np.int32), "patch": np.array(P, np.int16), "travel_m": camera_travel_m(seq)}


def build_grid(rel, rate, seed=0):
    """Round 3: context of EVERY patch in every window, [n_windows, 768, N_CTX] float16, from the seen events.
    Same draws as build(), so rows for labelled patches equal build()'s ctx. Used for temporal features."""
    seq = Sequence(DATA / rel)
    gyro_cam = lambda tt: seq.gyro_at(tt + IMU_DT) @ R_CI.T
    wb = window_bounds(seq, WINDOW_S)
    n_all = (seq.width // PATCH) * (seq.height // PATCH)
    out = np.zeros((len(wb), n_all, N_CTX), np.float16)
    for w, (t0, t1) in enumerate(wb):
        t, x, y, p = events(seq, t0, t1)
        seen = np.random.default_rng([seed, w]).random(len(t)) >= rate
        if seen.sum() > 1:
            w_imu = gyro_cam(np.array([0.5 * (t0 + t1)]))[0]
            out[w] = window_context(seq, t[seen], x[seen], y[seen], w_imu, np.random.default_rng([seed, w, 1]))
    return out


def load_grid(rel, rate):
    f = CACHE / "grid" / f"{rel.replace('/', '__')}__{tag(rate)}.npy"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, build_grid(rel, rate))
    return np.load(f)


def _grid_job(a):
    load_grid(*a)
    return a


def build_grids(workers=10):
    from multiprocessing import Pool
    jobs = [(r, d) for r in MOVING_TRAIN + MOVING_EVAL for d in DROP_RATES]
    # biggest first so the pool finishes together
    jobs.sort(key=lambda j: -Sequence(DATA / j[0]).t.shape[0])
    with Pool(workers) as pool:
        for j in pool.imap_unordered(_grid_job, jobs):
            print("grid", j, flush=True)


def cache_file(rel, rate):
    return CACHE / f"{rel.replace('/', '__')}__{tag(rate)}.npz"


def load(rel, rate):
    f = cache_file(rel, rate)
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **build(rel, rate))
    return dict(np.load(f))


def _job(a):
    load(*a)
    return a


def build_all(workers=8, train_drop=False):
    """Train sequences at drop 0 (train_drop: moving-train at every drop rate too); eval at every drop rate."""
    from multiprocessing import Pool
    jobs = [(r, 0.0) for r in MOVING_TRAIN + STATIC_TRAIN] + [(r, d) for r in MOVING_EVAL for d in DROP_RATES]
    jobs += [(r, d) for r in MOVING_TRAIN for d in DROP_RATES] if train_drop else []
    jobs = [j for j in jobs if not cache_file(*j).exists()]
    with Pool(workers) as pool:
        for j in pool.imap_unordered(_job, jobs):
            print("built", j, flush=True)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["check"]:  # self-check on a short slice: labels match A3's evaluation unit
        from liquidmap.phase1_baselines import patch_labels
        seq = Sequence(DATA / MOVING_EVAL[1])
        t0, t1 = window_bounds(seq)[10]
        t, x, y, p = events(seq, t0, t1)
        pid, lab, _ = patch_labels(x, y, seq.event_labels(t, x, y))
        mine = [(k, l) for k, _, l in window_patches(seq, t0, t, x, y, seq.event_labels(t, x, y))]
        assert mine == list(zip(pid.tolist(), lab.tolist())), (mine, pid, lab)
        ctx = window_context(seq, t, x, y, np.array([0.1, -0.3, 0.05]), np.random.default_rng(0))
        assert ctx.shape == (768, N_CTX) and np.isfinite(ctx).all()
        print("ok", len(mine), "patches; ctx of first:", ctx[pid[0]].round(2) if len(pid) else None)
    elif sys.argv[1:] == ["grids"]:
        build_grids()
    else:
        build_all(train_drop=sys.argv[1:] == ["train_drop"])
