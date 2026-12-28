"""Phase 1 learned-model data: per (50 ms window, 20x20 patch) sample = a sequence of event packets.

Evaluation unit (docs/PLAN.md, shared with A3's baselines): 50 ms non-overlapping windows, 20x20 px
patches, drop events labelled -1, keep patches with >= 20 labelled events, label = 1 if >= 50% of
the labelled events are movers. Labels always come from the full (undropped) events; the drop-rate
stress test only thins what the model sees.

Per packet (PACKET events in time order, at most MAX_PACKETS packets) the features are:
 0 log1p(gap ms since previous packet; first packet: since window start)
 1 ON fraction
 2-3 mean x, y offset within the patch (scaled to [-0.5, 0.5])
 4 spatial spread (rms distance from packet centroid / patch size)
 5-7 gyro in the camera frame (rad/s) at the packet time
 8-9 rotational optical flow the gyro predicts at the patch centre (px/ms, from K)
 10-11 observed centroid displacement / dt vs the previous packet (px/ms, clipped)
"""

from pathlib import Path

import numpy as np

from liquidmap.evimo import Sequence, list_sequences
# A3's fixed event slicing (evimo.Sequence.event_range skips/crashes when t[0] != 0) and gyro calibration,
# so both workstreams score the same patches.
from liquidmap.phase1_baselines import IMU_DT, R_CI, events, window_bounds

WINDOW_S, PATCH, MIN_EVENTS = 0.05, 20, 20
PACKET, MAX_PACKETS = 8, 64
N_FEAT = 12
DROP_RATES = (0.0, 0.25, 0.5, 0.75, 0.9)
CACHE = Path("D:/datasets/liquidmap_cache/phase1")
CAMERA_MOVING_M = 0.4
VAL_SEQ = "scene15_dyn_test_03_000000"   # held-out train sequence: camera travels 0.50 m, two movers
TRAIN_MAX_NEG = 12000                    # static patches kept per train sequence (validation keeps all)



def camera_travel_m(seq):
    """Max displacement of the camera from its start (m), NOT path length. The map scripts (gt_grid, event_grid,
    sim_eval, m3ed_eval) report "camera travel" as path length; see results/audit_a/README.md (AUDIT bug 2).
    PLAN.md's "travel > 0.4 m" subset is defined on this displacement."""
    pos = np.array([f.T_wc[:3, 3] for f in seq.frames])
    return float(np.linalg.norm(pos - pos[0], axis=1).max())


def rot_flow(K, cx_px, cy_px, w):
    """Rotational image flow (px/s) at pixel (cx_px, cy_px) for camera angular velocity w [..., 3]."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u, v = (cx_px - cx) / fx, (cy_px - cy) / fy
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    du = u * v * wx - (1 + u * u) * wy + v * wz
    dv = (1 + v * v) * wx - u * v * wy - u * wz
    return np.stack([fx * du, fy * dv], -1)


def window_patches(seq, t0, t, x, y, lab):
    """Yield (patch id, event indices in time order, label) for patches passing the label rule."""
    pid = (y // PATCH) * (seq.width // PATCH) + x // PATCH
    order = np.argsort(pid, kind="stable")
    ids, starts = np.unique(pid[order], return_index=True)
    ends = np.append(starts[1:], len(order))
    for k, a, b in zip(ids, starts, ends):
        idx = order[a:b]
        l = lab[idx]
        l = l[l >= 0]
        if len(l) >= MIN_EVENTS:
            yield int(k), idx, int(l.mean() >= 0.5)


def packetise(seq, t0, t, x, y, p, px0, py0, gyro_cam):
    """Feature tensor [MAX_PACKETS, N_FEAT] (zero padded), number of packets, for one patch's events."""
    out = np.zeros((MAX_PACKETS, N_FEAT), np.float32)
    n = len(t)
    if n == 0:
        return out, 0
    if n > PACKET * MAX_PACKETS:  # shortcut: evenly spaced subsample; the readout still gets the true count
        keep = np.linspace(0, n - 1, PACKET * MAX_PACKETS).astype(int)
        t, x, y, p = t[keep], x[keep], y[keep], p[keep]
        n = len(t)
    m = (n + PACKET - 1) // PACKET
    bounds = np.arange(m) * PACKET
    cnt = np.diff(np.append(bounds, n))
    tm = np.add.reduceat(t, bounds) / cnt
    xm = np.add.reduceat(x.astype(np.float64), bounds) / cnt
    ym = np.add.reduceat(y.astype(np.float64), bounds) / cnt
    on = np.add.reduceat((p > 0).astype(np.float64), bounds) / cnt
    pk = np.repeat(np.arange(m), cnt)
    spread = np.sqrt(np.add.reduceat((x - xm[pk]) ** 2 + (y - ym[pk]) ** 2, bounds) / cnt)
    tprev = np.append(t0, tm[:-1])
    gap_ms = (tm - tprev) * 1000.0
    g = gyro_cam(tm)
    flow = rot_flow(seq.K, px0 + PATCH / 2, py0 + PATCH / 2, g) / 1000.0
    dt_ms = np.maximum(gap_ms, 0.05)
    vx = np.diff(xm, prepend=xm[0]) / dt_ms
    vy = np.diff(ym, prepend=ym[0]) / dt_ms
    out[:m, 0] = np.log1p(gap_ms)
    out[:m, 1] = on
    out[:m, 2] = (xm - px0) / PATCH - 0.5
    out[:m, 3] = (ym - py0) / PATCH - 0.5
    out[:m, 4] = spread / PATCH
    out[:m, 5:8] = g
    out[:m, 8:10] = flow
    out[:m, 10] = np.clip(vx, -5, 5)
    out[:m, 11] = np.clip(vy, -5, 5)
    return out, m


def build_sequence(path, drop_rates=DROP_RATES, max_neg=None, seed=0):
    """Build samples for one sequence at each drop rate. Returns dict of arrays (see cache keys).

    max_neg: keep at most this many static patches (random, fixed seed); movers are all kept.
    The same per-event uniform draw is used for every drop rate, so drops are nested.
    """
    seq = Sequence(path)
    # my own Kabsch fit gave R ~= diag(-1, -1, 1), matching A3's R_CI; A3 also found the gyro leads by 25 ms
    gyro_cam = lambda tt: seq.gyro_at(tt + IMU_DT) @ R_CI.T
    gx = seq.width // PATCH
    feats = {r: [] for r in drop_rates}
    npk = {r: [] for r in drop_rates}
    cnt = {r: [] for r in drop_rates}
    labels, win, pids = [], [], []
    for w, (t0, t1) in enumerate(window_bounds(seq, WINDOW_S)):
        t, x, y, p = events(seq, t0, t1)
        if len(t):
            lab = seq.event_labels(t, x, y)
            u = np.random.default_rng([seed, w]).random(len(t))
            for k, idx, label in window_patches(seq, t0, t, x, y, lab):
                px0, py0 = (k % gx) * PATCH, (k // gx) * PATCH
                labels.append(label); win.append(w); pids.append(k)
                for r in drop_rates:
                    sub = idx[u[idx] >= r]
                    f, m = packetise(seq, t0, t[sub], x[sub], y[sub], p[sub], px0, py0, gyro_cam)
                    feats[r].append(f.astype(np.float16)); npk[r].append(m); cnt[r].append(len(sub))
    labels = np.array(labels, np.int8)
    keep = np.arange(len(labels))
    if max_neg is not None:
        neg = np.flatnonzero(labels == 0)
        if len(neg) > max_neg:
            neg = np.random.default_rng(seed).choice(neg, max_neg, replace=False)
        keep = np.sort(np.concatenate([np.flatnonzero(labels == 1), neg]))
    out = {"label": labels[keep], "window": np.array(win)[keep], "patch": np.array(pids)[keep],
           "travel_m": camera_travel_m(seq)}
    for r in drop_rates:
        tag = f"{int(round(r * 100)):02d}"
        out[f"x_{tag}"] = np.stack(feats[r])[keep] if feats[r] else np.zeros((0, MAX_PACKETS, N_FEAT), np.float16)
        out[f"n_{tag}"] = np.array(npk[r], np.int16)[keep]
        out[f"count_{tag}"] = np.array(cnt[r], np.int32)[keep]
    return out


def cache_path(split, name):
    return CACHE / split / f"{name}.npz"


def load_or_build(split, path, **kw):
    f = cache_path(split, Path(path).name)
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **build_sequence(path, **kw))
    return dict(np.load(f))


def _build_one(args):
    split, path, kw = args
    load_or_build(split, path, **kw)
    return Path(path).name


def train_kw(path):
    return {} if Path(path).name == VAL_SEQ else {"max_neg": TRAIN_MAX_NEG}


def build_all(workers=4):
    from multiprocessing import Pool
    jobs = [("train", p, train_kw(p)) for p in list_sequences("train")]
    jobs += [("eval", p, {}) for p in list_sequences("eval")]
    jobs = [j for j in jobs if not cache_path(j[0], Path(j[1]).name).exists()]
    with Pool(workers) as pool:
        for name in pool.imap_unordered(_build_one, jobs):
            print("built", name, flush=True)


if __name__ == "__main__":
    build_all()
