"""Phase 1 common evaluation unit + non-learned mover-vs-ego-motion baselines.

Common evaluation unit (docs/PLAN.md, shared with A4 -- keep these signatures stable):
- windows: 50 ms, non-overlapping, starting at the sequence's first event (`window_bounds`).
- patches: 20x20 px cells (24 rows x 32 cols on 640x480).
- label: drop events labelled -1; keep patches with >= 20 labelled events; label = 1 if >= 50% of the
  labelled events are movers, else 0.

    from liquidmap.phase1_baselines import iter_patch_labels, window_bounds, patch_labels
    pl = iter_patch_labels(seq)       # dict of equal-length arrays: win, row, col, label, n_lab
    t0, t1 = window_bounds(seq)[k]    # time span of window k
    t, x, y, p = events(seq, t0, t1)  # use this, NOT seq.events (loader bug, see events())
    lab = seq.event_labels(t, x, y)
    roc_auc(score, label); best_threshold(score, label) -> (thr, iou); iou_at_threshold(score, label, thr)

Baselines (each gives a per-patch score, higher = more likely mover):
- count:      number of events in the patch.
- imu_blur:   blur of the patch's events after rotation-only warp using the gyro (rotated into the
              camera frame by R_CI below).
- cmax_blur / cmax_gain: contrast maximisation (Gallego et al. 2018) of a global 3-DoF rotation per
              window (init from the gyro); blur under the global warp, and the sharpness gain a per-patch
              residual translation buys over the global warp.
- gt6dof_blur: PRIVILEGED upper bound -- warp with GT camera velocity + GT depth (full 6-DoF).
"""

import numpy as np
from scipy.optimize import minimize

WINDOW_S, PATCH, MIN_EVENTS = 0.05, 20, 20

# IMU -> camera rotation (camera_vec = R_CI @ imu_vec): ~180 deg about z (x, y flipped). Procrustes fit
# of the gyro against GT camera angular velocity (finite differences of Vicon poses), 1211 train frame
# pairs with |w| > 0.3 rad/s; residual 0.07 rad/s rms vs 0.73 rad/s signal (1.31 with identity).
R_CI = np.array([[-0.9999, 0.0109, 0.0064],
                 [-0.0109, -0.9999, -0.0068],
                 [0.0063, -0.0069, 1.0]])
# The gyro leads: true angular velocity at event time t is gyro_at(t + IMU_DT). Both the Vicon fit and
# the IMU-warped IWE variance on train events peak at -25 ms.
IMU_DT = -0.025


# ---------------------------------------------------------------- common evaluation unit
def events(seq, t0, t1):
    """Like Sequence.events, but correct: the coarse `index` is relative to the first event time, not t=0.

    evimo.Sequence.event_range assumes index[i] ~ t = i * discretization, which skips the first events
    of a window (~1.7 bins off for sequences starting at 16.7 ms, crashes for one starting at 2.25 s).
    Here the index only brackets the search and the bracket is checked, falling back to a full search.
    """
    d, n_idx, n = seq.discretization, len(seq.index), len(seq.t)
    base = float(seq.t[0])

    def find(tq):
        i = int((tq - base) / d)
        lo, hi = max(i - 2, 0), i + 3
        a0 = int(seq.index[min(lo, n_idx - 1)])
        b0 = int(seq.index[hi]) if hi < n_idx else n
        if (a0 == 0 or seq.t[a0 - 1] < tq) and (b0 == n or seq.t[b0] >= tq):
            return a0 + int(np.searchsorted(seq.t[a0:b0], tq))
        return int(np.searchsorted(seq.t, tq))  # bracket failed

    a, b = find(t0), find(t1)
    p = seq.p[a:b].astype(np.int8).ravel()
    return (np.asarray(seq.t[a:b], np.float64).ravel(), seq.xy[a:b, 0].astype(np.int32),
            seq.xy[a:b, 1].astype(np.int32), 2 * p - 1)


def window_bounds(seq, window_s=WINDOW_S):
    """[n_windows, 2] (t0, t1) of the non-overlapping windows; a trailing partial window is dropped."""
    t_first, t_last = float(seq.t[0]), float(seq.t[-1])
    n = int((t_last - t_first) // window_s)
    t0 = t_first + window_s * np.arange(n)
    return np.stack([t0, t0 + window_s], 1)


def patch_labels(x, y, lab, patch=PATCH, min_events=MIN_EVENTS, width=640, height=480):
    """Label the patches of one window from per-event labels (1 mover, 0 static, -1 ignore).

    Returns (pid, label, n_lab): flat patch ids (row * (width // patch) + col) of kept patches, their
    0/1 labels and their labelled-event counts.
    """
    nc = width // patch
    keep = lab >= 0
    pid_ev = (y[keep] // patch) * nc + x[keep] // patch
    n_pat = nc * (height // patch)
    n_lab = np.bincount(pid_ev, minlength=n_pat)
    n_mov = np.bincount(pid_ev, weights=lab[keep].astype(np.float64), minlength=n_pat)
    pid = np.flatnonzero(n_lab >= min_events)
    return pid, (2 * n_mov[pid] >= n_lab[pid]).astype(np.int8), n_lab[pid]


def iter_patch_labels(seq, window_s=WINDOW_S, patch=PATCH, min_events=MIN_EVENTS):
    """The Phase 1 evaluation unit for one sequence: every labelled patch of every window.

    Returns a dict of equal-length arrays: win (window index into window_bounds), row, col,
    label (0/1), n_lab (labelled events in the patch).
    """
    out = {k: [] for k in ("win", "row", "col", "label", "n_lab")}
    nc = seq.width // patch
    for k, (t0, t1) in enumerate(window_bounds(seq, window_s)):
        t, x, y, _ = events(seq, t0, t1)
        pid, label, n_lab = patch_labels(x, y, seq.event_labels(t, x, y), patch, min_events,
                                         seq.width, seq.height)
        out["win"].append(np.full(len(pid), k))
        out["row"].append(pid // nc)
        out["col"].append(pid % nc)
        out["label"].append(label)
        out["n_lab"].append(n_lab)
    return {k: np.concatenate(v) if v else np.zeros(0, int) for k, v in out.items()}


def roc_auc(score, label):
    """ROC AUC via the rank-sum (Mann-Whitney) formula, ties get average ranks. nan if one class."""
    score, label = np.asarray(score, np.float64), np.asarray(label).astype(bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s))
    # average rank over tie groups
    edges = np.flatnonzero(np.r_[True, s[1:] != s[:-1], True])
    for a, b in zip(edges[:-1], edges[1:]):
        ranks[a:b] = 0.5 * (a + b - 1) + 1
    r = np.empty(len(s))
    r[order] = ranks
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def iou_at_threshold(scores, labels, thr, weight=None):
    """Mover IoU = TP / (TP + FP + FN) predicting mover where score >= thr.

    Patch level: labels 0/1, weight None. Event level from patches: labels = mover share of the patch's
    labelled events, weight = labelled events per patch (each event inherits its patch's score).
    """
    s, l = np.asarray(scores, np.float64), np.asarray(labels, np.float64)
    w = np.ones_like(l) if weight is None else np.asarray(weight, np.float64)
    pred = s >= thr
    tp, fp, fn = (w * l * pred).sum(), (w * (1 - l) * pred).sum(), (w * l * ~pred).sum()
    return float(tp / max(tp + fp + fn, 1e-12))


def best_threshold(scores, labels, weight=None):
    """(thr, iou) maximising iou_at_threshold over every distinct score value (O(N log N))."""
    s, l = np.asarray(scores, np.float64), np.asarray(labels, np.float64)
    w = np.ones_like(l) if weight is None else np.asarray(weight, np.float64)
    o = np.argsort(-s, kind="mergesort")
    s, pos, neg = s[o], (w * l)[o], (w * (1 - l))[o]
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    last = np.r_[s[1:] != s[:-1], True]  # predict mover for everything with score >= s[i]
    iou = tp / np.maximum(pos.sum() + fp, 1e-12)  # tp + fp + fn = total positives + fp
    iou = np.where(last, iou, -1)
    i = int(np.argmax(iou))
    return float(s[i]), float(iou[i])


# ---------------------------------------------------------------- geometry
_undist_cache = {}


def undistort_lut(seq):
    """[H, W, 2] normalised (undistorted) coordinates for every pixel (radtan k1 k2 p1 p2, iterative)."""
    key = (seq.K.tobytes(), seq.D.tobytes())
    if key not in _undist_cache:
        K, D = seq.K, np.r_[seq.D.ravel(), np.zeros(5)][:5]
        k1, k2, p1, p2, k3 = D
        v, u = np.mgrid[0:seq.height, 0:seq.width].astype(np.float64)
        xd, yd = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
        x, y = xd.copy(), yd.copy()
        for _ in range(20):
            r2 = x * x + y * y
            rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
            dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
            x, y = (xd - dx) / rad, (yd - dy) / rad
        _undist_cache[key] = np.stack([x, y], -1)
    return _undist_cache[key]


def rodrigues_rotate(b, rv):
    """Rotate vectors b [N,3] by rotation vectors rv [N,3] (axis * angle)."""
    th = np.linalg.norm(rv, axis=1, keepdims=True)
    k = rv / np.maximum(th, 1e-12)
    c, s = np.cos(th), np.sin(th)
    return b * c + np.cross(k, b) * s + k * np.sum(k * b, 1, keepdims=True) * (1 - c)


def warp_rotation(bearing, dt, w):
    """Pixel coords at t_ref of events with bearings [N,3] at t = t_ref + dt, camera ang. vel. w (cam frame).

    Static point: b(t_ref) = exp(w * dt) b(t)  (camera -> world rotation R(t) = R(t_ref) exp(w dt)).
    Returns normalised image coords [N,2] (multiply by K outside).
    """
    b = rodrigues_rotate(bearing, dt[:, None] * w[None, :])
    return b[:, :2] / b[:, 2:3]


def to_pix(xn, K):
    return np.stack([K[0, 0] * xn[:, 0] + K[0, 2], K[1, 1] * xn[:, 1] + K[1, 2]], 1)


def iwe(uv, width, height, sigma=1.0):
    """Image of warped events: bilinear voting, optional Gaussian blur."""
    img = np.zeros(height * width)
    u, v = uv[:, 0], uv[:, 1]
    u0, v0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    fu, fv = u - u0, v - v0
    for du, dv, wgt in ((0, 0, (1 - fu) * (1 - fv)), (1, 0, fu * (1 - fv)),
                        (0, 1, (1 - fu) * fv), (1, 1, fu * fv)):
        uu, vv = u0 + du, v0 + dv
        ok = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
        img += np.bincount(vv[ok] * width + uu[ok], weights=wgt[ok], minlength=height * width)
    img = img.reshape(height, width)
    if sigma:
        from scipy.ndimage import gaussian_filter
        img = gaussian_filter(img, sigma)
    return img


# ---------------------------------------------------------------- per-patch scores
def patch_sharpness(uv, pid_ev, n_pat, pad=10, patch=PATCH, shift=None):
    """Sum of squared counts / N of each patch's own events on a local (patch + 2*pad)^2 integer grid.

    Events are grouped by their *source* patch (pid_ev); uv are warped pixel coords. 1 = every event
    in its own pixel (blurred), larger = events pile up (sharp). shift [2] adds a translation (px).
    Events further than side/2 from their patch's warped centroid are dropped (lower sharpness).
    """
    side = patch + 2 * pad
    # centre each patch's warped events on the local grid (translation does not change sharpness)
    n = np.bincount(pid_ev, minlength=n_pat)
    nn = np.maximum(n, 1)
    mu = np.bincount(pid_ev, weights=uv[:, 0], minlength=n_pat) / nn
    mv = np.bincount(pid_ev, weights=uv[:, 1], minlength=n_pat) / nn
    u = uv[:, 0] - mu[pid_ev] + side / 2
    v = uv[:, 1] - mv[pid_ev] + side / 2
    if shift is not None:
        u, v = u + shift[0], v + shift[1]
    ui, vi = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
    ok = (ui >= 0) & (ui < side) & (vi >= 0) & (vi < side)
    cell = (pid_ev[ok] * side + vi[ok]) * side + ui[ok]
    c = np.bincount(cell, minlength=n_pat * side * side).reshape(n_pat, -1)
    # floor: a patch whose events all left the grid is maximally blurred, not log(0)
    return np.maximum((c.astype(np.float64) ** 2).sum(1) / np.maximum(n, 1), 1e-2)


def cmax_rotation(bearing, dt, K, w0, width, height, sigma=1.0):
    """Global 3-DoF angular velocity maximising IWE variance (Gallego et al. 2018), init w0."""
    def neg_var(w):
        return -iwe(to_pix(warp_rotation(bearing, dt, w), K), width, height, sigma).var()
    simplex = w0 + np.vstack([np.zeros(3), 0.3 * np.eye(3)])
    res = minimize(neg_var, w0, method="Nelder-Mead",
                   options={"xatol": 1e-2, "fatol": 1e-7, "maxfev": 150, "initial_simplex": simplex})
    return res.x, -res.fun


def gt_cam_velocity(seq, t0, t1):
    """GT camera (v [3], w [3]) in the camera frame at the window centre, finite differences of Vicon poses."""
    tc = 0.5 * (t0 + t1)
    i = int(np.clip(np.searchsorted(seq.frame_ts, tc), 1, len(seq.frames) - 1))
    A, B = seq.frames[i - 1].T_wc, seq.frames[i].T_wc
    dt = seq.frame_ts[i] - seq.frame_ts[i - 1]
    Trel = np.linalg.inv(A) @ B  # pose of camera at B in camera-A frame
    return Trel[:3, 3] / dt, rot_log(Trel[:3, :3]) / dt


def rot_log(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v * (0.5 if th < 1e-6 else th / (2 * np.sin(th)))


def warp_6dof(bearing, depth, dt, v, w):
    """First-order 6-DoF warp of 3-D points X = depth * bearing (camera at t) to the camera at t_ref = t - dt.

    Camera moves with (v, w) in its own frame; a static point in camera coords obeys dX/dt = -v - w x X.
    """
    X = bearing * depth[:, None]
    Xr = X - dt[:, None] * (-v[None, :] - np.cross(w[None, :], X))
    return Xr[:, :2] / Xr[:, 2:3]


def score_window(seq, t, x, y, pid, max_events=30000, per_patch_cap=300, rng=None, flow_grid=None, sigma=1.0, R_ci=None):
    """All baseline scores for the kept patches pid of one window. Returns (scores dict, extras dict)."""
    R_ci = R_CI if R_ci is None else R_ci
    W, H, K = seq.width, seq.height, seq.K
    nc = W // PATCH
    n_pat = nc * (H // PATCH)
    pid_all = (y // PATCH) * nc + x // PATCH
    scores = {"count": np.bincount(pid_all, minlength=n_pat)[pid].astype(np.float64)}

    # Scoring subset: at most per_patch_cap random events per patch, so sparse patches keep all their
    # events (a uniform subsample would empty them). CMax subset: uniform, at most max_events.
    rng = rng or np.random.default_rng(0)
    t_ref = 0.5 * (t[0] + t[-1])
    perm = rng.permutation(len(t))
    o = perm[np.argsort(pid_all[perm], kind="stable")]
    first = np.searchsorted(pid_all[o], pid_all[o])
    keep = np.sort(o[np.arange(len(o)) - first < per_patch_cap])
    cm = np.sort(perm[:max_events])
    lut = undistort_lut(seq)
    bear = lambda ii: np.concatenate([lut[y[ii], x[ii]], np.ones((len(ii), 1))], 1)
    b_cm, dt_cm = bear(cm), t[cm] - t_ref
    t, x, y, pid_all = t[keep], x[keep], y[keep], pid_all[keep]
    bearing, dt = bear(np.arange(len(t))), t - t_ref

    def blur(uv):  # higher = blurrier = mover; log ratio of sharpness to the unwarped image
        return -np.log(patch_sharpness(uv, pid_all, n_pat)[pid])

    uv_raw = np.stack([x, y], 1).astype(np.float64)
    s_raw = patch_sharpness(uv_raw, pid_all, n_pat)[pid]
    scores["raw_blur"] = -np.log(s_raw)

    w_imu = R_ci @ seq.gyro_at(np.array([t_ref + IMU_DT]))[0]
    uv_imu = to_pix(warp_rotation(bearing, dt, w_imu), K)
    scores["imu_blur"] = blur(uv_imu)

    w_cm, _ = cmax_rotation(b_cm, dt_cm, K, w_imu, W, H, sigma)
    uv_cm = to_pix(warp_rotation(bearing, dt, w_cm), K)
    s_cm = patch_sharpness(uv_cm, pid_all, n_pat)
    scores["cmax_blur"] = -np.log(s_cm[pid])
    # per-patch residual translation: residual flow f (px/s) shifts each event by f * dt
    if flow_grid is None:
        g = np.arange(-600, 601, 150.0)
        flow_grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    best = s_cm.copy()
    for f in flow_grid:
        best = np.maximum(best, patch_sharpness(uv_cm + dt[:, None] * f[None, :], pid_all, n_pat))
    scores["cmax_gain"] = np.log(best[pid] / s_cm[pid])

    # PRIVILEGED: GT 6-DoF camera velocity + GT depth (nearest frame; missing depth -> median)
    v_gt, w_gt = gt_cam_velocity(seq, t_ref - 0.025, t_ref + 0.025)
    fi = int(np.argmin(np.abs(seq.frame_ts - t_ref)))
    dep = seq.depth_m(fi)[y, x].astype(np.float64)
    good = dep > 0
    dep[~good] = np.median(dep[good]) if good.any() else 1.0
    uv_gt = to_pix(warp_6dof(bearing, dep, dt, v_gt, w_gt), K)
    scores["gt6dof_blur"] = blur(uv_gt)

    extras = dict(w_imu=w_imu, w_cm=w_cm, w_gt=w_gt, v_gt=v_gt, uv_raw=uv_raw, uv_imu=uv_imu,
                  uv_cm=uv_cm, uv_gt=uv_gt)
    return scores, extras


if __name__ == "__main__":  # self-check: python -m liquidmap.phase1_baselines
    assert roc_auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0 and roc_auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert abs(roc_auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) - 0.75) < 1e-12
    # patch (0,0): 20 movers + 5 ignored -> 1; patch (0,1): 10 movers 10 static -> 1 (tie); (1,0): 19 -> dropped
    x = np.r_[np.full(25, 5), np.full(20, 25), np.full(19, 5)]
    y = np.r_[np.full(25, 5), np.full(20, 5), np.full(19, 25)]
    lab = np.r_[np.ones(20), -np.ones(5), np.ones(10), np.zeros(10), np.zeros(19)].astype(np.int8)
    pid, label, n = patch_labels(x, y, lab)
    assert list(pid) == [0, 1] and list(label) == [1, 1] and list(n) == [20, 20], (pid, label, n)
    # rotation warp undoes a known rotation: point seen at t = dt after rotating by w*dt maps back
    w, dt = np.array([0.3, -1.0, 2.0]), np.array([0.02])
    b_ref = np.array([[0.1, -0.2, 1.0]])
    b_t = rodrigues_rotate(b_ref, -dt[:, None] * w)  # b(t) = exp(-w dt) b(t_ref)
    assert np.allclose(warp_rotation(b_t, dt, w), b_ref[:, :2] / b_ref[:, 2:])
    sc, lb = np.array([0.9, 0.8, 0.7, 0.2, 0.1]), np.array([1, 0, 1, 0, 0])
    thr, best = best_threshold(sc, lb)
    assert thr == 0.7 and abs(best - 2 / 3) < 1e-12 and iou_at_threshold(sc, lb, 0.9) == 0.5
    assert abs(iou_at_threshold([1, 0], [0.5, 1], 0.5, [10, 4]) - 5 / 14) < 1e-12
    from liquidmap.evimo import Sequence, list_sequences
    for split in ("eval", "train"):
        for path in list_sequences(split)[:3]:
            sq = Sequence(path)
            for t0 in (float(sq.t[0]), float(sq.t[0]) + 0.06, float(sq.t[-1]) - 0.03):
                te = events(sq, t0, t0 + 0.05)[0]
                assert len(te) == int(np.searchsorted(sq.t, t0 + 0.05) - np.searchsorted(sq.t, t0))
                assert len(te) == 0 or (te[0] >= t0 and te[-1] < t0 + 0.05)
    print("ok")
