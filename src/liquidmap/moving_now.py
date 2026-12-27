"""'Moving now' labels: is a mover object actually moving in this 50 ms window?

EVIMO2's `Sequence.movers` marks an object a mover for the whole sequence if it travels > 5 cm at any
point, so most protocol-mover patches are still in a given window (results/flow_residual). Here a
mover's independent motion over a window is its GT displacement (object + camera poses) minus what
ego-motion alone gives, in distorted pixels. Patches inherit the median over their mover events.

`now_labels`: static patches stay 0, mover patches moving >= NOW_PX stay 1, every other mover patch
(still, or motion unknown) becomes IGNORE (-1), excluded from both classes. NOW_PX is frozen, not tuned.
Moved here from scripts/flow_residual.py (C1) so the shared protocol and C1 use one computation.
"""

import numpy as np

from liquidmap.phase1_baselines import PATCH

NOW_PX = 2.0
IGNORE = -1


def distort_to_pix(xn, K, D):
    """Normalised undistorted coords [..., 2] -> distorted pixels (radtan k1 k2 p1 p2, same model as A3)."""
    k1, k2, p1, p2 = np.r_[D.ravel(), np.zeros(4)][:4]
    x, y = xn[..., 0], xn[..., 1]
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]], -1)


def object_indep_px(seq, fi, i0, i1, lut):
    """{object id: median px of independent motion between frames i0 and i1} for movers visible (with GT
    depth) in frame fi: displacement from GT object + camera poses minus what ego-motion alone gives."""
    m, d = seq.mask(fi), seq.depth_m(fi)
    out = {}
    for obj in seq.movers:
        key = str(obj)
        if not all(key in seq.frames[i].T_co for i in (fi, i0, i1)):
            continue
        yy, xx = np.nonzero((m == obj) & (d > 0))
        if len(yy) < 20:
            continue
        X = np.concatenate([lut[yy, xx], np.ones((len(yy), 1))], 1) * d[yy, xx, None]
        Xo = X @ np.linalg.inv(seq.frames[fi].T_co[key])[:3, :3].T + np.linalg.inv(seq.frames[fi].T_co[key])[:3, 3]
        Xw = X @ seq.frames[fi].T_wc[:3, :3].T + seq.frames[fi].T_wc[:3, 3]

        def proj(T, P):
            Y = P @ T[:3, :3].T + T[:3, 3]
            return distort_to_pix(Y[:, :2] / Y[:, 2:], seq.K, seq.D)
        true = proj(seq.frames[i1].T_co[key], Xo) - proj(seq.frames[i0].T_co[key], Xo)
        ego = proj(np.linalg.inv(seq.frames[i1].T_wc), Xw) - proj(np.linalg.inv(seq.frames[i0].T_wc), Xw)
        out[obj] = (float(np.median(np.linalg.norm(true - ego, axis=1))), float(np.median(np.linalg.norm(ego, axis=1))))
    return out


def window_indep_px(seq, t0, t1, x, y, lab, lut):
    """Independent motion of each event's mover object over [t0, t1] and its patch median.
    Returns (event indep px [N], nan unless lab == 1 and known; patch indep px [n_patches], nan if none)."""
    near = lambda tq: int(np.argmin(np.abs(seq.frame_ts - tq)))  # noqa: E731
    fi = near(0.5 * (t0 + t1))
    ip = object_indep_px(seq, fi, near(t0), near(t1), lut)
    oid = seq.mask(fi)[y, x]
    ev_ip = np.array([ip.get(o, (np.nan,))[0] for o in range(oid.max() + 1)])[oid] if len(oid) else np.zeros(0)
    ev_ip[oid == 0] = np.nan
    ev_ip = np.where(lab == 1, ev_ip, np.nan)
    nc = seq.width // PATCH
    gid = (y // PATCH) * nc + x // PATCH
    pi = np.full(nc * (seq.height // PATCH), np.nan)
    mv = lab == 1
    for q in np.unique(gid[mv]):
        vals = ev_ip[mv & (gid == q)]
        if np.isfinite(vals).any():
            pi[q] = np.nanmedian(vals)
    return ev_ip, pi


def now_labels(label, indep_px):
    """Protocol label (0/1) -> 'moving now' label (0 / 1 / IGNORE)."""
    label = np.asarray(label).astype(np.int8)
    moving = np.nan_to_num(indep_px, nan=-1.0) >= NOW_PX
    return np.where(label == 1, np.where(moving, 1, IGNORE), label).astype(np.int8)
