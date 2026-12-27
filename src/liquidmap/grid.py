"""Dense log-odds voxel grid with free-space carving and per-cell decay (Phase 2 baseline).

Geometry (which voxels a depth frame hits / passes through) is computed once per frame by
`frame_voxels` and can then be fed to several `VoxelGrid`s that differ only in decay mode.

Decay modes (a cell's log-odds L decays toward 0 = unknown):
- half_life=None, mover_half_life=None: no decay
- half_life=h: L *= 0.5 ** (dt / h) for every cell
- oracle: half_life=None (static cells keep), mover_half_life=h_m for cells last hit by a mover point
"""

import numpy as np

try:
    import cv2
except ImportError:  # shortcut: without cv2 rays ignore lens distortion (D is small for EVIMO2)
    cv2 = None


class VoxelGrid:
    def __init__(self, lo, hi, voxel=0.03, half_life=None, mover_half_life=None,
                 l_hit=0.85, l_miss=-0.4, l_min=-2.0, l_max=3.5, l_occ=0.4):
        self.lo = np.asarray(lo, np.float64)
        self.voxel = float(voxel)
        self.shape = tuple(int(n) for n in np.ceil((np.asarray(hi) - self.lo) / voxel))
        n = int(np.prod(self.shape))
        self.L = np.zeros(n, np.float32)
        self.mover = np.zeros(n, bool)                   # last hit was by a mover point
        self.last_update = np.full(n, -np.inf)           # last time hit or carved
        self.last_static_hit = np.full(n, -np.inf)
        self.half_life, self.mover_half_life = half_life, mover_half_life
        self.l_hit, self.l_miss, self.l_min, self.l_max = l_hit, l_miss, l_min, l_max
        self.l_occ = l_occ  # occupied if L > l_occ; must be > 0 because decay only approaches 0
        self.t = None

    def index(self, pts):
        """World points [N,3] -> flat voxel indices of the in-bounds points."""
        ijk = np.floor((pts - self.lo) / self.voxel).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < self.shape), axis=1)
        return np.ravel_multi_index(ijk[ok].T, self.shape)

    def centers(self, idx):
        return (np.stack(np.unravel_index(idx, self.shape), 1) + 0.5) * self.voxel + self.lo

    def occupied(self):
        return self.L > self.l_occ

    def decay(self, t):
        dt = 0.0 if self.t is None else t - self.t
        self.t = t
        if dt <= 0:
            return
        if self.half_life is not None:
            f = np.float32(0.5 ** (dt / self.half_life))
            if self.mover_half_life is None:
                self.L *= f
            else:
                self.L[~self.mover] *= f
        if self.mover_half_life is not None:
            self.L[self.mover] *= np.float32(0.5 ** (dt / self.mover_half_life))

    def integrate(self, t, fv):
        """Decay to time t, then apply one frame's geometry `fv` (from frame_voxels)."""
        self.decay(t)
        L = self.L
        L[fv["free"]] = np.maximum(L[fv["free"]] + self.l_miss, self.l_min)
        h = fv["hit"]
        L[h] = np.minimum(L[h] + self.l_hit, self.l_max)
        self.mover[h] = fv["hit_mover"]
        self.last_update[fv["free"]] = t
        self.last_update[h] = t
        self.last_static_hit[h[~fv["hit_mover"]]] = t


def pixel_rays(K, D, width, height, stride):
    """Unit-z camera rays [N,3] and pixel coords (u, v) for a stride-subsampled pixel lattice."""
    v, u = np.mgrid[stride // 2:height:stride, stride // 2:width:stride]
    u, v = u.ravel(), v.ravel()
    if cv2 is not None and D is not None and np.any(D):
        xy = cv2.undistortPoints(np.stack([u, v], 1).astype(np.float64)[:, None], K, D)[:, 0]
    else:
        xy = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]], 1)
    return np.concatenate([xy, np.ones((len(u), 1))], 1), u, v


def neighbours(grid, idx, r=1):
    """idx dilated by r voxels (26-neighbourhood for r=1)."""
    if len(idx) == 0:
        return idx
    ijk = np.stack(np.unravel_index(idx, grid.shape), 1)
    off = np.stack(np.meshgrid(*[np.arange(-r, r + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    nb = (ijk[:, None] + off[None]).reshape(-1, 3)
    ok = np.all((nb >= 0) & (nb < grid.shape), axis=1)
    return np.unique(np.ravel_multi_index(nb[ok].T, grid.shape))


def frame_voxels(grid, depth, mover, T_wc, rays, u, v, near=0.1, full_rays=None):
    """Voxel sets touched by one depth frame.

    rays/u/v: subsampled lattice used for integration. full_rays=(rays, u, v) for every pixel, used
    only to get the frame's complete set of mover voxels for the ghost metric.
    Returns dict: hit (unique flat idx), hit_mover (bool per hit; mover wins ties), free (carved,
    excludes hits), cur_mover (all voxels hit by any mover pixel this frame).
    """
    R, c = T_wc[:3, :3], T_wc[:3, 3]
    d = depth[v, u]
    ok = d > 0
    dirs = rays[ok] @ R.T                                 # world, scaled so camera z = 1
    d, mv = d[ok], mover[v, u][ok]
    pts = c + dirs * d[:, None]
    hi, hm = _hits(grid, pts, mv)

    # carve: sample each ray every voxel/2 from `near` to one voxel short of the surface
    rng = d * np.linalg.norm(dirs, axis=1)
    unit = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    step = grid.voxel / 2
    s = near + step * np.arange(int(np.ceil(max(rng.max(initial=0) - near, 0) / step)) + 1)
    keep = s[None, :] < (rng[:, None] - grid.voxel)
    ri, si = np.nonzero(keep)
    free = np.setdiff1d(np.unique(grid.index(c + unit[ri] * s[si, None])), hi, assume_unique=True)

    cur = hi[hm]
    if full_rays is not None:
        fr, fu, fv_ = full_rays
        m = mover[fv_, fu] & (depth[fv_, fu] > 0)
        cur = np.unique(grid.index(c + (fr[m] @ R.T) * depth[fv_[m], fu[m]][:, None]))
    return {"hit": hi, "hit_mover": hm, "free": free, "cur_mover": cur}


def _hits(grid, pts, is_mover):
    ijk = np.floor((pts - grid.lo) / grid.voxel).astype(np.int64)
    ok = np.all((ijk >= 0) & (ijk < grid.shape), axis=1)
    idx = np.ravel_multi_index(ijk[ok].T, grid.shape)
    hi, inv = np.unique(idx, return_inverse=True)
    hm = np.zeros(len(hi), bool)
    hm[inv[is_mover[ok]]] = True
    return hi, hm


def metrics(grid, fv, t, cur_mover_dilated, recall_window=3.0, occ_before=None):
    """Map-quality metrics after integrating frame fv at time t (see results/grid/README.md)."""
    occ = grid.occupied()
    n_occ = int(occ.sum())
    cur = np.zeros(len(occ), bool)
    cur[cur_mover_dilated] = True
    ghost = occ & grid.mover & ~cur
    recent = grid.last_static_hit >= t - recall_window
    hit_now = np.zeros(len(occ), bool)
    hit_now[fv["hit"]] = True
    mem = recent & ~hit_now
    out = {
        "t": t, "occupied": n_occ, "ghost": int(ghost.sum()),
        "ghost_ratio": ghost.sum() / max(n_occ, 1),
        "static_recall": float(occ[recent].mean()) if recent.any() else np.nan,
        "static_recall_unseen": float(occ[mem].mean()) if mem.any() else np.nan,
    }
    if occ_before is not None:
        nb = int(occ_before.sum())
        out["free_conflict"] = float(occ_before[fv["free"]].sum() / max(nb, 1))
    return out


def save_ply(path, xyz, rgb):
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\n"
                "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(xyz, rgb):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n")
