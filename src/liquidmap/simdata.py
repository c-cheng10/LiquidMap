"""Synthetic fast-drone sequences (scripts/sim): a loader that mirrors evimo.Sequence.

Layout per sequence folder (written by scripts/sim/to_events.py), deliberately EVIMO2-NPZ-like:
dataset_events_{t,xy,p}.npy (+ dataset_events_obj.npy: the instance id of every event, 0 = static),
dataset_depth.npz / dataset_mask.npz (keys depth_<i> / mask_<i>, depth mm, mask = id * 1000), dataset_info.npz.

Same conventions as EVIMO2: T_wc = camera -> world (OpenCV camera axes), T_co = object -> camera, depth = z.
GT frames are every 5th render frame (100 Hz); the render itself ran at 500 Hz. The IMU is perfect (finite
differences of the render-rate poses) and stored in EVIMO2's IMU frame / 25 ms lead, so the pipeline's
`gyro_at(t + IMU_DT) @ R_CI.T` gives the exact camera-frame angular velocity.

Labels: every scripted object moves, so mover_mask = all instance pixels. event_labels is exact (the id the
event was generated with) when called with a contiguous slice from events(); otherwise it falls back to the
nearest GT frame's mask like evimo.Sequence. 'Moving now' still comes from liquidmap.moving_now (walkers pause).
"""

import os
from pathlib import Path

import numpy as np

from liquidmap import evimo

ROOT = Path(os.environ.get("LIQUIDSIM_ROOT", "D:/datasets/liquidsim"))   # e.g. D:/datasets/liquidsim_v2e
SPLITS = {"train": ["train_0", "train_1", "train_2"], "val": ["val_0"], "eval": ["eval_0", "eval_1"], "slow": ["slow_0"]}


class Sequence(evimo.Sequence):
    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name
        info = np.load(self.path / "dataset_info.npz")
        self.K, self.D = info["K"].astype(np.float64), info["D"].astype(np.float64)
        self.index, self.discretization = info["index"], float(info["discretization"])
        self.width, self.height = (int(v) for v in info["res"])
        self.mover_names = [str(m) for m in info["movers"]]
        T_wc, T_wo = info["T_wc"], info["T_wo"]
        self.frames = [evimo.Frame(float(ts), i, T_wc[i], {str(k + 1): np.linalg.inv(T_wc[i]) @ T_wo[k, i] for k in range(len(T_wo))})
                       for i, ts in enumerate(info["frame_ts"])]
        self.frame_ts = info["frame_ts"].astype(np.float64)
        self.imu_ts, self.imu_gyro, self.imu_acc = info["imu_ts"], info["imu_gyro"], info["imu_acc"]
        self.t = np.load(self.path / "dataset_events_t.npy", mmap_mode="r")
        self.xy = np.load(self.path / "dataset_events_xy.npy", mmap_mode="r")
        self.p = np.load(self.path / "dataset_events_p.npy", mmap_mode="r")
        self.obj = np.load(self.path / "dataset_events_obj.npy", mmap_mode="r")
        self._depth = np.load(self.path / "dataset_depth.npz")
        self._mask = np.load(self.path / "dataset_mask.npz")
        self._id_offset = 0
        self.movers = self._find_movers()

    def event_labels(self, t, x, y):
        a = int(np.searchsorted(self.t, t[0])) if len(t) else 0
        b = a + len(t)
        if len(t) and b <= len(self.t) and np.array_equal(self.t[a:b], t.astype(np.float32)) \
                and np.array_equal(self.xy[a:b, 0], x) and np.array_equal(self.xy[a:b, 1], y):
            return np.isin(self.obj[a:b], list(self.movers)).astype(np.int8)
        return super().event_labels(t, x, y)

    def event_ids(self, t, x, y):
        """Exact per-event object id for a contiguous slice from events() (asserted)."""
        a = int(np.searchsorted(self.t, t[0])) if len(t) else 0
        assert np.array_equal(self.t[a:a + len(t)], t.astype(np.float32)) and np.array_equal(self.xy[a:a + len(t), 0], x)
        return np.asarray(self.obj[a:a + len(t)], np.int64)


def path(name):
    return ROOT / name


def list_sequences(split):
    return [ROOT / n for n in SPLITS[split]]


def self_check(name="eval_0"):
    """Asserts: loader shapes and conventions, exact labels agree with the GT mask, GT depth reprojects
    between frames with the poses and K, and the stored IMU matches the pose-derived camera rates."""
    from liquidmap.phase1_baselines import IMU_DT, R_CI, events, window_bounds
    s = Sequence(path(name))
    assert (s.width, s.height) == (640, 480) and len(s.frames) == len(s._depth.files) == len(s._mask.files)
    assert s.movers == set(range(1, len(s.mover_names) + 1)), s.movers
    assert np.all(np.diff(s.t[:100000]) >= 0) and set(np.unique(s.p[:100000])) <= {0, 1}
    # exact labels: per-event ids vs the nearest GT frame mask (100 Hz, so only roughly equal at speed)
    t0, t1 = window_bounds(s)[len(window_bounds(s)) // 2]
    t, x, y, p = events(s, t0, t1)
    lab = s.event_labels(t, x, y)
    near = evimo.Sequence.event_labels(s, t, x, y)
    assert set(np.unique(lab)) <= {0, 1} and (lab == near).mean() > 0.95, (lab == near).mean()
    # reprojection: static depth of frame i lands on frame i+3's depth
    i, j = len(s.frames) // 3, len(s.frames) // 3 + 3
    d, m = s.depth_m(i), s.mask(i)
    v, u = np.nonzero((d > 0) & (m == 0))
    X = np.stack([(u - s.K[0, 2]) / s.K[0, 0], (v - s.K[1, 2]) / s.K[1, 1], np.ones(len(u))], 1) * d[v, u, None]
    T = np.linalg.inv(s.frames[j].T_wc) @ s.frames[i].T_wc
    Y = X @ T[:3, :3].T + T[:3, 3]
    uj, vj = np.round(s.K[0, 0] * Y[:, 0] / Y[:, 2] + s.K[0, 2]).astype(int), np.round(s.K[1, 1] * Y[:, 1] / Y[:, 2] + s.K[1, 2]).astype(int)
    ok = (Y[:, 2] > 0) & (uj >= 0) & (uj < 640) & (vj >= 0) & (vj < 480)
    err = np.abs(s.depth_m(j)[vj[ok], uj[ok]] - Y[ok, 2]) / Y[ok, 2]
    assert np.median(err) < 0.01, np.median(err)
    # IMU: pipeline's camera-frame gyro vs pose finite differences
    k = len(s.frames) // 2
    R0, R1 = s.frames[k].T_wc[:3, :3], s.frames[k + 1].T_wc[:3, :3]
    dt = s.frame_ts[k + 1] - s.frame_ts[k]
    w_fd = np.array([(R0.T @ R1)[2, 1], (R0.T @ R1)[0, 2], (R0.T @ R1)[1, 0]]) / dt
    w_imu = s.gyro_at(np.array([0.5 * (s.frame_ts[k] + s.frame_ts[k + 1]) + IMU_DT]))[0] @ R_CI.T
    assert np.linalg.norm(w_imu - w_fd) < 0.05 * max(np.linalg.norm(w_fd), 0.2), (w_imu, w_fd)
    print(f"ok {name}: {len(s.t) / 1e6:.1f} M events, {len(s.frames)} GT frames, movers {sorted(s.movers)} {s.mover_names}, "
          f"label agreement with nearest mask {(lab == near).mean():.3f}, reprojection median err {np.median(err):.4f}, "
          f"|w| {np.linalg.norm(w_fd):.2f} rad/s")


if __name__ == "__main__":
    import sys
    for n in sys.argv[1:] or ["eval_0"]:
        self_check(n)
