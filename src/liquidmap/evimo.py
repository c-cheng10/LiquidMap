"""EVIMO2 v2 NPZ loader: events, depth, masks, poses, IMU, and per-event mover labels.

Layout per sequence folder (see https://better-flow.github.io/evimo/docs/ground-truth-format.html):
dataset_events_{t,xy,p}.npy (memory-mapped), dataset_depth.npz / dataset_mask.npz (per frame,
keys depth_<id> / mask_<id>), dataset_info.npz (K, D, index, discretization, meta).

Conventions (from the EVIMO docs):
- camera pose = camera -> world; object pose = object -> camera.
- depth in mm, 0 = no depth. mask = object id * 1000, 0 = background.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path("D:/datasets/evimo2/npz/left_camera/imo")


def quat_to_rot(q):
    w, x, y, z = q["w"], q["x"], q["y"], q["z"]
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pose_to_T(pos):
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(pos["q"])
    T[:3, 3] = [pos["t"]["x"], pos["t"]["y"], pos["t"]["z"]]
    return T


@dataclass
class Frame:
    ts: float
    id: int
    T_wc: np.ndarray          # camera -> world, 4x4
    T_co: dict                # object id (str) -> object -> camera, 4x4


class Sequence:
    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name
        info = np.load(self.path / "dataset_info.npz", allow_pickle=True)
        self.K = info["K"].astype(np.float64)
        self.D = info["D"].astype(np.float64)
        self.index = info["index"]
        self.discretization = float(info["discretization"])
        meta = info["meta"].item()
        m = meta["meta"]
        self.width, self.height = int(m["res_x"]), int(m["res_y"])
        self.frames = []
        for f in meta["frames"]:
            if "cam" not in f:
                continue  # Vicon lost the camera for this frame
            objs = {k: pose_to_T(v["pos"]) for k, v in f.items()
                    if isinstance(v, dict) and "pos" in v and k != "cam"}
            self.frames.append(Frame(float(f["ts"]), int(f["id"]), pose_to_T(f["cam"]["pos"]), objs))
        self.frame_ts = np.array([f.ts for f in self.frames])
        imu = meta["imu"].get("/prophesee/left/imu", [])
        self.imu_ts = np.array([s["ts"] for s in imu])
        self.imu_gyro = np.array([[s["angular_velocity"][a] for a in "xyz"] for s in imu]).reshape(-1, 3)
        self.imu_acc = np.array([[s["linear_acceleration"][a] for a in "xyz"] for s in imu]).reshape(-1, 3)
        self.t = np.load(self.path / "dataset_events_t.npy", mmap_mode="r")
        self.xy = np.load(self.path / "dataset_events_xy.npy", mmap_mode="r")
        self.p = np.load(self.path / "dataset_events_p.npy", mmap_mode="r")
        self._depth = np.load(self.path / "dataset_depth.npz")
        self._mask = np.load(self.path / "dataset_mask.npz")
        # Some sequences (e.g. eval scene13_dyn_test_05) number their depth/mask keys from 0 while
        # meta frame ids start later (134); key = id - (min meta id - min key id). Zero elsewhere.
        key_ids = [int(k.split("_")[1]) for k in self._depth.files]
        self._id_offset = min(int(f["id"]) for f in meta["frames"]) - min(key_ids)
        keys = set(self._depth.files)
        self.frames = [f for f in self.frames if f"depth_{f.id - self._id_offset:010d}" in keys]
        self.frame_ts = np.array([f.ts for f in self.frames])
        self.movers = self._find_movers()

    # ---- per-frame ground truth ----
    def depth_m(self, i):
        """Depth image (metres, 0 = unknown) for frame index i."""
        return self._depth[f"depth_{self.frames[i].id - self._id_offset:010d}"].astype(np.float32) / 1000.0

    def mask(self, i):
        """Object-id image (id, 0 = background) for frame index i."""
        return (self._mask[f"mask_{self.frames[i].id - self._id_offset:010d}"] // 1000).astype(np.int32)

    def object_world_T(self, i, obj):
        return self.frames[i].T_wc @ self.frames[i].T_co[obj]

    def _find_movers(self, min_travel_m=0.05):
        """Object ids whose world position travels more than min_travel_m over the sequence.

        Vicon tracks some objects that never move; only objects that move in the world count
        as independent movers.
        """
        movers = set()
        ids = set().union(*[f.T_co.keys() for f in self.frames]) if self.frames else set()
        for obj in ids:
            pts = np.array([self.object_world_T(i, obj)[:3, 3]
                            for i, f in enumerate(self.frames) if obj in f.T_co])
            if len(pts) > 1 and np.linalg.norm(pts - pts[0], axis=1).max() > min_travel_m:
                movers.add(int(obj))
        return movers

    def mover_mask(self, i):
        m = self.mask(i)
        return np.isin(m, list(self.movers)) if self.movers else np.zeros_like(m, bool)

    # ---- events ----
    def event_range(self, t0, t1):
        """Index range [a, b) of events with t0 <= t < t1 (uses the coarse index, then searchsorted)."""
        lo = max(int(t0 / self.discretization) - 1, 0)
        hi = min(int(t1 / self.discretization) + 2, len(self.index) - 1)
        a0, b0 = int(self.index[lo]), int(self.index[hi]) if hi < len(self.index) else len(self.t)
        seg = self.t[a0:b0]
        return a0 + int(np.searchsorted(seg, t0)), a0 + int(np.searchsorted(seg, t1))

    def events(self, t0, t1):
        """(t [N] float64, x [N] int, y [N] int, p [N] int8 in {-1,+1}) for t0 <= t < t1."""
        a, b = self.event_range(t0, t1)
        p = self.p[a:b].astype(np.int8).ravel()
        return (np.asarray(self.t[a:b], np.float64).ravel(), self.xy[a:b, 0].astype(np.int32),
                self.xy[a:b, 1].astype(np.int32), 2 * p - 1)

    def event_labels(self, t, x, y):
        """Per-event label from the nearest ground-truth mask: 1 = independent mover, 0 = static.

        Events with no nearby GT frame (more than 25 ms away) get -1 (ignore).
        """
        idx = np.clip(np.searchsorted(self.frame_ts, t), 1, len(self.frame_ts) - 1)
        idx = np.where(np.abs(self.frame_ts[idx - 1] - t) < np.abs(self.frame_ts[idx] - t), idx - 1, idx)
        out = np.full(len(t), -1, np.int8)
        for i in np.unique(idx):
            sel = idx == i
            near = np.abs(self.frame_ts[i] - t[sel]) < 0.025
            mm = self.mover_mask(i)
            lab = mm[y[sel], x[sel]].astype(np.int8)
            out[np.flatnonzero(sel)[near]] = lab[near]
        return out

    def gyro_at(self, t):
        """IMU angular velocity (rad/s, IMU frame) interpolated at times t."""
        return np.stack([np.interp(t, self.imu_ts, self.imu_gyro[:, k]) for k in range(3)], -1)


def list_sequences(split):
    return sorted(p for p in (ROOT / split).iterdir() if p.is_dir())
