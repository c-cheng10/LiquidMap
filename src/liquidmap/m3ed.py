"""M3ED loader (falcon UAV sequences): left Prophesee EVK4 events, K/D, GT poses, GT depth, IMU, semantics.

Mirrors evimo.Sequence where the data allows. Files from https://m3ed.io (CC BY-SA 4.0); keys checked with h5py:
- <seq>_data.h5: prophesee/left/{t (us, int64), x, y (uint16), p (int8 0/1)}, 40k-event lzf chunks, ms_map_idx
  (first event index of each ms), calib/{intrinsics fx fy cx cy, distortion_coeffs radtan k1 k2 p1 p2,
  resolution 1280x720}; ovc/imu/{ts (us), omega, accel, calib/T_to_prophesee_left}.
- <seq>_pose_gt.h5: Cn_T_C0 [N,4,4] (C0 = first prophesee-left frame -> camera n), ts (us, 10 Hz),
  ts_map_prophesee_left (event index at each ts).
- <seq>_depth_gt.h5: depth/prophesee/left [N,720,1280] float32 metres, inf = no depth; same ts as the poses.
  Aggregated LiDAR (FasterLIO), so it is semi-dense (~2.5% of pixels) and smears or drops movers.
- <seq>_semantics.h5: predictions [M,720,1280,1] uint8, InternImage Cityscapes train ids warped from the OVC
  RGB camera into prophesee-left (255 = outside the RGB view), ts (us, 25 Hz).

Conventions as evimo.Sequence: times in seconds on the dataset clock, T_wc = camera -> world (world = C0),
depth 0 = unknown, p in {-1, +1}. There are no mover labels: `candidate_mask` (person/rider/vehicle classes)
marks *candidate* movers, most of which (parked cars) are static.
"""

from pathlib import Path

import h5py
import numpy as np

URL = "https://m3ed-dist.s3.us-west-2.amazonaws.com/processed"
ROOT = Path("D:/datasets/m3ed")
SEQ = "falcon_outdoor_day_fast_flight_1"
CANDIDATE = (11, 12, 13, 14, 15, 16, 17, 18)   # Cityscapes person, rider, car, truck, bus, train, motorcycle, bicycle
NO_CLASS = 255


class Sequence:
    def __init__(self, name=SEQ, root=ROOT):
        self.name, root = name, Path(root)
        pose = h5py.File(root / f"{name}_pose_gt.h5", "r")
        self.frame_ts = pose["ts"][:] * 1e-6
        self.T_wc = np.linalg.inv(pose["Cn_T_C0"][:])
        self.frame_event_idx = pose["ts_map_prophesee_left"][:].astype(np.int64)
        self._depth = h5py.File(root / f"{name}_depth_gt.h5", "r")
        assert np.array_equal(self._depth["ts"][:], pose["ts"][:])
        sem = root / f"{name}_semantics.h5"
        self._sem = h5py.File(sem, "r") if sem.exists() else None
        self.sem_ts = self._sem["ts"][:] * 1e-6 if self._sem else None
        self._data = h5py.File(root / f"{name}_data.h5", "r")
        ev = self._data["prophesee/left"]
        fx, fy, cx, cy = ev["calib/intrinsics"][:]
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        self.D = ev["calib/distortion_coeffs"][:].astype(np.float64)
        self.width, self.height = (int(v) for v in ev["calib/resolution"][:])
        self._ev = {k: ev[k] for k in "txyp"}
        self.ms_map_idx = ev["ms_map_idx"][:].astype(np.int64)
        self.n_events = self._ev["t"].shape[0]
        imu = self._data["ovc/imu"]
        R_ci = imu["calib/T_to_prophesee_left"][:][:3, :3]       # imu -> camera rotation
        ts, om, ac = imu["ts"][:] * 1e-6, imu["omega"][:], imu["accel"][:]
        ok = np.isfinite(om).all(1) & np.isfinite(ac).all(1)      # fast_flight_1 has 31 NaN samples (and repeated ts)
        ts, om, ac = ts[ok], om[ok], ac[ok]
        mono = np.r_[True, ts[1:] > np.maximum.accumulate(ts)[:-1]]
        self.imu_ts = ts[mono]
        self.imu_gyro = om[mono] @ R_ci.T                          # rad/s in the camera frame
        self.imu_acc = ac[mono] @ R_ci.T

    # ---- per-frame ground truth (10 Hz) ----
    def depth_m(self, i):
        """Depth image (metres, 0 = unknown) for GT frame i."""
        d = self._depth["depth/prophesee/left"][i]
        return np.where(np.isfinite(d), d, 0).astype(np.float32)

    def semantics_at(self, t):
        """Class-id image [H, W] uint8 of the semantic frame nearest time t (s), or None."""
        if self._sem is None:
            return None
        return self._sem["predictions"][int(np.argmin(np.abs(self.sem_ts - t))), ..., 0]

    def candidate_mask(self, t):
        """Candidate-mover pixels at time t: 1 = person/vehicle class, 0 = other class, -1 = no semantics."""
        s = self.semantics_at(t)
        return np.where(s == NO_CLASS, -1, np.isin(s, CANDIDATE)).astype(np.int8)

    # ---- events ----
    def event_range(self, t0, t1):
        """Index range [a, b) of events with t0 <= t < t1 (s): ms_map_idx brackets, searchsorted inside."""
        def find(tq):
            ms = int(np.floor(tq * 1000))
            if ms <= 0:
                return 0
            if ms >= len(self.ms_map_idx):
                return self.n_events
            lo = self.ms_map_idx[ms]
            hi = self.ms_map_idx[ms + 1] if ms + 1 < len(self.ms_map_idx) else self.n_events
            return int(lo + np.searchsorted(self._ev["t"][lo:hi], tq * 1e6))
        return find(t0), find(t1)

    def events(self, t0, t1):
        """(t [N] float64 s, x [N] int32, y [N] int32, p [N] int8 in {-1,+1}) for t0 <= t < t1."""
        a, b = self.event_range(t0, t1)
        return (self._ev["t"][a:b] * 1e-6, self._ev["x"][a:b].astype(np.int32), self._ev["y"][a:b].astype(np.int32),
                2 * self._ev["p"][a:b].astype(np.int8) - 1)

    def gyro_at(self, t):
        """IMU angular velocity (rad/s, prophesee-left camera frame) interpolated at times t (s)."""
        return np.stack([np.interp(t, self.imu_ts, self.imu_gyro[:, k]) for k in range(3)], -1)

    def speeds(self):
        return pose_speeds(self.frame_ts, self.T_wc)


def pose_speeds(ts, T_wc):
    """Per pose interval: camera linear speed (m/s) and angular speed (deg/s)."""
    from scipy.spatial.transform import Rotation
    dt = np.diff(ts)
    v = np.linalg.norm(np.diff(T_wc[:, :3, 3], axis=0), axis=1) / dt
    rel = np.einsum("nji,njk->nik", T_wc[:-1, :3, :3], T_wc[1:, :3, :3])
    w = np.degrees(np.linalg.norm(Rotation.from_matrix(rel).as_rotvec(), axis=1)) / dt
    return v, w


def self_check(seq):
    assert seq.K.shape == (3, 3) and seq.D.shape == (4,) and (seq.width, seq.height) == (1280, 720)
    assert np.allclose(seq.T_wc[0], np.eye(4), atol=0.05), "world ~ first camera frame (C0 is a few cm off)"
    i = len(seq.frame_ts) // 2
    t0, t1 = seq.frame_ts[i] - 0.0123, seq.frame_ts[i]
    t, x, y, p = seq.events(t0, t1)
    assert len(t) > 0 and (np.diff(t) >= 0).all() and t[0] >= t0 and t[-1] < t1
    a, b = seq.event_range(t0, t1)
    assert seq._ev["t"][a - 1] * 1e-6 < t0 and seq._ev["t"][b] * 1e-6 >= t1   # exact boundaries
    assert x.max() < seq.width and y.max() < seq.height and set(np.unique(p)) <= {-1, 1}
    assert abs(b - seq.frame_event_idx[i]) < 1000, (b, seq.frame_event_idx[i])   # pose ts_map agrees with ms_map
    d = seq.depth_m(i)
    assert d.shape == (seq.height, seq.width) and (d >= 0).all() and (d > 0).any()
    # gyro (camera frame) vs GT angular velocity from poses: the IMU->camera rotation is right
    from scipy.spatial.transform import Rotation
    rel = np.einsum("nji,njk->nik", seq.T_wc[:-1, :3, :3], seq.T_wc[1:, :3, :3])
    w_gt = Rotation.from_matrix(rel).as_rotvec() / np.diff(seq.frame_ts)[:, None]
    w_imu = np.stack([seq.gyro_at(np.linspace(a, b, 20)).mean(0) for a, b in zip(seq.frame_ts[:-1], seq.frame_ts[1:])])
    fast = np.linalg.norm(w_gt, axis=1) > 0.2
    corr = [float(np.corrcoef(w_gt[fast, k], w_imu[fast, k])[0, 1]) for k in range(3)]
    assert min(corr) > 0.8, corr
    if seq._sem is not None:
        c = seq.candidate_mask(seq.frame_ts[i])
        assert c.shape == (seq.height, seq.width) and set(np.unique(c)) <= {-1, 0, 1}
    return {"events_12ms": len(t), "gyro_corr": corr, "depth_valid": float((d > 0).mean())}


if __name__ == "__main__":
    print(self_check(Sequence()), "ok")
