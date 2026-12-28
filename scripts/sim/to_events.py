"""Rendered frames -> events + GT, in the layout src/liquidmap/simdata.py reads (EVIMO2-NPZ-like).

    PYTHONPATH=src .venv/Scripts/python scripts/sim/to_events.py train_0 [--root D:/datasets/liquidsim] [--keep-render]

Own ESIM-style event model (v2e is not installable here: its PyPI wheels need Python 3.14, the venv is 3.12):
- log intensity L = log(lin + 0.01), lin = sRGB-decoded luma of the 500 Hz render (the offset damps dark noise);
- between consecutive frames L is linear in time per pixel; every crossing of the pixel's reference level by
  its contrast threshold fires one event at the interpolated crossing time, and the reference moves by C;
- thresholds: C_on, C_off ~ N(0.2, 0.03) per pixel (fixed mismatch, clipped at 0.08), plus N(0, 0.01) per
  crossing interval; refractory period 0.3 ms (crossings closer than that to the pixel's last event drop);
- background activity: Poisson 0.2 Hz per pixel, random polarity.
Each event keeps the instance id of the nearer of its two frames (0 = static, k = mover k): exact labels.

Writes into <root>/<name>/: dataset_events_t.npy (float32 s), dataset_events_xy.npy (uint16), dataset_events_p.npy
(uint8 0/1), dataset_events_obj.npy (uint8), dataset_depth.npz / dataset_mask.npz (per GT frame, EVIMO keys and
units: depth mm uint16, mask = id * 1000), dataset_gray.npz (every 10th GT frame), dataset_info.npz (K, D,
index, discretization, frame_ts, T_wc, T_wo, mover names, imu), stats.json. The render chunks are deleted unless
--keep-render (they are ~0.75 GB per 8 s sequence).
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import scene as S  # noqa: E402
from liquidmap.phase1_baselines import IMU_DT, R_CI  # noqa: E402

C_MEAN, C_SIG, C_MIN, C_JIT = 0.2, 0.03, 0.08, 0.01
REFRACT, NOISE_HZ, EPS = 3e-4, 0.2, 0.01
DISCRETIZATION = 0.01


def log_lum(gray):
    g = gray.astype(np.float32) / 255
    lin = np.where(g <= 0.04045, g / 12.92, ((g + 0.055) / 1.055) ** 2.4)
    return np.log(lin + EPS)


class Converter:
    def __init__(self, L0, seed):
        r = np.random.default_rng(seed)
        self.rng = r
        self.ref = L0.copy()
        self.c_on = np.clip(r.normal(C_MEAN, C_SIG, L0.shape), C_MIN, None).astype(np.float32)
        self.c_off = np.clip(r.normal(C_MEAN, C_SIG, L0.shape), C_MIN, None).astype(np.float32)
        self.last = np.full(L0.shape, -1.0)

    def step(self, L0, L1, t0, t1, inst0, inst1):
        """Events for the frame interval [t0, t1): (t, x, y, p, obj), sorted by time."""
        jit = self.rng.normal(0, C_JIT, L0.shape).astype(np.float32)
        out = []
        for sgn, C in ((1, self.c_on), (-1, self.c_off)):
            C = np.maximum(C + jit, C_MIN)
            n = np.floor(sgn * (L1 - self.ref) / C).astype(np.int64)
            n = np.maximum(n, 0)
            yy, xx = np.nonzero(n)
            if not len(yy):
                continue
            k = n[yy, xx]
            self.ref[yy, xx] += sgn * k * C[yy, xx]
            rep = np.repeat(np.arange(len(yy)), k)
            j = np.arange(len(rep)) - np.repeat(np.cumsum(k) - k, k) + 1
            ref0 = self.ref[yy, xx][rep] - sgn * k[rep] * C[yy, xx][rep]   # reference before this interval
            lvl = ref0 + sgn * j * C[yy, xx][rep]
            a, b = L0[yy, xx][rep], L1[yy, xx][rep]
            frac = np.clip((lvl - a) / np.where(np.abs(b - a) > 1e-6, b - a, 1e-6), 0, 1)
            out.append((t0 + frac * (t1 - t0), xx[rep], yy[rep], np.full(len(rep), sgn > 0), frac))
        nz = self.rng.poisson(NOISE_HZ * (t1 - t0) * L0.size)
        if nz:
            f = self.rng.random(nz)
            out.append((t0 + f * (t1 - t0), self.rng.integers(0, L0.shape[1], nz), self.rng.integers(0, L0.shape[0], nz),
                        self.rng.random(nz) < 0.5, f))
        if not out:
            return None
        t, x, y, p, frac = (np.concatenate(v) for v in zip(*out))
        o = np.argsort(t, kind="stable")
        t, x, y, p, frac = t[o], x[o], y[o], p[o], frac[o]
        # refractory, counted from the pixel's last event: keep the first event in each REFRACT-long bucket
        # shortcut: buckets, not exact sequential spacing (two kept events can be < REFRACT apart across a
        # bucket edge); an exact per-pixel loop would need numba
        pix = y * L0.shape[1] + x
        oo = np.lexsort((t, pix))
        ps, tsrt = pix[oo], t[oo]
        newp = np.r_[True, ps[1:] != ps[:-1]]
        t_first = tsrt[newp][np.cumsum(newp) - 1]                 # the pixel's first event in this interval
        last = self.last.ravel()[ps]
        base = np.where(t_first - last < REFRACT, last, t_first - REFRACT)   # stale pixel: first event opens a bucket
        b = np.floor((tsrt - base) / REFRACT).astype(np.int64)
        first = newp | np.r_[True, b[1:] != b[:-1]]
        keep = np.zeros(len(t), bool)
        keep[oo] = first & (b >= 1)
        t, x, y, p, frac = t[keep], x[keep], y[keep], p[keep], frac[keep]
        self.last[y, x] = t   # later events overwrite earlier (sorted by time)
        obj = np.where(frac < 0.5, inst0[y, x], inst1[y, x])
        return t, x, y, p, obj


def so3_log(R):
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    th = np.arccos(c)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.where(th > 1e-9, th / (2 * np.sin(np.maximum(th, 1e-9))), 0.5)
    return v * s[..., None]


def imu_from_poses(ts, T_wc):
    """Perfect IMU from the render-rate camera poses, in EVIMO2's IMU frame and time convention, so the
    pipeline's gyro_at(t + IMU_DT) @ R_CI.T returns the true camera-frame angular velocity at t."""
    R = T_wc[:, :3, :3]
    dt = np.diff(ts)
    w_cam = so3_log(np.einsum("nji,njk->nik", R[:-1], R[1:])) / dt[:, None]   # body rates, camera frame
    tm = 0.5 * (ts[1:] + ts[:-1])
    p = T_wc[:, :3, 3]
    v = np.diff(p, axis=0) / dt[:, None]
    a_w = np.gradient(v, tm, axis=0)
    Rm = R[:-1]
    a_cam = np.einsum("nji,nj->ni", Rm, a_w - S.G)
    Rinv = np.linalg.inv(R_CI)
    return tm + IMU_DT, w_cam @ Rinv.T, a_cam @ Rinv.T


def convert(name, root, keep_render):
    d = Path(root) / name
    P = np.load(d / "poses.npz")
    ts, T_wc, T_wo, movers = P["t"], P["T_wc"], P["T_wo"], [str(m) for m in P["movers"]]
    de = int(P["depth_every"])
    chunks = sorted((d / "render").glob("chunk_*.npz"))
    raw = {k: open(d / f"_{k}.bin", "wb") for k in ("t", "xy", "p", "obj")}
    depth, mask, gray, frame_idx = {}, {}, {}, []
    conv, prev, n_ev, tic = None, None, 0, time.time()
    for c in chunks:
        with np.load(c) as z:
            first = int(z["first"])
            G, I, D = z["gray"], z["inst"], z["depth_mm"]
        for k in range(len(G)):
            i = first + k
            L = log_lum(G[k])
            if conv is None:
                conv = Converter(L, int(np.frombuffer(name.encode(), np.uint8).sum()))
            else:
                ev = conv.step(prev[0], L, ts[i - 1], ts[i], prev[1], I[k])
                if ev is not None:
                    t, x, y, p, obj = ev
                    raw["t"].write(t.astype(np.float32).tobytes())
                    raw["xy"].write(np.stack([x, y], 1).astype(np.uint16).tobytes())
                    raw["p"].write(p.astype(np.uint8).tobytes())
                    raw["obj"].write(obj.astype(np.uint8).tobytes())
                    n_ev += len(t)
            prev = (L, I[k])
            if i % de == 0:
                fi = len(frame_idx)
                frame_idx.append(i)
                depth[f"depth_{fi:010d}"] = D[k // de]
                mask[f"mask_{fi:010d}"] = I[k].astype(np.uint16) * 1000
                if fi % 10 == 0:
                    gray[f"gray_{fi:010d}"] = G[k]
        print(f"{name}: {c.name} done, {n_ev / 1e6:.1f} M events, {time.time() - tic:.0f}s", flush=True)
    for f in raw.values():
        f.close()
    arr = {}
    for k, dt, sh in (("t", np.float32, (-1,)), ("xy", np.uint16, (-1, 2)), ("p", np.uint8, (-1,)), ("obj", np.uint8, (-1,))):
        a = np.fromfile(d / f"_{k}.bin", dt).reshape(sh)
        np.save(d / f"dataset_events_{k}.npy", a)
        arr[k] = a if k in ("t", "obj") else None
        (d / f"_{k}.bin").unlink()
    t = arr["t"]
    assert np.all(np.diff(t) >= 0), "events must be time-sorted"
    index = np.searchsorted(t, t[0] + DISCRETIZATION * np.arange(int((t[-1] - t[0]) / DISCRETIZATION) + 1))
    fi = np.array(frame_idx)
    imu_ts, gyro, acc = imu_from_poses(ts, T_wc)
    np.savez_compressed(d / "dataset_depth.npz", **depth)
    np.savez_compressed(d / "dataset_mask.npz", **mask)
    np.savez_compressed(d / "dataset_gray.npz", **gray)
    np.savez(d / "dataset_info.npz", K=P["K"], D=np.zeros(4), index=index, discretization=DISCRETIZATION,
             frame_ts=ts[fi], T_wc=T_wc[fi], T_wo=T_wo[:, fi], movers=np.array(movers), res=np.array([S.WIDTH, S.HEIGHT]),
             imu_ts=imu_ts, imu_gyro=gyro, imu_acc=acc, sizes=P["sizes"])
    stats = {"name": name, "events": int(len(t)), "duration_s": float(ts[-1] - ts[0]), "mev_per_s": len(t) / 1e6 / float(ts[-1] - ts[0]),
             "mover_event_share": float((arr["obj"] > 0).mean()), "render_frames": int(len(ts)), "gt_frames": int(len(fi)),
             "camera_speed_mps": S.SEQS[name][1], "model": {"C": [C_MEAN, C_SIG, C_MIN, C_JIT], "refractory_s": REFRACT,
                                                         "noise_hz_per_px": NOISE_HZ, "log_eps": EPS}}
    (d / "stats.json").write_text(json.dumps(stats, indent=1))
    print(stats, flush=True)
    if not keep_render:
        shutil.rmtree(d / "render")


def self_check():
    """A bright bar moving 1 px per frame over a dark background: events only at its edges, right polarity,
    roughly log-contrast / C events per edge pixel crossing, labels from the instance mask."""
    H, Wd = 8, 40
    conv = None
    tot = []
    for i in range(20):
        g = np.full((H, Wd), 40, np.uint8)
        g[:, 5 + i:10 + i] = 200
        inst = np.zeros((H, Wd), np.uint8)
        inst[:, 5 + i:10 + i] = 1
        L = log_lum(g)
        if conv is None:
            conv = Converter(L, 0)
            conv.rng = np.random.default_rng(0)
        else:
            global NOISE_HZ
            nz, NOISE_HZ = NOISE_HZ, 0.0
            ev = conv.step(prevL, L, (i - 1) * 0.002, i * 0.002, prevI, inst)
            NOISE_HZ = nz
            tot.append(ev)
        prevL, prevI = L, inst
    t = np.concatenate([e[0] for e in tot])
    x = np.concatenate([e[1] for e in tot])
    p = np.concatenate([e[3] for e in tot])
    obj = np.concatenate([e[4] for e in tot])
    assert np.all(np.diff(np.concatenate([e[0] for e in tot])) >= 0)
    contrast = log_lum(np.array([200]))[0] - log_lum(np.array([40]))[0]
    per_px = len(t) / (19 * 2 * H)
    # the refractory period caps a 2 ms interval at 2 ms / REFRACT events per pixel
    assert 0.5 * min(contrast / C_MEAN, 0.002 / REFRACT) < per_px <= 0.002 / REFRACT + 1, (per_px, contrast / C_MEAN)
    # interval i: the bar's new leading column 9 + i turns ON, column 4 + i turns OFF (threshold jitter may add a
    # stray residual event elsewhere)
    good = sum(((e[1] == 9 + i) & e[3]).sum() + ((e[1] == 4 + i) & ~e[3]).sum() for i, e in enumerate(tot, 1))
    assert good >= 0.97 * len(t), (good, len(t))
    # an edge pixel's events take the nearer frame's id: about half of them belong to the bar
    assert 0.3 < (obj == 1).mean() < 0.7
    print(f"ok: {len(t)} events, {per_px:.1f} per edge pixel (contrast/C = {contrast / C_MEAN:.1f}), bar-labelled {(obj == 1).mean():.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--root", default="D:/datasets/liquidsim")
    ap.add_argument("--keep-render", action="store_true")
    a = ap.parse_args()
    if a.name == "check":
        self_check()
    else:
        convert(a.name, a.root, a.keep_render)
