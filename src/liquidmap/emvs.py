"""EMVS-style event depth (Rebecq et al., IJCV 2018): space-sweep ray voting into a Disparity Space
Image (DSI) at a reference view, with known camera poses.

The DSI is indexed by the reference camera's *raw (distorted)* pixel grid so the output aligns
directly with EVIMO2 GT depth and masks. Depth planes are fronto-parallel in the reference frame,
spaced uniformly in inverse depth.
"""

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

torch.set_num_threads(4)


def undistort_lut(K, D, width, height):
    """Normalized (undistorted) bearing (x, y) for every integer pixel: array [H, W, 2]."""
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    pts = np.stack([u, v], -1).reshape(-1, 1, 2).astype(np.float64)
    return cv2.undistortPoints(pts, K, D).reshape(height, width, 2)


def distort(xn, yn, D):
    """Radtan (k1, k2, p1, p2[, k3]) forward distortion of normalized coordinates."""
    k1, k2, p1, p2 = D[:4]
    k3 = D[4] if len(D) > 4 else 0.0
    r2 = xn * xn + yn * yn
    rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return (xn * rad + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn),
            yn * rad + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn)


def interp_pose(frame_ts, T_wcs, t):
    """Camera->world 4x4 at time t: linear translation, slerp rotation between bracketing frames."""
    i = int(np.clip(np.searchsorted(frame_ts, t), 1, len(frame_ts) - 1))
    a = float(np.clip((t - frame_ts[i - 1]) / (frame_ts[i] - frame_ts[i - 1]), 0, 1))
    T0, T1 = T_wcs[i - 1], T_wcs[i]
    dR = Rotation.from_matrix(T0[:3, :3].T @ T1[:3, :3]).as_rotvec()
    T = np.eye(4)
    T[:3, :3] = T0[:3, :3] @ Rotation.from_rotvec(a * dR).as_matrix()
    T[:3, 3] = (1 - a) * T0[:3, 3] + a * T1[:3, 3]
    return T


def inverse_depth_planes(zmin, zmax, n):
    return 1.0 / np.linspace(1.0 / zmin, 1.0 / zmax, n)


def build_dsi(t, x, y, frame_ts, T_wcs, T_wr, K, D, lut, depths, width, height, slice_dt=0.002):
    """Vote every event's viewing ray into the DSI [n_depths, H, W] (float32, bilinear votes).

    Events are grouped into slices of slice_dt seconds that share one interpolated pose.
    """
    nd = len(depths)
    vol = torch.zeros(nd * height * width, dtype=torch.float32)
    T_rw = np.linalg.inv(T_wr)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    plane_off = (np.arange(nd) * height * width)[None, :]
    bins = np.floor((t - t[0]) / slice_dt).astype(np.int64)
    cuts = np.flatnonzero(np.diff(bins)) + 1
    for sl in np.split(np.arange(len(t)), cuts):
        if len(sl) == 0:
            continue
        T_rc = T_rw @ interp_pose(frame_ts, T_wcs, t[sl].mean())
        R, C = T_rc[:3, :3], T_rc[:3, 3]
        b = lut[y[sl], x[sl]]
        f = np.column_stack([b, np.ones(len(sl))]) @ R.T          # ray directions in ref frame
        lam = (depths[None, :] - C[2]) / f[:, 2:3]                   # [n, nd]
        xn = (C[0] + lam * f[:, 0:1]) / depths[None, :]
        yn = (C[1] + lam * f[:, 1:2]) / depths[None, :]
        xd, yd = distort(xn, yn, D)
        px, py = fx * xd + cx, fy * yd + cy
        ok = (lam > 0) & (px >= 0) & (px < width - 1) & (py >= 0) & (py < height - 1)
        px, py, off = px[ok], py[ok], np.broadcast_to(plane_off, ok.shape)[ok]
        x0, y0 = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
        ax, ay = (px - x0).astype(np.float32), (py - y0).astype(np.float32)
        base = off + y0 * width + x0
        idx = np.concatenate([base, base + 1, base + width, base + width + 1])
        w = np.concatenate([(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay])
        vol.index_add_(0, torch.from_numpy(idx), torch.from_numpy(w))
    return vol.view(nd, height, width).numpy()


def dsi_maxima(dsi, depths):
    """Per-pixel confidence (max votes) and depth at the max, refined by a parabola in inverse depth."""
    k = dsi.argmax(0)
    conf = np.take_along_axis(dsi, k[None], 0)[0]
    km, kp = np.clip(k - 1, 0, len(depths) - 1), np.clip(k + 1, 0, len(depths) - 1)
    cm = np.take_along_axis(dsi, km[None], 0)[0]
    cp = np.take_along_axis(dsi, kp[None], 0)[0]
    den = cm - 2 * conf + cp
    shift = np.where((den < 0) & (k > 0) & (k < len(depths) - 1), 0.5 * (cm - cp) / np.where(den == 0, 1, den), 0)
    inv = 1.0 / depths
    inv_k = np.interp(k + np.clip(shift, -0.5, 0.5), np.arange(len(depths)), inv)
    return conf.astype(np.float32), (1.0 / inv_k).astype(np.float32)


def semi_dense(conf, depth, C=5.0, ksize=5, median=5):
    """EMVS extraction: adaptive Gaussian threshold on the 8-bit confidence map, then median filter.

    Returns depth map (metres, 0 = no estimate).
    """
    c8 = cv2.normalize(conf, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    mask = cv2.adaptiveThreshold(c8, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, ksize, -C) > 0
    d = cv2.medianBlur(depth.astype(np.float32), median) if median > 1 else depth
    return np.where(mask, d, 0).astype(np.float32)


def events(seq, t0, t1):
    """Like Sequence.events, but correct when the recording does not start at t=0.

    Workaround: evimo.Sequence.event_range assumes the coarse index starts at t=0; on e.g.
    scene13_dyn_test_05 (t starts at 2.25 s) it indexes out of range. Binary search on the mmap instead.
    """
    a, b = np.searchsorted(seq.t, [t0, t1])
    p = seq.p[a:b].astype(np.int8).ravel()
    return (np.asarray(seq.t[a:b], np.float64).ravel(), seq.xy[a:b, 0].astype(np.int32),
            seq.xy[a:b, 1].astype(np.int32), 2 * p - 1)

