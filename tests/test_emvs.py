import numpy as np

from liquidmap import emvs


def test_plane_depth_recovered():
    rng = np.random.default_rng(0)
    W, H = 320, 240
    K = np.array([[280.0, 0, 160], [0, 280.0, 120], [0, 0, 1]])
    D = np.array([-0.1, 0.2, 0.0, 0.0])
    z_true = 1.2
    pts = np.column_stack([rng.uniform(-0.6, 0.6, 400), rng.uniform(-0.45, 0.45, 400), np.full(400, z_true)])

    frame_ts = np.linspace(0, 0.2, 13)
    T_wcs = []
    for s in np.linspace(-0.05, 0.05, len(frame_ts)):  # camera translates 10 cm along x
        T = np.eye(4)
        T[0, 3] = s
        T_wcs.append(T)
    T_wcs = np.array(T_wcs)

    t, x, y = [], [], []
    for ti in np.linspace(0, 0.2, 200):
        Tc = emvs.interp_pose(frame_ts, T_wcs, ti)
        Pc = pts - Tc[:3, 3]  # rotation is identity
        xd, yd = emvs.distort(Pc[:, 0] / Pc[:, 2], Pc[:, 1] / Pc[:, 2], D)
        u, v = np.round(K[0, 0] * xd + K[0, 2]), np.round(K[1, 1] * yd + K[1, 2])
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        t += [np.full(ok.sum(), ti)]
        x += [u[ok]]
        y += [v[ok]]
    t, x, y = np.concatenate(t), np.concatenate(x).astype(int), np.concatenate(y).astype(int)

    depths = emvs.inverse_depth_planes(0.4, 4.0, 80)
    lut = emvs.undistort_lut(K, D, W, H)
    dsi = emvs.build_dsi(t, x, y, frame_ts, T_wcs, T_wcs[len(T_wcs) // 2], K, D, lut, depths, W, H)
    conf, depth = emvs.dsi_maxima(dsi, depths)
    est = emvs.semi_dense(conf, depth, C=20, ksize=5, median=3)
    vals = est[est > 0]
    assert len(vals) > 200
    assert abs(np.median(vals) - z_true) / z_true < 0.05
