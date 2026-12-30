"""Per-pixel mover segmentation (workstream G1): window features and small recurrent U-Nets.

Input per window, at half resolution (bin 2: 640x480 -> 320x240):
  4 image channels: log1p(+events), log1p(-events), latest timestamp, mean timestamp (both in [0,1] of
  the window, 0 where no event); 4 global channels broadcast to every pixel: IMU rotational flow over the
  window (fx*wy*dt, fy*wx*dt in binned px, wz*dt rad), dt / 10 ms.
Network: U-Net 3 levels down; at the 1/8-resolution bottleneck one of
  'gru'  ConvGRU cell (state carried across windows),
  'cfc'  convolutional CfC cell: h' = tanh(f1(z)) * g + tanh(f2(z)) * (1 - g), g = sigmoid(-a(z) * dt + b(z)),
         z = tanh(conv3x3([x, h])), with dt the elapsed time (in 10 ms units) since the previous window,
  'ff'   no recurrence (a conv block of matched size).
Parameter counts are matched to +-5% (asserted in self_check).

    PYTHONPATH=src .venv/Scripts/python -m liquidmap.pixelnet       # shape + param self-check
"""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

NIMG, NGLOB = 4, 4
DT_UNIT = 0.01           # s; dt is fed in units of 10 ms
IGNORE = 255             # label value of pixels without events


def window_features(t, x, y, p, t0, t1, shape, bin_=2, lab=None):
    """Events of one window -> (X float16 [4, H, W], Y uint8 [H, W] or None).
    t sorted ascending; p in {-1, +1} or {0, 1}; lab per event 1 mover / 0 static / -1 ignore.
    Y: 1 if >= 50% of a pixel's labelled events are mover events, 0 if fewer, IGNORE if it has none."""
    H, W = shape
    idx = (np.asarray(y) // bin_).astype(np.int64) * W + np.asarray(x) // bin_
    n = H * W
    tn = ((np.asarray(t, np.float64) - t0) / max(t1 - t0, 1e-9)).astype(np.float32)
    pos = np.asarray(p) > 0
    npos = np.bincount(idx[pos], minlength=n)
    nneg = np.bincount(idx[~pos], minlength=n)
    cnt = npos + nneg
    tlast = np.zeros(n, np.float32)
    tlast[idx] = tn                     # events are time-sorted, so the last write per pixel is the latest
    tmean = np.bincount(idx, tn, minlength=n) / np.maximum(cnt, 1)
    X = np.stack([np.log1p(npos), np.log1p(nneg), tlast, tmean]).reshape(4, H, W).astype(np.float16)
    if lab is None:
        return X, None
    lab = np.asarray(lab)
    nl = np.bincount(idx[lab >= 0], minlength=n)
    nm = np.bincount(idx[lab == 1], minlength=n)
    Y = np.where(nl == 0, IGNORE, (nm >= 0.5 * np.maximum(nl, 1)).astype(np.uint8)).astype(np.uint8)
    return X, Y.reshape(H, W)


def global_features(w_cam, dt, fx, fy, bin_=2):
    """Camera-frame angular velocity [N,3] rad/s and window length dt [N] s -> [N, 4] float32."""
    w_cam, dt = np.asarray(w_cam, np.float64), np.asarray(dt, np.float64)
    return np.stack([fx / bin_ * w_cam[:, 1] * dt / 10, fy / bin_ * w_cam[:, 0] * dt / 10, w_cam[:, 2] * dt * 10,
                     dt / DT_UNIT], 1).astype(np.float32)


def block(cin, cout):
    # no normalisation layers: GroupNorm cost 55% more step time on the RTX 4060 and BatchNorm complicates streaming
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


class ConvGRUCell(nn.Module):
    def __init__(self, cin, ch):
        super().__init__()
        self.ch = ch
        self.zr = nn.Conv2d(cin + ch, 2 * ch, 3, padding=1)
        self.n = nn.Conv2d(cin + ch, ch, 3, padding=1)

    def forward(self, x, h, dt):
        z, r = torch.sigmoid(self.zr(torch.cat((x, h), 1))).chunk(2, 1)
        n = torch.tanh(self.n(torch.cat((x, r * h), 1)))
        return (1 - z) * h + z * n


class ConvCfCCell(nn.Module):
    """CfC (Hasani et al. 2022, closed form with backbone) with convolutions as the linear maps."""

    def __init__(self, cin, ch, backbone):
        super().__init__()
        self.ch = ch
        self.backbone = nn.Conv2d(cin + ch, backbone, 3, padding=1)
        self.heads = nn.Conv2d(backbone, 4 * ch, 1)       # f1, f2, a, b

    def forward(self, x, h, dt):
        z = torch.tanh(self.backbone(torch.cat((x, h), 1)))
        f1, f2, a, b = self.heads(z).chunk(4, 1)
        g = torch.sigmoid(-a * dt.view(-1, 1, 1, 1) + b)
        return torch.tanh(f1) * g + torch.tanh(f2) * (1 - g)


class FFBlock(nn.Module):
    def __init__(self, cin, ch, mid):
        super().__init__()
        self.ch = ch
        self.net = nn.Sequential(nn.Conv2d(cin, mid, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(mid, ch, 3, padding=1), nn.Tanh())

    def forward(self, x, h, dt):
        return self.net(x)


C1, C2, C3 = 16, 32, 48
CELLS = {"gru": lambda: ConvGRUCell(C3, C3), "cfc": lambda: ConvCfCCell(C3, C3, 117), "ff": lambda: FFBlock(C3, C3, 144)}


def make_cell(cell, c3):
    """Bottleneck cell at width c3; the CfC backbone and FF mid widths scale with c3 from the matched defaults."""
    return {"gru": lambda: ConvGRUCell(c3, c3), "cfc": lambda: ConvCfCCell(c3, c3, max(2, round(117 * c3 / C3))),
            "ff": lambda: FFBlock(c3, c3, max(2, round(144 * c3 / C3)))}[cell]()


class PixelNet(nn.Module):
    def __init__(self, cell="gru", chans=(C1, C2, C3), nimg=NIMG):
        """chans: U-Net widths per level (capacity sweeps); nimg: image input channels (input ablations)."""
        super().__init__()
        self.kind = cell
        c1, c2, c3 = chans
        self.e1, self.e2, self.e3 = block(nimg + NGLOB, c1), block(c1, c2), block(c2, c3)
        self.cell = CELLS[cell]() if tuple(chans) == (C1, C2, C3) else make_cell(cell, c3)
        self.d3, self.d2, self.d1 = block(c3 + c3, c3), block(c3 + c2, c2), block(c2 + c1, c1)
        self.out = nn.Conv2d(c1, 1, 1)

    def init_state(self, x):
        B, _, H, W = x.shape
        return x.new_zeros(B, self.cell.ch, -(-H // 8), -(-W // 8))

    def step(self, x, g, dt, h):
        """x [B,4,H,W], g [B,4], dt [B] (10 ms units), h state -> (logits [B,H,W], h)."""
        H, W = x.shape[-2:]
        ph, pw = -H % 8, -W % 8
        x = torch.cat((x, g[:, :, None, None].expand(-1, -1, H, W).to(x.dtype)), 1)
        x = F.pad(x, (0, pw, 0, ph))
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        h = self.cell(F.max_pool2d(c, 2), h, dt)
        u = self.d3(torch.cat((F.interpolate(h, scale_factor=2.0), c), 1))
        u = self.d2(torch.cat((F.interpolate(u, scale_factor=2.0), b), 1))
        u = self.d1(torch.cat((F.interpolate(u, scale_factor=2.0), a), 1))
        return self.out(u)[:, 0, :H, :W], h

    def forward(self, X, G, DT, h=None):
        """X [B,T,4,H,W], G [B,T,4], DT [B,T] -> logits [B,T,H,W], final state."""
        h = self.init_state(X[:, 0]) if h is None else h
        outs = []
        for t in range(X.shape[1]):
            o, h = self.step(X[:, t], G[:, t], DT[:, t], h)
            outs.append(o)
        return torch.stack(outs, 1), h


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def self_check():
    counts = {k: n_params(PixelNet(k)) for k in CELLS}
    base = counts["gru"]
    assert all(abs(c / base - 1) <= 0.05 for c in counts.values()), counts
    for k in CELLS:
        m = PixelNet(k)
        X, G, DT = torch.randn(2, 3, 4, 180, 320), torch.randn(2, 3, 4), torch.ones(2, 3)
        y, h = m(X, G, DT)
        assert y.shape == (2, 3, 180, 320) and h.shape == (2, C3, 23, 40), (y.shape, h.shape)
    assert all(make_cell(k, C3).__class__ is CELLS[k]().__class__ and n_params(make_cell(k, C3)) == n_params(CELLS[k]()) for k in CELLS)
    m = PixelNet("gru", (4, 8, 12), nimg=6)
    assert m(torch.randn(1, 2, 6, 40, 64), torch.randn(1, 2, 4), torch.ones(1, 2))[0].shape == (1, 2, 40, 64)
    # features: pixel (1,2) gets a mover ON event and a static OFF event (50% -> mover), pixel (1,3) one static
    X, Y = window_features(np.array([0.0, 0.5, 1.0]), np.array([4, 5, 6]), np.array([2, 3, 2]), np.array([1, -1, 1]),
                           0.0, 1.0, (4, 4), lab=np.array([1, 0, 0]))
    assert X[0, 1, 2] == np.float16(np.log1p(1)) and X[1, 1, 2] == np.float16(np.log1p(1)) and X[2, 1, 2] == 0.5, X[:, 1, 2]
    assert abs(float(X[3, 1, 2]) - 0.25) < 1e-3 and Y[1, 2] == 1 and Y[1, 3] == 0 and Y[0, 0] == IGNORE and X[2, 1, 3] == 1.0
    print("ok params", counts)


if __name__ == "__main__":
    self_check()
