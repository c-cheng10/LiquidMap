"""Rendered 500 Hz frames -> events with v2e's DVS emulator (v2ecore.emulator.EventEmulator), same output layout
as to_events.py (simdata.py reads it with LIQUIDSIM_ROOT=D:/datasets/liquidsim_v2e).

    PYTHONPATH=src .venv-v2e/Scripts/python scripts/sim/to_events_v2e.py train_0 [--root D:/datasets/liquidsim_v2e] [--keep-render]
    PYTHONPATH=src .venv-v2e/Scripts/python scripts/sim/to_events_v2e.py check      # wiring self-check
    PYTHONPATH=src .venv-v2e/Scripts/python scripts/sim/to_events_v2e.py gtcheck    # GT equals D:/datasets/liquidsim

Runs in the separate Python 3.14 venv (.venv-v2e: v2e 1.8.5, torch 2.16 cu132). Everything except the event model
(GT depth/mask/grey, IMU, info, stats) is to_events.convert(), with its Converter swapped for the v2e wrapper below.

Input: the 500 Hz luma, sRGB-decoded to linear intensity and scaled to 0-255 (float), with the true render
timestamps, one generate_events() call per frame, no SloMo. Linear input keeps the threshold meaning the same as
the in-house model (log of linear intensity); v2e's lin_log is linear below 20 DN, its dark-region handling.

v2e parameters (PARAMS): pos/neg threshold 0.2, sigma 0.03 (per-pixel mismatch, as in-house); photoreceptor
cutoff 200 Hz (v2e's intensity-dependent 1st-order IIR, tau = 0.8 ms / inten; at a 2 ms step its update clamps
to 1, i.e. no filtering, for pixels brighter than ~90 linear DN (sRGB ~165); darker pixels lag; true 200 Hz
bandwidth on bright pixels would need upsampling, which the task rules out);
leak 0.1 Hz/px (v2e default, 10% jitter); shot noise 1 Hz/px in the darkest pixels, 0.25 Hz in the brightest
(v2e's intensity factor), Poisson; refractory 0.3 ms (as in-house); seed = the in-house seed.
v2e stamps events at N linearly spaced times in each 2 ms interval (N = the most events any pixel fired), not at
interpolated crossings; shot noise gets the interval's last stamp.

Labels: each event takes the GT instance id at its pixel in the nearer of its two frames (t > midpoint -> frame i,
else frame i-1), the in-house rule. Masks exist for every rendered frame, so this is exact to one frame (2 ms).
Not "the frame at or before": v2e spreads a pixel's N events over the interval at t0 + k*dt/N, so that rule
would label (N-1)/N of a mover's leading-edge events as background (check: 10% of the bar's ON edge).
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from v2ecore.emulator import EventEmulator

sys.path.insert(0, str(Path(__file__).parent))
import to_events as T  # noqa: E402

PARAMS = dict(pos_thres=0.2, neg_thres=0.2, sigma_thres=0.03, cutoff_hz=200.0, leak_rate_hz=0.1, leak_jitter_fraction=0.1,
              shot_noise_rate_hz=1.0, refractory_period_s=3e-4, noise_rate_cov_decades=0.1)


def linear255(gray):
    """sRGB luma uint8 -> linear intensity, 0-255 float (replaces to_events.log_lum: v2e takes linear DN)."""
    g = gray.astype(np.float64) / 255
    return 255 * np.where(g <= 0.04045, g / 12.92, ((g + 0.055) / 1.055) ** 2.4)


class V2EConverter:
    """to_events.Converter's interface around v2e: built on the first frame (t = 0), step() per frame interval."""

    def __init__(self, F0, seed, t0=0.0):
        self.em = EventEmulator(**PARAMS, seed=seed, output_width=F0.shape[1], output_height=F0.shape[0], device="cuda")
        self.em.t_previous = t0
        assert self.em.generate_events(F0, t0) is None

    def step(self, F0, F1, t0, t1, inst0, inst1):
        ev = self.em.generate_events(F1, t1)
        if ev is None or not len(ev):
            return None
        ev = ev[np.argsort(ev[:, 0], kind="stable")]
        t, x, y = ev[:, 0].astype(np.float64), ev[:, 1].astype(np.int64), ev[:, 2].astype(np.int64)
        obj = np.where(t > 0.5 * (t0 + t1), inst1[y, x], inst0[y, x])
        return t, x, y, ev[:, 3] > 0, obj


def convert(name, root, keep_render):
    logging.disable(logging.WARNING)   # v2e warns every frame that a 2 ms step exceeds the 0.8 ms filter tau (see docstring)
    T.log_lum, T.Converter = linear255, V2EConverter
    T.convert(name, root, keep_render)
    f = Path(root) / name / "stats.json"
    s = json.loads(f.read_text())
    s["model"] = {"simulator": "v2e 1.8.5 EventEmulator", "input": "sRGB-decoded linear luma x255, 500 Hz, no SloMo",
                  "label_rule": "GT instance id at the nearer of the two frames"} | PARAMS
    f.write_text(json.dumps(s, indent=1))
    print("model", s["model"], flush=True)


def gt_check(name, root, ref="D:/datasets/liquidsim"):
    """The re-render must reproduce the in-house data's GT: identical poses; masks and depth equal up to RTX
    nondeterminism at silhouettes (per frame < 0.5% of pixels with a different id or > 1% depth difference; worst seen: 0.2%, 624 px
    at 3-5 m in one eval_1 frame)."""
    a, b = Path(root) / name, Path(ref) / name
    pa, pb = np.load(a / "poses.npz"), np.load(b / "poses.npz")
    assert all(np.array_equal(pa[k], pb[k]) for k in ("t", "T_wc", "T_wo")), "poses differ"
    ma, mb, da, db = (np.load(p / f) for f in ("dataset_mask.npz", "dataset_depth.npz") for p in (a, b))
    assert ma.files == mb.files and da.files == db.files
    mask_bad = [(ma[k] != mb[k]).mean() for k in ma.files]
    depth_bad = [(np.abs(da[k].astype(np.int32) - db[k]) > 0.01 * np.maximum(db[k], 1)).mean() for k in da.files]
    print(f"gt {name}: poses identical, {len(ma.files)} frames; pixels with a different mask id: mean {np.mean(mask_bad):.1e}, "
          f"worst frame {max(mask_bad):.1e}; with > 1% depth difference: mean {np.mean(depth_bad):.1e}, worst {max(depth_bad):.1e}", flush=True)
    assert max(mask_bad) < 5e-3 and max(depth_bad) < 5e-3


def self_check():
    """A moving bright bar (lower contrast than to_events.self_check: v2e carries refractory-capped events into later
    frames instead of dropping them), through v2e: events at the bar's edges with the right
    polarity, about log-contrast / 0.2 per edge pixel, and about half of the leading edge labelled as the bar."""
    H, W = 8, 40
    conv, prev, out = None, None, []
    for i in range(20):
        g = np.full((H, W), 100, np.uint8)   # low contrast: ~4 events per edge, under the refractory cap
        g[:, 5 + i:10 + i] = 150
        inst = np.zeros((H, W), np.uint8)
        inst[:, 5 + i:10 + i] = 1
        F = linear255(g)
        if conv is None:
            conv = V2EConverter(F, 1)
            conv.em.shot_noise_rate_hz = conv.em.leak_rate_hz = conv.em.cutoff_hz = 0.0   # wiring check: ideal pixel
        else:
            ev = conv.step(prev[0], F, (i - 1) * 0.002, i * 0.002, prev[1], inst)
            out.append(ev)
        prev = (F, inst)
    t = np.concatenate([e[0] for e in out])
    assert np.all(np.diff(t) >= 0)
    contrast = np.log(linear255(np.array([150]))[0] / linear255(np.array([100]))[0])
    per_px = len(t) / (19 * 2 * H)
    assert 0.5 * contrast / 0.2 < per_px < 1.5 * contrast / 0.2, (per_px, contrast / 0.2)
    good = sum(((e[1] == 9 + i) & e[3]).sum() + ((e[1] == 4 + i) & ~e[3]).sum() for i, e in enumerate(out, 1))
    assert good >= 0.9 * len(t), (good, len(t))   # threshold mismatch leaves some residual events one frame late
    lead = np.concatenate([e[4][e[3]] for e in out])
    assert 0.3 < (lead == 1).mean() < 0.8, (lead == 1).mean()
    print(f"ok: {len(t)} events, {per_px:.1f} per edge pixel (contrast/C = {contrast / 0.2:.1f}), ON edge labelled bar {(lead == 1).mean():.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--root", default="D:/datasets/liquidsim_v2e")
    ap.add_argument("--keep-render", action="store_true")
    a = ap.parse_args()
    if a.name == "check":
        self_check()
    elif a.name == "gtcheck":
        for n in ("train_0", "train_1", "train_2", "val_0", "eval_0", "eval_1", "slow_0"):
            gt_check(n, a.root)
    else:
        convert(a.name, a.root, a.keep_render)
