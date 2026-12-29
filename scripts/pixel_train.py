"""G1: per-pixel mover segmentation with a recurrent U-Net (liquidmap.pixelnet) on the synthetic fast-drone data.

Training data is the v2e simulator (the more realistic event model, results/sim_v2e); the in-house simulator's eval
sequences are a second test set. Windows: 5/10/20/50 ms, plus 'n' = a fixed event count per window (median dt
~10 ms on v2e train). Labels: exact per-event instance ids (simdata stores them), so no mask is reused in time,
then "moving now" (user decision 2026-12-28): an event is a mover only if its object moves >= 2 px on its own
(moving_now.NOW_PX) over the 50 ms centred on the nearest GT frame (100 Hz) to the window's middle. Paused
objects are static; objects whose motion is unknown (< 20 depth pixels visible) are ignored.

    PYTHONPATH=src .venv/Scripts/python scripts/pixel_train.py build [--workers 5]       # feature caches -> D:
    PYTHONPATH=src .venv/Scripts/python scripts/pixel_train.py build --drop 0.5 --tag w10 --sims v2e --seqs eval_0,eval_1
    PYTHONPATH=src .venv/Scripts/python scripts/pixel_train.py train gru w10 0 [--steps 1200]
    PYTHONPATH=src .venv/Scripts/python scripts/pixel_train.py predict gru_w10_s0 --drop 0.5   # extra test-time drop preds
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from liquidmap import pixelnet as pn  # noqa: E402
from liquidmap.phase1_baselines import IMU_DT, R_CI  # noqa: E402

CACHE = Path("D:/datasets/liquidmap_cache/pixel")
OUT = Path("results/pixel")
SIMS = {"v2e": "D:/datasets/liquidsim_v2e", "inhouse": "D:/datasets/liquidsim"}
SEQS = {"v2e": ["train_0", "train_1", "train_2", "val_0", "eval_0", "eval_1", "slow_0"], "inhouse": ["eval_0", "eval_1", "slow_0"]}
TRAIN, VAL = ["train_0", "train_1", "train_2"], "val_0"
TEST = [("v2e", "eval_0"), ("v2e", "eval_1"), ("v2e", "slow_0"), ("inhouse", "eval_0"), ("inhouse", "eval_1"), ("inhouse", "slow_0")]
WINDOWS = {"w5": 0.005, "w10": 0.01, "w20": 0.02, "w50": 0.05}
SHAPE = (240, 320)
CLIP, BURN = 16, 4          # windows per training clip; the first BURN get no loss (state warm-up)


def seq_obj(sim, name):
    from liquidmap import simdata
    return simdata.Sequence(Path(SIMS[sim]) / name)


def cdir(sim, name, tag, drop=0.0):
    return CACHE / sim / name / (tag if drop == 0 else f"{tag}_drop{int(round(drop * 100))}")


def count_n():
    """Events per window for the 'n' variant: median events per 10 ms window over v2e train (-> median dt ~10 ms)."""
    f = CACHE / "count_n.json"
    if f.exists():
        return json.loads(f.read_text())["n"]
    c = []
    for name in TRAIN:
        s = seq_obj("v2e", name)
        edges = np.arange(float(s.t[0]), float(s.t[-1]), 0.01)
        c.append(np.diff(np.searchsorted(s.t, edges.astype(np.float32))))
    n = int(np.median(np.concatenate(c)))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"n": n}))
    return n


def now_table(s, sim):
    """[n_frames, n_obj + 1] int8 per GT frame: 1 object moving now, 0 paused, -1 unknown (column 0 = static = 0)."""
    f = CACHE / sim / s.name / "now.npy"
    if f.exists():
        return np.load(f)
    from liquidmap.moving_now import NOW_PX, object_indep_px
    from liquidmap.phase1_baselines import undistort_lut
    lut = undistort_lut(s)
    near = lambda tq: int(np.argmin(np.abs(s.frame_ts - tq)))  # noqa: E731
    tab = np.full((len(s.frame_ts), len(s.mover_names) + 1), -1, np.int8)
    tab[:, 0] = 0
    for i, ts in enumerate(s.frame_ts):
        for o, (ip, _) in object_indep_px(s, i, near(ts - 0.025), near(ts + 0.025), lut).items():
            tab[i, o] = ip >= NOW_PX
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, tab)
    return tab


def write_windows(s, bounds, d, drop, seed, ranges=None, now=None):
    """bounds [N,2] (t0, t1); ranges optional [N,2] event index ranges (else from searchsorted)."""
    d.mkdir(parents=True, exist_ok=True)
    N = len(bounds)
    X = np.lib.format.open_memmap(d / "X.tmp.npy", "w+", np.float16, (N, 4) + SHAPE)
    Y = np.lib.format.open_memmap(d / "Y.tmp.npy", "w+", np.uint8, (N,) + SHAPE)
    rng = np.random.default_rng(seed)
    if ranges is None:
        ranges = np.stack([np.searchsorted(s.t, bounds[:, 0].astype(np.float32)), np.searchsorted(s.t, bounds[:, 1].astype(np.float32))], 1)
    nev = np.zeros(N, np.int64)
    for i, ((t0, t1), (a, b)) in enumerate(zip(bounds, ranges)):
        t = np.asarray(s.t[a:b], np.float64)
        x, y = s.xy[a:b, 0].astype(np.int64), s.xy[a:b, 1].astype(np.int64)
        fi = int(np.argmin(np.abs(s.frame_ts - 0.5 * (t0 + t1))))
        p, lab = s.p[a:b].astype(np.int8), now[fi][s.obj[a:b]]
        if drop:
            k = rng.random(len(t)) >= drop
            t, x, y, p, lab = t[k], x[k], y[k], p[k], lab[k]
        X[i], Y[i] = pn.window_features(t, x, y, p, t0, t1, SHAPE, 2, lab)
        nev[i] = len(t)
    X.flush(), Y.flush()
    del X, Y
    mid = bounds.mean(1)
    w = s.gyro_at(mid + IMU_DT) @ R_CI.T
    G = pn.global_features(w, bounds[:, 1] - bounds[:, 0], s.K[0, 0], s.K[1, 1])
    np.savez(d / "meta.npz", t0=bounds[:, 0], t1=bounds[:, 1], g=G, nev=nev)
    os.replace(d / "X.tmp.npy", d / "X.npy")
    os.replace(d / "Y.tmp.npy", d / "Y.npy")


def build_job(a):
    sim, name, tags, drop = a
    s = seq_obj(sim, name)
    t_first, t_last = float(s.t[0]), float(s.t[-1])
    seed = sum(name.encode()) + int(drop * 100)
    now = now_table(s, sim)
    for tag in tags:
        d = cdir(sim, name, tag, drop)
        if (d / "Y.npy").exists():
            continue
        tic = time.time()
        if tag == "n":
            # with test-time drop the window still holds ~N *kept* events (N / (1 - drop) raw, thinned iid), so dt grows
            n = int(round(count_n() / (1 - drop)))
            starts = np.arange(0, len(s.t) - n, n)
            ranges = np.stack([starts, starts + n], 1)
            tt = np.asarray(s.t[np.r_[starts, starts[-1] + n]], np.float64)
            bounds = np.stack([tt[:-1], tt[1:]], 1)
            write_windows(s, bounds, d, drop, seed, ranges, now)
        else:
            w = WINDOWS[tag]
            nw = int((t_last - t_first) // w)
            t0 = t_first + w * np.arange(nw)
            write_windows(s, np.stack([t0, t0 + w], 1), d, drop, seed, now=now)
        print(sim, name, tag, drop, f"{time.time() - tic:.0f}s", flush=True)


def build(workers, tags, sims, seqs, drop):
    if "n" in tags:
        count_n()
    jobs = [(sim, n, tags, drop) for sim in sims for n in SEQS[sim] if seqs is None or n in seqs]
    with Pool(workers) as p:
        list(p.imap_unordered(build_job, jobs))


# ---------------------------------------------------------------- data access
class Cached:
    def __init__(self, sim, name, tag, drop=0.0):
        d = cdir(sim, name, tag, drop)
        self.X = np.load(d / "X.npy", mmap_mode="r")
        self.Y = np.load(d / "Y.npy", mmap_mode="r")
        m = np.load(d / "meta.npz")
        self.t0, self.t1, self.G, self.nev = m["t0"], m["t1"], m["g"], m["nev"]
        # elapsed time since the previous window's end, in 10 ms units (= window length for contiguous windows)
        self.DT = ((self.t1 - self.t0) / pn.DT_UNIT).astype(np.float32)
        self.n = len(self.t0)


def to_gpu(c, dev="cuda"):
    """Copy a Cached sequence onto the GPU once (fp16 X, uint8 Y) so training/validation never touch the disk."""
    import torch
    c.X, c.Y = torch.from_numpy(np.asarray(c.X)).to(dev), torch.from_numpy(np.asarray(c.Y)).to(dev)
    c.G, c.DT = torch.from_numpy(c.G).to(dev), torch.from_numpy(c.DT).to(dev)
    return c


def predict(model, c, dev, bs=8):
    """uint8 scores 255 * sqrt(probability) [N, H, W] as a GPU tensor for every window of Cached c: clips of CLIP windows,
    stride CLIP - BURN; the first BURN windows of each later clip are warm-up only (same context as in training)."""
    import torch
    out = torch.zeros((c.n,) + tuple(c.X.shape[-2:]), dtype=torch.uint8, device=dev)
    starts = list(range(0, max(c.n - CLIP, 0) + 1, CLIP - BURN))
    if starts[-1] + CLIP < c.n:
        starts.append(c.n - CLIP)
    model.eval()
    done, L = 0, min(CLIP, c.n)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for k in range(0, len(starts), bs):
            ss = starts[k:k + bs]
            X = torch.stack([torch.as_tensor(c.X[s:s + L]) for s in ss]).to(dev).float()
            G = torch.stack([torch.as_tensor(c.G[s:s + L]) for s in ss]).to(dev)
            DT = torch.stack([torch.as_tensor(c.DT[s:s + L]) for s in ss]).to(dev)
            # stored as 255 * sqrt(p): monotonic, with finer levels at the low probabilities where thresholds fall
            P = (torch.sigmoid(model(X, G, DT)[0].float()).sqrt() * 255 + 0.5).to(torch.uint8)
            for j, s in enumerate(ss):
                lo = max(done - s, 0 if s == 0 else BURN)   # every filled window has >= BURN windows of context
                out[s + lo:s + L] = P[j, lo:]
                done = s + L
    return out


def val_ap(model, cv, dev):
    """Average precision on val event pixels, from 256-level score histograms (on the GPU)."""
    import torch
    P = predict(model, cv, dev).long()
    Y = torch.as_tensor(cv.Y).to(dev)
    pos = torch.bincount(P[Y == 1], minlength=256).double().flip(0)
    neg = torch.bincount(P[Y == 0], minlength=256).double().flip(0)
    tp, fp = pos.cumsum(0), neg.cumsum(0)
    return float((tp / (tp + fp).clamp(min=1) * pos).sum() / pos.sum().clamp(min=1))


def train(arm, tag, seed, steps, bs=4, lr=2e-3, pos_weight=1.0):
    import torch
    torch.backends.cudnn.benchmark = True
    run = f"{arm}_{tag}_s{seed}"
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = "cuda"
    tr = [to_gpu(Cached("v2e", n, tag)) for n in TRAIN]
    cv = to_gpu(Cached("v2e", VAL, tag))
    w = np.array([c.n - CLIP for c in tr], float)
    model = pn.PixelNet(arm).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    log, best, best_state = [], -1.0, None
    tic = time.time()
    evals = set(np.linspace(steps // 4, steps, 4).astype(int).tolist())
    run_loss = 0.0
    t_data = t_comp = 0.0
    for it in range(1, steps + 1):
        torch.cuda.synchronize(); ta = time.time()
        model.train()
        ks = rng.choice(len(tr), bs, p=w / w.sum())
        ss = [rng.integers(0, tr[k].n - CLIP + 1) for k in ks]
        X = torch.stack([tr[k].X[s:s + CLIP] for k, s in zip(ks, ss)]).float()
        Y = torch.stack([tr[k].Y[s:s + CLIP] for k, s in zip(ks, ss)])
        G = torch.stack([tr[k].G[s:s + CLIP] for k, s in zip(ks, ss)])
        DT = torch.stack([tr[k].DT[s:s + CLIP] for k, s in zip(ks, ss)])
        if rng.random() < 0.5:   # horizontal flip: rotation about camera y and z change sign
            X, Y = X.flip(-1), Y.flip(-1)
            G[..., 0], G[..., 2] = -G[..., 0], -G[..., 2]
        if rng.random() < 0.5:   # vertical flip: rotation about camera x and z change sign
            X, Y = X.flip(-2), Y.flip(-2)
            G[..., 1], G[..., 2] = -G[..., 1], -G[..., 2]
        torch.cuda.synchronize(); tb = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            logit = model(X, G, DT)[0][:, BURN:].float()
        y = Y[:, BURN:]
        m = y != pn.IGNORE
        yt = (y == 1).float()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logit[m], yt[m], pos_weight=torch.tensor(pos_weight, device=dev))
        pr = torch.sigmoid(logit) * m
        dice = 1 - (2 * (pr * yt).sum() + 1) / (pr.sum() + (yt * m).sum() + 1)
        loss = bce + dice
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss += float(loss)
        t_data += tb - ta
        t_comp += time.time() - tb
        if it in evals:
            ap = val_ap(model, cv, dev)
            log.append({"step": it, "loss": run_loss / (steps // 4), "val_ap": ap, "s": time.time() - tic})
            run_loss = 0.0
            print(run, log[-1], flush=True)
            if ap > best:
                best, best_state = ap, {k: v.detach().clone() for k, v in model.state_dict().items()}
    train_s = time.time() - tic
    del tr, cv
    torch.cuda.empty_cache()
    model.load_state_dict(best_state)
    torch.save(best_state, OUT / "runs" / f"{run}.pt")
    predict_all(model, run, tag, dev)
    info = {"run": run, "arm": arm, "tag": tag, "seed": seed, "steps": steps, "params": pn.n_params(model), "best_val_ap": best,
            "log": log, "train_s": train_s, "data_s": t_data, "compute_s": t_comp, "val_s": train_s - t_data - t_comp, "total_s": time.time() - tic}
    (OUT / "runs" / f"{run}.json").write_text(json.dumps(info, indent=1))
    print("done", run, "val_ap", round(best, 4), f"train {train_s:.0f}s total {time.time() - tic:.0f}s", flush=True)


def predict_all(model, run, tag, dev, drop=0.0, which=None):
    pdir = CACHE / "preds" / run
    pdir.mkdir(parents=True, exist_ok=True)
    for sim, name in which or ([("v2e", VAL)] + TEST):
        c = Cached(sim, name, tag, drop)
        P = predict(model, c, dev).cpu().numpy()
        sfx = "" if drop == 0 else f"_drop{int(round(drop * 100))}"
        np.save(pdir / f"{sim}_{name}{sfx}.npy", P)


def load_model(run, dev="cuda"):
    import torch
    arm = run.split("_")[0]
    m = pn.PixelNet(arm).to(dev)
    m.load_state_dict(torch.load(OUT / "runs" / f"{run}.pt", map_location=dev))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--tags", default="w5,w10,w20,w50,n")
    ap.add_argument("--sims", default="v2e,inhouse")
    ap.add_argument("--seqs", default=None)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--pos_weight", type=float, default=1.0)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.workers, a.tags.split(","), a.sims.split(","), a.seqs.split(",") if a.seqs else None, a.drop)
    elif a.cmd == "train":
        train(a.args[0], a.args[1], int(a.args[2]), a.steps, lr=a.lr, pos_weight=a.pos_weight)
    elif a.cmd == "predict":
        run = a.args[0]
        predict_all(load_model(run), run, run.split("_")[1], "cuda", a.drop,
                    [tuple(x.split(":")) for x in a.seqs.split(",")] if a.seqs else None)
    else:
        raise SystemExit(a.cmd)
