"""Audit batch B (docs/AUDIT.md): the per-pixel detector (G1) under a multi-sequence selection protocol.

Selection protocol (replaces G1's single val_0 sequence): 4-fold leave-one-sequence-out cross-validation over the
four non-eval v2e sequences (train_0, train_1, train_2, val_0). Every fold model trains on three of them for a fixed
number of steps (no checkpoint picking) and predicts the held-out one. Map settings (threshold, k-rule, half-life,
soft flags, fusion with conflict2) are chosen on the pooled out-of-fold (OOF) maps: the most ghost removal with the
macro unseen-static-recall loss <= 2 points. Eval (eval_0, eval_1 fast; slow_0 control) is scored once per final
choice. Replicates are fold models (seed = 100 * seed_index + fold), so one config has 4 (or 8) trained nets.

    PYTHONPATH=src .venv/Scripts/python scripts/audit_b.py train <cfg> <fold> [seed]   # one fold model (GPU)
    PYTHONPATH=src .venv/Scripts/python scripts/audit_b.py queue <cfg,cfg,...> [seeds]  # all folds, skips done runs
    PYTHONPATH=src .venv/Scripts/python scripts/audit_b.py build_aux | build_win | build_drop   # CPU caches
    PYTHONPATH=src .venv/Scripts/python scripts/audit_b.py mapbase                  # fixed decay / conflict2 grids
    PYTHONPATH=src .venv/Scripts/python scripts/audit_b.py mapsel <cfg> [full]      # OOF map sweep for a config
    PYTHONPATH=src .venv/Scripts/python scripts/audit_b.py mapeval <cfg,...>        # chosen settings on eval (once)
    PYTHONPATH=src .venv/Scripts/python scripts/audit_b.py report | figure | selfcheck
"""

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "sim"))
import pixel_train as pt  # noqa: E402
import pixel_eval as pe  # noqa: E402
from liquidmap import pixelnet as pn  # noqa: E402

AB = Path("D:/datasets/liquidmap_cache/audit_b")
OUT = Path("results/audit_b")
FOLDS = ["train_0", "train_1", "train_2", "val_0"]
TESTS = ["eval_0", "eval_1", "slow_0"]
NEW_TAGS = {"w25": 0.025, "w100": 0.1}
pt.WINDOWS.update(NEW_TAGS)
_cdir = pt._orig_cdir = getattr(pt, "_orig_cdir", pt.cdir)   # idempotent: audit_b can be imported twice (__main__ + module)


def cdir(sim, name, tag, drop=0.0):
    """New caches (windows 25/100 ms, the drop-training draws, held-out drop sets) live under AB; old ones stay."""
    d = _cdir(sim, name, tag, drop)
    alt = AB / d.relative_to(pt.CACHE)
    return alt if (tag in NEW_TAGS or "_r" in tag or alt.exists() or not d.exists()) else d


pt.cdir = cdir

DEFAULT = dict(arm="gru", tag="w10", steps=800, lr=2e-3, sw=1.0, samp="uniform", chans=None, inp=(), drop=None)
CAP = {"c5k": (2, 4, 6), "c20k": (5, 9, 13), "c80k": (9, 17, 26)}
CONFIGS = {
    # G1 recipe under CV (the reference arms)
    "gru": {}, "ff": {"arm": "ff"}, "cfc": {"arm": "cfc"},
    # training changes aimed at static loss (priority 2)
    "gru_sw3": {"sw": 3.0}, "gru_sw10": {"sw": 10.0}, "gru_samp": {"samp": "static2"},
    "gru_lr1e-3": {"lr": 1e-3}, "gru_lr4e-3": {"lr": 4e-3}, "gru_s1600": {"steps": 1600}, "gru_s3200": {"steps": 3200}, "ff_s1600": {"arm": "ff", "steps": 1600},
    # capacity (priority 3)
    **{f"{a}_{c}": {"arm": a, "chans": ch} for a in ("gru", "ff") for c, ch in CAP.items()},
    # inputs (priority 4)
    "gru_nogyro": {"inp": ("nogyro",)}, "gru_flow": {"inp": ("flow",)}, "gru_depth": {"inp": ("depth",)},
    "gru_nocount": {"inp": ("nocount",)},
    # drop training and windows (priority 5)
    "gru_dropfix": {"drop": "fixed"}, "gru_dropres": {"drop": "resample"},
    "gru_w25": {"tag": "w25"}, "gru_w100": {"tag": "w100"},
}


def cfg(name):
    if name not in CONFIGS and name.startswith("opt"):
        CONFIGS.update(json.loads((OUT / "opt_configs.json").read_text()))
    return DEFAULT | CONFIGS[name]


def run_name(c, fold, seed=0):
    return f"{c}_f{fold}" + ("" if seed == 0 else f"_s{seed}")


def runs_of(c, seeds=None):
    out = sorted(p.stem for p in (OUT / "runs").glob(f"{c}_f*.json") if p.stem.rsplit("_f", 1)[0] == c)
    return [r for r in out if seeds is None or seed_of(r) in seeds]


def seed_of(run):
    t = run.rsplit("_f", 1)[1].split("_s")
    return int(t[1]) if len(t) > 1 else 0


def fold_of(run):
    return int(run.rsplit("_f", 1)[1].split("_")[0])


# ---------------------------------------------------------------- privileged inputs: GT ego-flow and depth (CPU cache)
def aux_file(name, tag):
    return AB / "v2e" / name / f"{tag}_aux.npy"


def build_aux_one(a):
    """[N, 3, H, W] fp16 per window: GT ego-motion flow (u, v; half-res px / 10) over the window if the whole scene were
    static, from the depth and poses of the GT frames around the window start, and inverse depth (1/m, 0 = none)."""
    name, tag = a
    f = aux_file(name, tag)
    if f.exists():
        return
    s = pt.seq_obj("v2e", name)
    c = pt.Cached("v2e", name, tag)
    H, W = pt.SHAPE
    vv, uu = np.mgrid[0:H, 0:W]
    xf, yf = 2 * uu + 0.5, 2 * vv + 0.5
    Ki = np.linalg.inv(s.K)
    rays = np.stack([xf, yf, np.ones_like(xf)], -1).reshape(-1, 3) @ Ki.T
    f.parent.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(str(f) + ".tmp.npy", "w+", np.float16, (c.n, 3, H, W))
    memo = {}

    def depth(i):
        if i not in memo:
            memo.clear()
            d = s.depth_m(i)[2 * vv, 2 * uu]
            memo[i] = np.where(d > pe.MAX_DEPTH, 0, d).astype(np.float64)
        return memo[i]
    nf = len(s.frame_ts)
    for k in range(c.n):
        t0, t1 = c.t0[k], c.t1[k]
        i = int(np.clip(np.searchsorted(s.frame_ts, t0, "right") - 1, 0, nf - 2))
        d = depth(i)
        P = rays * d.reshape(-1, 1)
        T = np.linalg.inv(s.frames[i + 1].T_wc) @ s.frames[i].T_wc
        Q = P @ T[:3, :3].T + T[:3, 3]
        z = np.where(Q[:, 2] > 1e-3, Q[:, 2], 1.0)
        x1, y1 = s.K[0, 0] * Q[:, 0] / z + s.K[0, 2], s.K[1, 1] * Q[:, 1] / z + s.K[1, 2]
        sc = (t1 - t0) / (s.frame_ts[i + 1] - s.frame_ts[i]) / 2 / 10      # per window, half-res px, / 10
        ok = (d.reshape(-1) > 0) & (Q[:, 2] > 1e-3)
        fu = np.where(ok, (x1 - xf.reshape(-1)) * sc, 0)
        fv = np.where(ok, (y1 - yf.reshape(-1)) * sc, 0)
        mid = int(np.argmin(np.abs(s.frame_ts - 0.5 * (t0 + t1))))
        dm = depth(mid) if mid != i else d
        inv = np.where(dm > 0, 1 / np.maximum(dm, 1e-3), 0)
        out[k] = np.stack([fu.reshape(H, W), fv.reshape(H, W), inv]).astype(np.float16)
    out.flush()
    del out
    os.replace(str(f) + ".tmp.npy", f)
    print("aux", name, tag, flush=True)


def build_aux(workers=3, tag="w10"):
    with Pool(workers) as p:
        list(p.imap_unordered(build_aux_one, [(n, tag) for n in FOLDS + TESTS]))


def build_win(workers=3):
    """25 ms and 100 ms window caches for the fold and test sequences (under AB via cdir)."""
    pt.build(workers, list(NEW_TAGS), ["v2e"], FOLDS + TESTS, 0.0)


DROP_DRAWS = 3


def _drop_job(a):
    name, r = a
    s = pt.seq_obj("v2e", name)
    tag = f"w10_r{r}"
    d = AB / "v2e" / name / f"{tag}_drop50"
    if (d / "Y.npy").exists():
        return
    now = pt.now_table(s, "v2e")
    t_first, t_last = float(s.t[0]), float(s.t[-1])
    nw = int((t_last - t_first) // 0.01)
    t0 = t_first + 0.01 * np.arange(nw)
    pt.write_windows(s, np.stack([t0, t0 + 0.01], 1), d, 0.5, 1000 + 17 * r + sum(name.encode()), now=now)
    print("drop draw", name, r, flush=True)


def build_drop(workers=3):
    """Training draws (50% event drop, DROP_DRAWS independent draws) for the fold sequences, plus the held-out
    test-time 50% drop sets for the fold sequences (eval_0/1 already have pixel's w10_drop50)."""
    jobs = [(n, r) for n in FOLDS for r in range(DROP_DRAWS)]
    with Pool(workers) as p:
        list(p.imap_unordered(_drop_job, jobs))
    pt.build(workers, ["w10"], ["v2e"], FOLDS, 0.5)


# ---------------------------------------------------------------- training (GPU)
def nimg(c):
    return 4 + 2 * ("flow" in c["inp"]) + ("depth" in c["inp"])


def load_seq(name, c, dev="cuda", drop=0.0, draw=None):
    import torch
    tag = c["tag"] if draw is None else f"{c['tag']}_r{draw}"
    s = pt.to_gpu(pt.Cached("v2e", name, tag, 0.5 if draw is not None else drop), dev)
    if "nocount" in c["inp"]:
        s.X[:, :2] = (s.X[:, :2] > 0).half()
    if "nogyro" in c["inp"]:
        s.G[:, :3] = 0
    extra = [ch for ch, k in (((0, 1), "flow"), ((2,), "depth")) if k in c["inp"]]
    if extra:
        A = np.load(aux_file(name, c["tag"]), mmap_mode="r")
        idx = [i for e in extra for i in e]
        s.X = torch.cat([s.X, torch.from_numpy(np.ascontiguousarray(A[:, idx])).to(dev)], 1)
    return s


class Throttle:
    """Opt-in GPU duty cycle (env LIQUIDMAP_DUTY, e.g. 0.75; unset = no throttle): after each training step, sleep
    (1/duty - 1) x that step's measured time, so the GPU is busy about `duty` of the time. Temperature guard: every
    ~30 s read the GPU temperature; above LIQUIDMAP_TMAX (80 C) the sleep doubles (repeatedly, up to 16x) until it is
    below LIQUIDMAP_TOK (75 C). Logs mean GPU utilisation and temperature to logs/throttle.log."""

    def __init__(self, duty, run):
        self.duty, self.run, self.mult = duty, run, 1.0
        self.tmax, self.tok = float(os.environ.get("LIQUIDMAP_TMAX", 80)), float(os.environ.get("LIQUIDMAP_TOK", 75))
        self.t_last = self.t_check = time.time()
        self.samples = []

    @classmethod
    def from_env(cls, run):
        d = os.environ.get("LIQUIDMAP_DUTY")
        return cls(float(d), run) if d and 0 < float(d) < 1 else None

    def reread(self):
        """results/audit_b/DUTY (a number in (0, 1)), if present, overrides the duty mid-run."""
        try:
            d = float((OUT / "DUTY").read_text())
            if 0 < d < 1:
                self.duty = d
        except (OSError, ValueError):
            pass

    def gpu(self):
        import subprocess
        try:
            o = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10).stdout.split(",")
            return float(o[0]), float(o[1])
        except Exception:
            return None, None

    def step(self):
        now = time.time()
        busy = now - self.t_last
        if now - self.t_check >= 30:
            self.t_check = now
            self.reread()
            temp, util = self.gpu()
            if temp is not None:
                self.samples.append((temp, util))
                if temp > self.tmax:
                    self.mult = min(self.mult * 2, 16.0)
                elif temp < self.tok:
                    self.mult = 1.0
                if len(self.samples) % 4 == 0:
                    with open(OUT / "logs" / "throttle.log", "a") as f:
                        f.write(f"{self.run} duty={self.duty:g} t={temp:.0f}C util={util:.0f}% mult={self.mult:g} "
                                f"mean_util={np.mean([u for _, u in self.samples]):.0f}% max_t={max(t for t, _ in self.samples):.0f}C\n")
        time.sleep(busy * (1 / self.duty - 1) * self.mult)
        self.t_last = time.time()


def train(cname, fold, seed=0):
    import torch
    torch.backends.cudnn.benchmark = True
    c = cfg(cname)
    run = run_name(cname, fold, seed)
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    if (OUT / "runs" / f"{run}.json").exists():
        return
    sd = 100 * seed + fold
    torch.manual_seed(sd)
    rng = np.random.default_rng(sd)
    dev = "cuda"
    held = FOLDS[fold]
    names = [n for n in FOLDS if n != held]
    tr = [load_seq(n, c, dev) for n in names]
    draws = []
    if c["drop"]:
        nd = 1 if c["drop"] == "fixed" else DROP_DRAWS
        draws = [[pin(pt.Cached("v2e", n, f"{c['tag']}_r{r}", 0.5)) for n in names] for r in range(nd)]
    cv = load_seq(held, c, dev)
    # clip starts and sampling weights (static2: mover-free clips count double)
    starts, wts = [], []
    for k, s in enumerate(tr):
        mv = ((s.Y == 1).flatten(1).sum(1) > 0).float().cpu().numpy()
        cm = np.convolve(mv, np.ones(pt.CLIP - pt.BURN), "valid")[pt.BURN:]
        ns = s.n - pt.CLIP + 1
        cm = cm[:ns]
        starts += [(k, i) for i in range(ns)]
        wts.append(np.where(cm > 0, 1.0, 2.0 if c["samp"] == "static2" else 1.0))
    wts = np.concatenate(wts)
    wts /= wts.sum()
    model = pn.PixelNet(c["arm"], c["chans"] or (pn.C1, pn.C2, pn.C3), nimg(c)).to(dev)
    steps = c["steps"]
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, c["lr"], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    log, run_loss, tic = [], 0.0, time.time()
    evals = set(np.linspace(steps // 4, steps, 4).astype(int).tolist())
    flow = "flow" in c["inp"]
    throttle = Throttle.from_env(run)
    for it in range(1, steps + 1):
        model.train()
        pick = rng.choice(len(starts), 4, p=wts)
        src = []
        for j in pick:
            k, s0 = starts[j]
            seqs = tr if not draws or rng.random() < 0.5 else draws[rng.integers(len(draws))]   # half the clips dropped
            src.append((seqs[k], s0))
        def sl(a, s0):   # GPU-resident data: a view; pinned host data (drop draws): a contiguous DMA copy, no CPU work
            return a[s0:s0 + pt.CLIP] if a.is_cuda else a[s0:s0 + pt.CLIP].to(dev, non_blocking=True)
        X = torch.stack([sl(q.X, s0) for q, s0 in src]).float()
        Y = torch.stack([sl(q.Y, s0) for q, s0 in src])
        G = torch.stack([sl(q.G, s0) for q, s0 in src]).clone()
        DT = torch.stack([sl(q.DT, s0) for q, s0 in src])
        if rng.random() < 0.5:   # horizontal flip: rotation about camera y and z and the GT flow's u change sign
            X, Y = X.flip(-1), Y.flip(-1)
            G[..., 0], G[..., 2] = -G[..., 0], -G[..., 2]
            if flow:
                X[:, :, 4] = -X[:, :, 4]
        if rng.random() < 0.5:   # vertical flip: rotation about camera x and z and the GT flow's v change sign
            X, Y = X.flip(-2), Y.flip(-2)
            G[..., 1], G[..., 2] = -G[..., 1], -G[..., 2]
            if flow:
                X[:, :, 5] = -X[:, :, 5]
        with torch.autocast("cuda", dtype=torch.float16):
            logit = model(X, G, DT)[0][:, pt.BURN:].float()
        y = Y[:, pt.BURN:]
        m = y != pn.IGNORE
        yt = (y == 1).float()
        w = torch.where(yt[m] > 0, 1.0, c["sw"])      # static-weighted BCE (sw = 1: G1's loss)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logit[m], yt[m], weight=w)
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
        run_loss += float(loss)          # (syncs the GPU, so the step's compute time is measurable here)
        if throttle:
            throttle.step()
        if it in evals:   # learning curve on the held-out sequence (reported, never used to pick a checkpoint)
            log.append({"step": it, "loss": run_loss / (steps // 4), "oof_ap": pt.val_ap(model, cv, dev), "s": time.time() - tic})
            run_loss = 0.0
            print(run, log[-1], flush=True)
    train_s = time.time() - tic
    del tr, draws
    torch.cuda.empty_cache()
    pdir = AB / "preds" / run
    pdir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), pdir / "model.pt")
    hist = {}
    for name in [held] + TESTS:
        q = cv if name == held else load_seq(name, c, dev)
        P = pt.predict(model, q, dev)
        np.save(pdir / f"v2e_{name}.npy", P.cpu().numpy())
        hist[name] = {k: v.tolist() for k, v in pe.hists(P.cpu().numpy(), q.Y.cpu().numpy()).items()}
        del q
    if c["drop"] or cname == "gru":   # held-out and eval sets with 50% test-time drop (if their caches exist yet)
        hist |= predict_drop(model, c, held, pdir, dev)
    info = {"run": run, "cfg": cname, "fold": fold, "held": held, "seed": seed, "train_seed": sd, "c": {k: list(v) if isinstance(v, tuple) else v for k, v in c.items()},
            "params": pn.n_params(model), "log": log, "train_s": train_s, "total_s": time.time() - tic, "hist": hist}
    (OUT / "runs" / f"{run}.json").write_text(json.dumps(info))
    print("done", run, "oof_ap", round(log[-1]["oof_ap"], 4), f"train {train_s:.0f}s", flush=True)


def pin(q):
    """Loads a cached sequence once into pinned host memory (drop draws do not fit on the 8 GB GPU next to the clean
    data), so per-step batches are plain DMA copies."""
    import torch
    q.X, q.Y = torch.from_numpy(np.ascontiguousarray(q.X)).pin_memory(), torch.from_numpy(np.ascontiguousarray(q.Y)).pin_memory()
    q.G, q.DT = torch.from_numpy(q.G).pin_memory(), torch.from_numpy(q.DT).pin_memory()
    return q


def predict_drop(model, c, held, pdir, dev):
    hist = {}
    for name in [held, "eval_0", "eval_1"]:
        if not (cdir("v2e", name, c["tag"], 0.5) / "Y.npy").exists():
            continue
        q = load_seq(name, c, dev, drop=0.5)
        P = pt.predict(model, q, dev).cpu().numpy()
        np.save(pdir / f"v2e_{name}_drop50.npy", P)
        hist[f"{name}_drop50"] = {k: v.tolist() for k, v in pe.hists(P, q.Y.cpu().numpy()).items()}
        del q
    return hist


def preddrop(cname):
    """Adds the 50% test-time-drop predictions to finished runs that lack them."""
    import torch
    c = cfg(cname)
    for r in runs_of(cname):
        f = OUT / "runs" / f"{r}.json"
        info = load(f)
        held = info["held"]
        if f"{held}_drop50" in info["hist"]:
            continue
        model = pn.PixelNet(c["arm"], c["chans"] or (pn.C1, pn.C2, pn.C3), nimg(c)).to("cuda")
        model.load_state_dict(torch.load(AB / "preds" / r / "model.pt", map_location="cuda"))
        info["hist"] |= predict_drop(model, c, held, AB / "preds" / r, "cuda")
        f.write_text(json.dumps(info))
        print("preddrop", r, flush=True)


def queue(cnames, seeds=(0,)):
    for s in seeds:
        for cn in cnames:
            for f in range(len(FOLDS)):
                if not (OUT / "runs" / f"{run_name(cn, f, s)}.json").exists():
                    if (OUT / "PAUSE").exists():
                        print("paused", flush=True)
                        return
                    train(cn, f, s)


# ---------------------------------------------------------------- map engine (CPU): G1's map plus soft flags and conflict2
FRAME_CACHE = {}


def load_geom(name):
    """G1's GT geometry (pixel cache for val/eval; built under AB for the train sequences)."""
    if (pt.CACHE / "geom" / f"{name}.pkl").exists():
        return pe.geom(name)
    old = pe.CACHE
    pe.CACHE = AB
    try:
        return pe.geom(name)
    finally:
        pe.CACHE = old


def frame_scores(run, name, ts_list, drop=""):
    """[n_frames, n_lattice] uint8: per map frame, the max score over the frame's union windows (G1's rule: windows
    ending in the last 30 ms, else the latest) at lattice points with an event within 1 half-res px; 0 elsewhere.
    The flag 'score >= thr' then equals G1's OR of per-window flags."""
    c = pt.Cached("v2e", name, cfg(run.rsplit("_f", 1)[0])["tag"], 0.5 if drop else 0.0)
    u, v = pe.lattice()
    ev = (np.asarray(c.X[:, 0]) > 0) | (np.asarray(c.X[:, 1]) > 0)
    near = ev.copy()
    near[:, 1:] |= ev[:, :-1]
    near[:, :-1] |= ev[:, 1:]
    ev = near.copy()
    near[:, :, 1:] |= ev[:, :, :-1]
    near[:, :, :-1] |= ev[:, :, 1:]
    P = np.load(AB / "preds" / run / f"v2e_{name}{drop}.npy", mmap_mode="r")
    S = np.asarray(P)[:, v // 2, u // 2] * near[:, v // 2, u // 2]
    hasev = near[:, v // 2, u // 2]
    out = np.zeros((len(ts_list), len(u)), np.uint8)
    info = np.zeros((len(ts_list), len(u)), bool)
    for j, (uni, _) in enumerate(pe.window_index(c.t1, ts_list)):
        if len(uni):
            out[j] = S[uni].max(0)
            info[j] = hasev[uni].any(0)
    return out, info


def level(p):
    """Probability threshold -> uint8 score level (scores are 255 * sqrt(p))."""
    return int(round(np.sqrt(p) * 255))


L_HIT, L_MISS, L_MIN, L_MAX, L_OCC = 0.85, -0.4, -2.0, 3.5, 0.4      # VoxelGrid / A1 defaults
K_WINDOW = 0.25                                                     # grid_noisy_oracle.K_WINDOW (inert per audit A)


def map_run(name, specs, scores=None):
    """G1's map (VoxelGrid / NoisyOracleGrid semantics, same metrics) on a compact voxel set (only voxels the sequence
    ever hits or carves), with the GT state and metric masks shared across grids. `selfcheck` matches G1 to 1e-9.
    specs: {key: spec}; spec one of
         ("plain", half_life or None)
         ("k", k, hl, src)              k-rule; src ("net", run, lvl) | ("c2", n, park) | ("and"/"or", run, lvl, n, park) | ("gt",)
         ("prob", p0, thr, hl, run)     soft flags: dynamic log-odds D (relative to prior p0, clipped +-4) updated with the
                                        voxel's mover probability (max over its lattice pixels with events); fast decay
                                        while the posterior exceeds thr (audit A's probabilistic map)
       scores: {run: (frame scores, info)} from frame_scores. Returns {key: G1 summary}."""
    import grid_noisy_oracle as gn
    G = load_geom(name)
    ids = np.unique(np.concatenate([np.concatenate([f["hit"], f["free"]]) for f in G["frames"]]))
    n = len(ids)
    loc = lambda a: np.searchsorted(ids, a)  # noqa: E731
    mover = np.zeros(n, bool)
    last_static = np.full(n, -np.inf)
    n_fsh = np.zeros(n, np.int32)
    dyn = {}
    st = {}
    for k, sp in specs.items():
        s = {"L": np.zeros(n, np.float32)}
        if sp[0] == "k":
            s |= {"pred": np.zeros(n, bool), "mcount": np.zeros(n, np.int16), "last": np.full(n, -np.inf)}
        elif sp[0] == "prob":
            p0, thr = sp[1], sp[2]
            s |= {"D": np.zeros(n, np.float32), "lp": np.log(p0 / (1 - p0))}
            s["dthr"] = np.log(thr / (1 - thr)) - s["lp"]
        st[k] = s
    series = {k: [] for k in specs}
    t_prev = None
    for j, fr in enumerate(G["frames"]):
        t = fr["ts"]
        h, free = loc(fr["hit"]), loc(fr["free"])
        inv, sel = fr["inv"], fr["sel"]
        nh = len(h)
        dt = 0.0 if t_prev is None else t - t_prev
        t_prev = t
        memo = {}

        def c2(nmin, park):
            if ("c2", nmin, park) not in memo:
                d = dyn.setdefault(nmin, np.full(n, -np.inf, np.float32))
                d[h[n_fsh[h] >= nmin]] = t
                memo[("c2", nmin, park)] = t - d[h] <= park
            return memo[("c2", nmin, park)]

        def net(run, lvl):
            if ("net", run, lvl) not in memo:
                memo[("net", run, lvl)] = gn.hit_flags(nh, inv, sel, scores[run][0][j] >= lvl)
            return memo[("net", run, lvl)]

        def flags(src):
            if src[0] == "net":
                return net(src[1], src[2])
            if src[0] == "c2":
                return c2(src[1], src[2])
            if src[0] == "gt":
                return gn.hit_flags(nh, inv, sel, fr["gl"])
            a, b = net(src[1], src[2]), c2(src[3], src[4])
            return a & b if src[0] == "and" else a | b

        for k, sp in specs.items():
            s = st[k]
            L = s["L"]
            fl = flags(sp[3]) if sp[0] == "k" else None   # flags before any state update (conflict2 order)
            if dt > 0:   # decay exactly as VoxelGrid.decay / NoisyOracleGrid.decay
                if sp[0] == "plain" and sp[1] is not None:
                    L *= np.float32(0.5 ** (dt / sp[1]))
                elif sp[0] == "k":
                    idx = np.flatnonzero(s["pred"] & (s["mcount"] >= sp[1]))
                    L[idx] *= np.float32(0.5) ** np.float32(dt * 1.0 / sp[2])
                elif sp[0] == "prob":
                    idx = np.flatnonzero(s["D"] > s["dthr"])
                    L[idx] *= np.float32(0.5) ** np.float32(dt / sp[3])
            L[free] = np.maximum(L[free] + L_MISS, L_MIN)
            L[h] = np.minimum(L[h] + L_HIT, L_MAX)
            if sp[0] == "k":
                s["pred"][h] = fl
                mh = h[fl]
                s["mcount"][mh] = np.where(t - s["last"][mh] <= K_WINDOW, s["mcount"][mh] + 1, 1)
                s["last"][mh] = t
                s["mcount"][h[~fl]] = 0
            elif sp[0] == "prob":
                run = sp[4]
                if ("prob", run) not in memo:
                    s_, info = scores[run][0][j], scores[run][1][j]
                    pl = np.where(info, (s_.astype(np.float32) / 255) ** 2, np.nan)
                    pv = np.full(nh, np.nan, np.float32)
                    ok = np.isfinite(pl[sel])
                    np.fmax.at(pv, inv[ok], pl[sel][ok])
                    memo[("prob", run)] = pv
                pv = memo[("prob", run)]
                ok = np.isfinite(pv)
                pp = np.clip(pv[ok], 1e-4, 1 - 1e-4)
                hh = h[ok]
                s["D"][hh] = np.clip(s["D"][hh] + np.log(pp / (1 - pp)) - s["lp"], -4, 4)
        mover[h] = fr["hit_mover"]                        # GT state, identical in every grid
        last_static[h[~fr["hit_mover"]]] = t
        n_fsh[h] = 0                                      # conflict2 state after the grids
        n_fsh[free] += 1
        if fr["cur"] is not None:                         # grid.metrics with shared masks
            cur = np.zeros(n, bool)
            cc = fr["cur"].astype(np.int64)
            pos = np.searchsorted(ids, cc).clip(0, n - 1)
            cur[pos[ids[pos] == cc]] = True
            base = mover & ~cur
            recent = last_static >= t - 3.0
            hit_now = np.zeros(n, bool)
            hit_now[h] = True
            ri, mi = np.flatnonzero(recent), np.flatnonzero(recent & ~hit_now)
            for k in specs:
                occ = st[k]["L"] > L_OCC
                no = int(occ.sum())
                gh = int((occ & base).sum())
                series[k].append({"occupied": no, "ghost": gh, "ghost_ratio": gh / max(no, 1), "cur": len(cc),
                                  "static_recall": float(occ[ri].mean()) if len(ri) else np.nan,
                                  "static_recall_unseen": float(occ[mi].mean()) if len(mi) else np.nan})
    out = {}
    for k, ss in series.items():
        m = {mm: float(np.nanmean([s[mm] for s in ss])) for mm in ("ghost_ratio", "ghost", "cur", "static_recall_unseen", "static_recall", "occupied")}
        m["ghost_per_mover"] = m["ghost"] / max(m["cur"], 1)
        out[k] = m
    return out


# ---------------------------------------------------------------- map sweeps
FULL_SWEEP = ("gru", "ff", "cfc")
CHUNK = 64
THRS = (0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5)
KH = [(k, hl) for k in (1, 2, 3, 4) for hl in (0.02, 0.1, 0.25)]
KH_STD = [(k, hl) for k in (1, 2, 3) for hl in (0.02, 0.25)]
C2 = [(nm, pk) for nm in (5, 10, 20) for pk in (0.25, 0.5, 1.0)]
FIXED = (0.5, 1.0, 2.0, 4.0, 8.0)
PROB = [(p0, th, hl) for p0 in (0.01, 0.02, 0.05) for th in (0.1, 0.3, 0.5) for hl in (0.02, 0.25)]


def base_specs():
    s = {"none": ("plain", None)} | {f"fixed_{h:g}s": ("plain", h) for h in FIXED}
    s |= {f"c2_n{nm}_p{pk:g}_k{k}_hl{hl:g}": ("k", k, hl, ("c2", nm, pk)) for nm, pk in C2 for k, hl in KH_STD}
    s |= {f"oracle_k{k}_hl{hl:g}": ("k", k, hl, ("gt",)) for k, hl in KH_STD}
    return s


OR_THRS = (0.2, 0.3, 0.5, 0.7)


def net_specs(run, full, c2pick=None):
    if full == "or":   # the fusion family alone (net OR conflict2), for every config
        nm, pk = c2pick
        return {f"or_t{t:g}_k{k}_hl{hl:g}": ("k", k, hl, ("or", run, level(t), nm, pk)) for t in OR_THRS for k, hl in KH_STD}
    kh = KH if full else KH_STD
    s = {f"net_t{t:g}_k{k}_hl{hl:g}": ("k", k, hl, ("net", run, level(t))) for t in THRS for k, hl in kh}
    if full:
        s |= {f"prob_p{p0:g}_t{th:g}_hl{hl:g}": ("prob", p0, th, hl, run) for p0, th, hl in PROB}
        if c2pick:
            nm, pk = c2pick
            for op in ("and", "or"):
                s |= {f"{op}_t{t:g}_k{k}_hl{hl:g}": ("k", k, hl, (op, run, level(t), nm, pk)) for t in THRS for k, hl in KH_STD}
    return s


def _job(a):
    name, kind, payload, outf = a
    if outf.exists():
        return
    tic = time.time()
    if kind == "base":
        res = map_run(name, base_specs())
    else:
        run, full, c2pick, drop = payload
        G = load_geom(name)
        sc = {run: frame_scores(run, name, [fr["ts"] for fr in G["frames"]], drop)}
        specs = net_specs(run, full, c2pick) if not isinstance(full, dict) else full
        ks = list(specs)
        res = {}
        for i in range(0, len(ks), CHUNK):   # bounded memory: ~CHUNK grids of the compact voxel set at a time
            res |= map_run(name, {k: specs[k] for k in ks[i:i + CHUNK]}, sc)
    outf.parent.mkdir(parents=True, exist_ok=True)
    outf.write_text(json.dumps(res))
    print("map", outf.name, f"{time.time() - tic:.0f}s", flush=True)


def pool_jobs(jobs, workers=None):
    workers = workers or int(os.environ.get("LIQUIDMAP_MAP_WORKERS", 3))
    jobs = [j for j in jobs if not j[3].exists()]
    if not jobs:
        return
    with Pool(min(workers, len(jobs))) as p:
        list(p.imap_unordered(_job, jobs))


def mapbase(workers=None, names=None):
    pool_jobs([(n, "base", None, OUT / "map" / f"base_{n}.json") for n in (names or FOLDS + TESTS)], workers)


def load(f):
    return json.loads(Path(f).read_text())


def removal(m, none):
    return 1 - m["ghost_per_mover"] / max(none["ghost_per_mover"], 1e-9)


def loss_pp(m, none):
    return 100 * (none["static_recall_unseen"] - m["static_recall_unseen"])


def summarise(per_seq, keys=None):
    """per_seq: list of (result dict, none) pairs -> {key: (mean removal, mean loss pp)} over pairs having the key."""
    keys = keys or set.intersection(*[set(r) for r, _ in per_seq])
    return {k: (float(np.mean([removal(r[k], n) for r, n in per_seq])), float(np.mean([loss_pp(r[k], n) for r, n in per_seq]))) for k in keys}


BUDGET = 2.0


def pick(summ, keys=None, budget=BUDGET, objective="budget"):
    """budget: most removal with mean loss <= budget pp; static3: max removal(%) - 3 * loss(pp) (both in points)."""
    keys = [k for k in (keys or summ)]
    if objective == "static3":
        return max(keys, key=lambda k: 100 * summ[k][0] - 3 * summ[k][1])
    ok = [k for k in keys if summ[k][1] <= budget]
    return max(ok, key=lambda k: (round(summ[k][0], 4), -summ[k][1])) if ok else None   # ties: lower loss


def base_pairs(names):
    return [(load(OUT / "map" / f"base_{n}.json"), load(OUT / "map" / f"base_{n}.json")["none"]) for n in names]


def c2_pick():
    s = summarise(base_pairs(FOLDS), [k for k in base_pairs(FOLDS)[0][0] if k.startswith("c2_")])
    k = pick(s)
    nm, pk = k.split("_")[1:3]
    return int(nm[1:]), float(pk[1:]), k


def mapsel(cname, full="std", workers=None):
    """OOF map sweep for every fold model of a config on its held-out sequence (and held-out 50% drop if present)."""
    mapbase(workers, FOLDS)
    sfx = {"full": "_full", "or": "_or", "std": ""}[full]
    full = {"full": True, "or": "or", "std": False}[full]
    c2 = c2_pick()[:2] if full else None
    jobs = []
    for r in runs_of(cname):
        held = FOLDS[fold_of(r)]
        jobs.append((held, "net", (r, full, c2, ""), OUT / "map" / f"{r}_oof{sfx}.json"))
    pool_jobs(jobs, workers)


def oof_pairs(cname, full=False, drop="", seeds=None):
    out = []
    for r in runs_of(cname, seeds):
        held = FOLDS[fold_of(r)]
        f = OUT / "map" / f"{r}_oof{'_full' if full is True else ('_' + full if full else '')}{drop}.json"
        if f.exists():
            out.append((load(f), load(OUT / "map" / f"base_{held}.json")["none"]))
    return out


def cfg_pick(cname, full=False, family=None, objective="budget"):
    pairs = oof_pairs(cname, full)
    s = summarise(pairs)
    keys = [k for k in s if family is None or k.startswith(family)]
    return pick(s, keys, objective=objective), s


def spec_from_key(key, run, c2=None):
    """Inverse of the key naming in net_specs / base_specs."""
    p = key.split("_")
    if key == "none":
        return ("plain", None)
    if p[0] == "fixed":
        return ("plain", float(p[1][:-1]))
    kv = {q[0]: q[1:] for q in p[1:]}
    if p[0] == "prob":
        return ("prob", float(kv["p"]), float(kv["t"]), float(p[3][2:]), run)
    k, hl = int(p[-2][1:]), float(p[-1][2:])
    if p[0] == "net":
        return ("k", k, hl, ("net", run, level(float(p[1][1:]))))
    if p[0] == "c2":
        return ("k", k, hl, ("c2", int(p[1][1:]), float(p[2][1:])))
    if p[0] == "oracle":
        return ("k", k, hl, ("gt",))
    return ("k", k, hl, (p[0], run, level(float(p[1][1:])), *c2))


# ---------------------------------------------------------------- eval (scored once per final choice)
def eval_results(run, name):
    """Merged eval map results of a run on a test sequence (all keys scored so far)."""
    out = {}
    for f in sorted((OUT / "map" / "eval").glob(f"{run}__{name}__*.json")):
        out |= load(f)
    return out


def mapeval(choices, workers=None):
    """choices: {cname: [map keys]} picked on OOF. Scores each fold model of cname on the test sequences, once per key
    (keys already scored are skipped)."""
    import zlib
    c2 = c2_pick()
    jobs = []
    for cname, keys in choices.items():
        for r in runs_of(cname):
            for n in TESTS:
                have = eval_results(r, n)
                miss = sorted(k for k in set(keys) if k not in have)
                if miss:
                    tag = f"{zlib.crc32(repr(miss).encode()):08x}"
                    jobs.append((n, "net", (r, {k: spec_from_key(k, r, c2[:2]) for k in miss}, None, ""), OUT / "map" / "eval" / f"{r}__{n}__{tag}.json"))
    pool_jobs(jobs, workers)


def eval_at(cname, key, names=("eval_0", "eval_1")):
    """{run: {seq: (removal, loss)}} for one scored key; base keys (fixed, conflict2) come from the base maps."""
    out = {}
    runs = runs_of(cname) if cname else ["base"]
    for r in runs:
        for n in names:
            none = load(OUT / "map" / f"base_{n}.json")["none"]
            res = load(OUT / "map" / f"base_{n}.json") if r == "base" else eval_results(r, n)
            if key in res:
                out.setdefault(r, {})[n] = (removal(res[key], none), loss_pp(res[key], none))
    return out


# ---------------------------------------------------------------- stats
def seg_of(run, which="oof"):
    """Segmentation metrics: OOF (held-out sequence; thresholds from itself) or eval fast (thresholds from the OOF
    sequence, as G1 used val_0)."""
    info = load(OUT / "runs" / f"{run}.json")
    hv = info["hist"][info["held"]]
    if which == "oof":
        return pe.seg_metrics(hv, hv)
    if which == "fast":
        return pe.seg_metrics(pe.merge([info["hist"][n] for n in ("eval_0", "eval_1")]), hv)
    if which in info["hist"]:
        return pe.seg_metrics(info["hist"][which], hv)
    return None


def welch_boot(a, b, n_boot=4000, seed=0):
    """a, b: {run: {seq: value}}. Welch t-test on run means; two-level bootstrap (runs within each arm, and sequences
    shared across arms) of the difference of means. Returns (diff, p, lo, hi)."""
    from scipy.stats import ttest_ind
    rng = np.random.default_rng(seed)
    ma = np.array([np.mean(list(v.values())) for v in a.values()])
    mb = np.array([np.mean(list(v.values())) for v in b.values()])
    p = float(ttest_ind(ma, mb, equal_var=False).pvalue) if len(ma) > 1 and len(mb) > 1 else np.nan
    seqs = sorted(set.intersection(*[set(v) for v in list(a.values()) + list(b.values())]))
    A = np.array([[v[s] for s in seqs] for v in a.values()])
    B = np.array([[v[s] for s in seqs] for v in b.values()])
    d = []
    for _ in range(n_boot):
        si = rng.integers(len(seqs), size=len(seqs))
        d.append(A[rng.integers(len(A), size=len(A))][:, si].mean() - B[rng.integers(len(B), size=len(B))][:, si].mean())
    return float(A.mean() - B.mean()), p, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def selfcheck():
    """The engine reproduces G1's map: none / fixed 2 s / oracle k3 on val_0, and a G1 run's val-picked config."""
    G1 = load(pe.OUT / "map" / "base_val_0.json")
    ours = map_run("val_0", {"none": ("plain", None), "fixed_2s": ("plain", 2.0), "oracle_k3": ("k", 3, 0.02, ("gt",))})
    for k in ours:
        for m in ("ghost_per_mover", "static_recall_unseen"):
            assert abs(ours[k][m] - G1[k][m]) < 1e-9, (k, m, ours[k][m], G1[k][m])
    run = "gru_w10_s0"
    key = pe.val_picks(run)["best"]
    rule, fa = key.split("@")
    assert rule == "k3", key
    thr = pe.val_thresholds(run)[float(fa)]
    # G1's flags with the run's own predictions, through our frame_scores path (preds copied under AB once)
    d = AB / "preds" / "g1check_f3"
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "v2e_val_0.npy").exists():
        np.save(d / "v2e_val_0.npy", np.asarray(pe.preds(run, "v2e", "val_0")))
    CONFIGS["g1check"] = {}
    G = load_geom("val_0")
    sc = {"g1check_f3": frame_scores("g1check_f3", "val_0", [fr["ts"] for fr in G["frames"]])}
    r = map_run("val_0", {"x": ("k", 3, 0.02, ("net", "g1check_f3", thr))}, sc)["x"]
    g1 = load(pe.OUT / "map" / f"{run}_val_0.json")[key]
    for m in ("ghost_per_mover", "static_recall_unseen"):
        assert abs(r[m] - g1[m]) < 1e-9, (m, r[m], g1[m])
    # soft flags: probability ~0 everywhere never decays, ~1 everywhere decays like single-hit with the same hl
    r = map_run("val_0", {"p0": ("prob", 0.02, 0.5, 0.02, "g1check_f3"), "none": ("plain", None)},
                {"g1check_f3": (np.zeros_like(sc["g1check_f3"][0]), sc["g1check_f3"][1])})
    assert abs(r["p0"]["ghost_per_mover"] - r["none"]["ghost_per_mover"]) < 1e-9
    print("selfcheck ok: none/fixed/oracle and", run, key, "reproduce G1 exactly")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "train":
        train(args[0], int(args[1]), int(args[2]) if len(args) > 2 else 0)
    elif cmd == "queue":
        queue(args[0].split(","), [int(s) for s in args[1].split(",")] if len(args) > 1 else (0,))
    elif cmd in ("build_aux", "build_win", "build_drop", "mapbase", "selfcheck"):
        globals()[cmd]()
    elif cmd == "preddrop":
        for cn in args[0].split(","):
            preddrop(cn)
    elif cmd == "post":
        for cn in list(CONFIGS) + [c for c in json.loads((OUT / "opt_configs.json").read_text())] if (OUT / "opt_configs.json").exists() else CONFIGS:
            rs = runs_of(cn)
            if len(rs) >= len(FOLDS):
                mapsel(cn, "std")
                mapsel(cn, "or")
                if cn in FULL_SWEEP:
                    mapsel(cn, "full")
        import audit_b_report
        audit_b_report.post_eval()
    elif cmd == "mapsel":
        mapsel(args[0], args[1] if len(args) > 1 else "std")
    else:
        import audit_b_report
        getattr(audit_b_report, cmd)(*args)
