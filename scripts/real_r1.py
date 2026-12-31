"""R1: the audit-B per-pixel setup trained on real events (EVIMO2), scored in audit A's EVIMO2 map.

Arms (all the audit-B recipe: ConvGRU, 10 ms windows, 3200 steps, bs 4, BCE + dice, OneCycle 2e-3, no checkpoint
picking):
  real  EVIMO2 only
  sim   sim only: audit B's gru_s3200 fold models, reused as they are (2 seeds x 4 folds)
  ft    sim pretrain (an audit-B gru_s3200 model) then EVIMO2 fine-tune with the same recipe
EVIMO2 protocol: 3-fold CV over the 7 moving train sequences (phase1_data_v2.MOVING_TRAIN, val included), so every
moving train sequence gets out-of-fold (OOF) predictions; the 7 static-camera train sequences (STATIC_TRAIN) are never
trained on and are predicted by every model. Map thresholds and decay rules are picked on OOF + static-train maps
(conservative: most ghost removal at <= 2 pp mean unseen-static-recall loss). Eval (8 imo/eval + 2 imo_ll/eval; the
3 MOVING_EVAL reported separately, as audit A did) is scored once per frozen pick. Replicates are fold models.
Labels: an event of a GT mover object is 1 if the object moves >= 2 px on its own over the 50 ms centred on the
nearest GT frame (moving_now), IGNORE if it is paused or its motion is unknown (phase1_now's rule), else 0.
Gyro lag: -25 ms on imo, 0 ms on imo_ll (audit A item 10).

    PYTHONPATH=src .venv/Scripts/python scripts/real_r1.py build [workers]      # window caches (CPU)
    PYTHONPATH=src .venv/Scripts/python scripts/real_r1.py queue real,ft 0,1,2  # fold models (GPU), resumable
    PYTHONPATH=src .venv/Scripts/python scripts/real_r1.py predsim              # predictions of the sim arm (GPU)
    PYTHONPATH=src .venv/Scripts/python scripts/real_r1.py geom_all | selfcheck | select | final | report | figure
Throttle: LIQUIDMAP_DUTY (audit_b.Throttle; overrides from results/real/DUTY), PAUSE file: results/real/PAUSE.
"""

import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import audit_b as ab  # noqa: E402
import pixel_eval as pe  # noqa: E402
import pixel_train as pt  # noqa: E402
from liquidmap import pixelnet as pn  # noqa: E402

R = Path("results/real")
RC = Path("D:/datasets/liquidmap_cache/real")
ab.OUT = R            # Throttle reads R/DUTY and logs to R/logs (the only audit_b state R1 uses that touches OUT)
EV = Path("D:/datasets/evimo2/npz/left_camera")


def _short(rel):
    return Path(rel).name.rsplit("_", 1)[0]


FOLD_SEQS = [["imo/train/scene13_dyn_test_01_000000", "imo/train/scene14_dyn_test_01_000000", "imo_ll/train/scene16_d_dyn_test_02_000000"],
             ["imo/train/scene13_dyn_test_02_000000", "imo/train/scene15_dyn_test_03_000000"],
             ["imo/train/scene14_dyn_test_00_000000", "imo_ll/train/scene16_d_dyn_test_00_000000"]]
STATIC_TRAIN = ["imo/train/scene13_dyn_test_03_000000", "imo/train/scene14_dyn_test_02_000000", "imo/train/scene15_dyn_test_00_000000",
                "imo/train/scene15_dyn_test_04_000000", "imo/train/scene15_dyn_test_06_000000", "imo/train/scene6_dyn_train_03_000000",
                "imo_ll/train/scene16_d_dyn_test_03_000000"]
EVAL8 = [f"imo/eval/{p.name}" for p in sorted((EV / "imo" / "eval").iterdir())]
MOVING_EVAL = ["imo/eval/scene13_dyn_test_05_000000", "imo_ll/eval/scene16_d_dyn_test_01_000001", "imo_ll/eval/scene16_d_dyn_test_04_000000"]
EVAL = EVAL8 + MOVING_EVAL[1:]
PATHS = {_short(r): EV / r for r in sum(FOLD_SEQS, []) + STATIC_TRAIN + EVAL}
FOLDS = [[_short(r) for r in f] for f in FOLD_SEQS]
MOVING = sum(FOLDS, [])
STATIC = [_short(r) for r in STATIC_TRAIN]
EVALN, EVAL8N, MEVALN = [_short(r) for r in EVAL], [_short(r) for r in EVAL8], [_short(r) for r in MOVING_EVAL]
STEPS = 3200
assert len(set(PATHS)) == 24 and not set(MOVING + STATIC) & set(EVALN)
assert sorted(MOVING) == sorted(_short(r) for r in __import__("liquidmap.phase1_data_v2", fromlist=["x"]).MOVING_TRAIN)


# ---------------------------------------------------------------- window caches (CPU)
def cdir(name):
    return RC / "evimo" / name / "w10"


def build_one(name):
    """10 ms window caches (pixel_eval.write_generic) with moving-now labels, paused movers IGNORE."""
    from liquidmap.evimo import Sequence
    from liquidmap.moving_now import NOW_PX, object_indep_px
    from liquidmap.phase1_baselines import R_CI, events, undistort_lut
    d = cdir(name)
    if (d / "Y.npy").exists():
        return
    path = PATHS[name]
    imu_dt = 0.0 if "imo_ll" in str(path) else -0.025      # audit A item 10: imo_ll gyro lag is 0
    s = Sequence(path)
    lut = undistort_lut(s)
    near = lambda tq: int(np.argmin(np.abs(s.frame_ts - tq)))  # noqa: E731
    nowc = {}

    def now_ids(fi):
        if fi not in nowc:
            ts = s.frame_ts[fi]
            nowc[fi] = {o: v >= NOW_PX for o, (v, _) in object_indep_px(s, fi, near(ts - 0.025), near(ts + 0.025), lut).items()}
        return nowc[fi]
    t_first, t_last = float(s.t[0]), float(s.t[-1])
    t0 = t_first + 0.01 * np.arange(int((t_last - t_first) // 0.01))
    bounds = np.stack([t0, t0 + 0.01], 1)

    def get(i):
        t, x, y, p = events(s, *bounds[i])
        fi = near(bounds[i].mean())
        lab = np.zeros(len(t), np.int8)
        if abs(s.frame_ts[fi] - bounds[i].mean()) > 0.025:
            lab[:] = -1
        else:
            oid = s.mask(fi)[y, x]
            nw = now_ids(fi)
            for o in s.movers:
                lab[oid == o] = 1 if nw.get(o, False) else -1      # paused or unknown -> IGNORE (phase1_now)
        return t, x, y, p, lab
    G = pn.global_features(s.gyro_at(bounds.mean(1) + imu_dt) @ R_CI.T, bounds[:, 1] - bounds[:, 0], s.K[0, 0], s.K[1, 1])
    pe.write_generic(d, bounds, get, pt.SHAPE, 2, G)
    print("built", name, len(bounds), flush=True)


def evimo_density():
    """Median events per half-res pixel per 10 ms window over the moving train sequences (M3ED rate-matching target)."""
    nev = np.concatenate([np.load(cdir(n) / "meta.npz")["nev"] for n in MOVING])
    return float(np.median(nev)) / (pt.SHAPE[0] * pt.SHAPE[1])


def build(workers=2):
    names = sorted(PATHS, key=lambda n: -os.path.getsize(PATHS[n] / "dataset_events_t.npy"))
    with Pool(workers) as p:
        list(p.imap_unordered(build_one, names))
    # M3ED at the EVIMO2 train event density (G1's m3ed_build, writing under RC with this target)
    if not (RC / "m3ed" / "matched" / "w10" / "Y.npy").exists():
        dens = evimo_density()
        old = pe.CACHE, pe.m3ed_target_density
        pe.CACHE, pe.m3ed_target_density = RC, (lambda tag: dens)
        try:
            pe.m3ed_build("w10", "matched")
        finally:
            pe.CACHE, pe.m3ed_target_density = old


def m3ed_dir(variant):
    """raw / sim-matched: G1's caches; evimo-matched: R1's."""
    return RC / "m3ed" / "matched" / "w10" if variant == "matched_evimo" else pt.CACHE / "m3ed" / variant / "w10"


def cached(d):
    m = np.load(d / "meta.npz")
    c = SimpleNamespace(X=np.load(d / "X.npy", mmap_mode="r"), Y=np.load(d / "Y.npy", mmap_mode="r"), t0=m["t0"], t1=m["t1"], G=m["g"], nev=m["nev"])
    c.DT, c.n = ((c.t1 - c.t0) / pn.DT_UNIT).astype(np.float32), len(c.t0)
    return c


# ---------------------------------------------------------------- training (GPU)
SIM_RUNS = sorted(p.name for p in (ab.AB / "preds").glob("gru_s3200_f*"))       # audit B's 8 sim fold models


def run_name(arm, fold, seed):
    return f"{arm}_f{fold}_s{seed}"


def sim_init(fold, seed):
    return SIM_RUNS[(3 * seed + fold) % len(SIM_RUNS)]


_GPU = {}


def gpu_seq(name):
    if name not in _GPU:
        _GPU[name] = pt.to_gpu(cached(cdir(name)))
    return _GPU[name]


def paused():
    return (R / "PAUSE").exists()


def train(arm, fold, seed):
    """One fold model; checkpoints at each learning-curve point and on PAUSE, resumes from the checkpoint."""
    import torch
    torch.backends.cudnn.benchmark = True
    run = run_name(arm, fold, seed)
    if (R / "runs" / f"{run}.json").exists():
        return True
    (R / "runs").mkdir(parents=True, exist_ok=True)
    (R / "logs").mkdir(parents=True, exist_ok=True)
    ckf = RC / "ckpt" / f"{run}.pt"
    ckf.parent.mkdir(parents=True, exist_ok=True)
    dev, lr = "cuda", 2e-3
    sd = 1000 + 100 * seed + fold
    torch.manual_seed(sd)
    rng = np.random.default_rng(sd)
    names = [n for k, f in enumerate(FOLDS) if k != fold for n in f]
    tr = [gpu_seq(n) for n in names]
    held = [gpu_seq(n) for n in FOLDS[fold]]
    starts = [(k, i) for k, s in enumerate(tr) for i in range(s.n - pt.CLIP + 1)]     # uniform clips (audit B)
    model = pn.PixelNet("gru").to(dev)
    init = None
    if arm == "ft":
        init = sim_init(fold, seed)
        model.load_state_dict(torch.load(ab.AB / "preds" / init / "model.pt", map_location=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=STEPS, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    log, run_loss, it0, t_prev = [], 0.0, 0, 0.0
    if ckf.exists():
        ck = torch.load(ckf, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"]), scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"].cpu()), torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        log, run_loss, it0, t_prev = ck["log"], ck["run_loss"], ck["it"], ck["train_s"]
        print("resume", run, "at", it0, flush=True)

    def save_ck(it):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                    "log": log, "run_loss": run_loss, "it": it, "train_s": t_prev + time.time() - tic}, ckf)
    evals = set(np.linspace(STEPS // 4, STEPS, 4).astype(int).tolist())
    throttle = ab.Throttle.from_env(run)
    tic = time.time()
    for it in range(it0 + 1, STEPS + 1):
        model.train()
        src = [starts[j] for j in rng.choice(len(starts), 4)]
        X = torch.stack([tr[k].X[s0:s0 + pt.CLIP] for k, s0 in src]).float()
        Y = torch.stack([tr[k].Y[s0:s0 + pt.CLIP] for k, s0 in src])
        G = torch.stack([tr[k].G[s0:s0 + pt.CLIP] for k, s0 in src]).clone()
        DT = torch.stack([tr[k].DT[s0:s0 + pt.CLIP] for k, s0 in src])
        if rng.random() < 0.5:   # horizontal flip: rotation about camera y and z change sign
            X, Y = X.flip(-1), Y.flip(-1)
            G[..., 0], G[..., 2] = -G[..., 0], -G[..., 2]
        if rng.random() < 0.5:   # vertical flip: rotation about camera x and z change sign
            X, Y = X.flip(-2), Y.flip(-2)
            G[..., 1], G[..., 2] = -G[..., 1], -G[..., 2]
        with torch.autocast("cuda", dtype=torch.float16):
            logit = model(X, G, DT)[0][:, pt.BURN:].float()
        y = Y[:, pt.BURN:]
        m = y != pn.IGNORE
        yt = (y == 1).float()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logit[m], yt[m])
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
        if throttle:
            throttle.step()
        if it in evals:   # learning curve on the held-out fold (reported, never used to pick a checkpoint)
            log.append({"step": it, "loss": run_loss / (STEPS // 4), "oof_ap": float(np.mean([pt.val_ap(model, h, dev) for h in held])),
                        "s": t_prev + time.time() - tic})
            run_loss = 0.0
            print(run, log[-1], flush=True)
            if it < STEPS:
                save_ck(it)
        if paused() and it < STEPS:
            save_ck(it)
            print("paused", run, "at", it, flush=True)
            return False
    train_s = t_prev + time.time() - tic
    pdir = RC / "preds" / run
    pdir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), pdir / "model.pt")
    predict_set(model, pdir, FOLDS[fold])
    info = {"run": run, "arm": arm, "fold": fold, "seed": seed, "train_seed": sd, "init": init, "steps": STEPS, "held": FOLDS[fold],
            "train": names, "params": pn.n_params(model), "log": log, "train_s": train_s}
    (R / "runs" / f"{run}.json").write_text(json.dumps(info, indent=1))
    ckf.unlink(missing_ok=True)
    print("done", run, "oof_ap", round(log[-1]["oof_ap"], 4), f"train {train_s:.0f}s", flush=True)
    return True


def predict_set(model, pdir, held):
    """uint8 scores (pixel_train.predict) on the held-out fold, static train, eval and M3ED. Eval is only stored here;
    it is scored once in `final`."""
    for n in held + STATIC + EVALN:
        f = pdir / f"{n}.npy"
        if not f.exists():
            np.save(f, pt.predict(model, gpu_seq(n) if n in _GPU else cached(cdir(n)), "cuda").cpu().numpy())
    for v in ("raw", "matched", "matched_evimo"):
        f = pdir / f"m3ed_{v}.npy"
        if not f.exists():
            np.save(f, pt.predict(model, cached(m3ed_dir(v)), "cuda").cpu().numpy())


def queue(arms, seeds):
    for s in seeds:
        for arm in arms:
            for f in range(len(FOLDS)):
                if (R / "runs" / f"{run_name(arm, f, s)}.json").exists():
                    continue
                if paused() or not train(arm, f, s):
                    print("paused", flush=True)
                    return


def predsim():
    """The sim arm: audit B's gru_s3200 fold models, predicting every EVIMO2 sequence (all are out of sample)."""
    import torch
    for r in SIM_RUNS:
        run = f"sim_{r}"
        if (R / "runs" / f"{run}.json").exists():
            continue
        model = pn.PixelNet("gru").to("cuda")
        model.load_state_dict(torch.load(ab.AB / "preds" / r / "model.pt", map_location="cuda"))
        pdir = RC / "preds" / run
        pdir.mkdir(parents=True, exist_ok=True)
        predict_set(model, pdir, MOVING)
        (R / "runs").mkdir(parents=True, exist_ok=True)
        (R / "runs" / f"{run}.json").write_text(json.dumps({"run": run, "arm": "sim", "source": r, "held": MOVING}, indent=1))
        print("predsim", run, flush=True)


ARMS = ("real", "sim", "ft")


def runs_of(arm, seeds=None):
    out = sorted(p.stem for p in (R / "runs").glob(f"{arm}_*.json"))
    return [r for r in out if seeds is None or arm == "sim" or int(r.rsplit("_s", 1)[1]) in seeds]


def held_of(run):
    return json.loads((R / "runs" / f"{run}.json").read_text())["held"]


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "build":
        build(int(args[0]) if args else 2)
    elif cmd == "queue":
        queue(args[0].split(","), [int(s) for s in args[1].split(",")])
    elif cmd == "train":
        train(args[0], int(args[1]), int(args[2]))
    elif cmd == "predsim":
        predsim()
    else:
        import real_r1_map
        getattr(real_r1_map, cmd)(*args)
