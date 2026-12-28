"""Render one synthetic fast-drone sequence with Isaac Sim (RTX): grayscale, depth, mover instance ids, poses.

    D:\\isaacsim\\isaac-sim-6.2.0\\python.bat scripts/sim/render_flight.py train_0 [--frames N] [--out D:/datasets/liquidsim]

Scene and trajectories come from scene.py (seeded), so the converter recomputes the same poses. Per render
frame (FPS = 500 Hz sim time) it writes, in chunks of CHUNK frames to <out>/<name>/render/chunk_XXXX.npz:
gray uint8 [n, 480, 640] (luma of the sRGB render), inst uint8 [n, 480, 640] (0 = static, k = mover k in
scene order), and every DEPTH_EVERY-th frame depth_mm uint16 (z-depth, 0 = none / farther than 65 m).
poses.npz: t, T_wc [N, 4, 4] (OpenCV camera -> world), T_wo [n_movers, N, 4, 4], mover names, K.

Textures are procedural PNGs written to <out>/textures (no downloads); lighting is a dome plus a sun.
Isaac Sim 6.2 standalone is used (the 5.1/6.0 RTX renderer crashes on this driver; see digital_twin/render_view.py).
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import scene as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--frames", type=int, default=0, help="render only the first N frames (test)")
ap.add_argument("--out", default="D:/datasets/liquidsim")
ap.add_argument("--subframes", type=int, default=1)
ap.add_argument("--smear-test", action="store_true")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": S.WIDTH, "height": S.HEIGHT})

import carb  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt  # noqa: E402

CHUNK, DEPTH_EVERY = 250, 5
fl = S.Flight(args.name)
out = os.path.join(args.out, args.name)
os.makedirs(os.path.join(out, "render"), exist_ok=True)
texdir = os.path.join(args.out, "textures")
os.makedirs(texdir, exist_ok=True)

st = carb.settings.get_settings()
st.set("/rtx/post/aa/op", 0)                 # no TAA/DLSS: temporal AA would smear fast motion across frames
st.set("/rtx/post/dlss/execMode", 0)
st.set("/rtx/post/motionblur/enabled", False)
st.set("/rtx/directLighting/sampledLighting/enabled", False)

omni.usd.get_context().new_stage()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)


# ---------------------------------------------------------------- textures and materials
def make_texture(path, seed, kind):
    """Procedural 512x512 texture: blurred noise blobs + random rectangles / tiles, moderate contrast."""
    if os.path.exists(path):
        return
    r = np.random.default_rng(seed)
    n = 512
    img = np.zeros((n, n))
    for sc in (8, 32, 128):  # multi-scale value noise, tileable via wrap-around upsampling
        g = r.random((n // sc, n // sc))
        img += np.kron(g, np.ones((sc, sc))) * sc ** 0.5
    k = np.ones(9) / 9   # soften the blocks
    img = np.apply_along_axis(lambda v: np.convolve(np.r_[v[-4:], v, v[:4]], k, "valid"), 0, img)
    img = np.apply_along_axis(lambda v: np.convolve(np.r_[v[-4:], v, v[:4]], k, "valid"), 1, img)
    img = (img - img.min()) / np.ptp(img)
    for _ in range(25 if kind != "ground" else 10):   # crisp edges (paint, posters, panel seams)
        x0, y0 = r.integers(0, n, 2)
        w, h = r.integers(20, 160, 2)
        img[y0:y0 + h, x0:x0 + w] = r.uniform(0, 1)
    if kind == "ground":   # tiles
        img[::64, :] *= 0.4
        img[:, ::64] *= 0.4
    base = r.uniform(0.25, 0.75, 3)
    rgb = np.clip((0.35 + 0.65 * img[..., None]) * base * 1.3, 0, 1)
    Image.fromarray((rgb * 255).astype(np.uint8)).save(path)


def material(name, tex):
    m = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    sh = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/pbr")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    rd = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/st")
    rd.CreateIdAttr("UsdPrimvarReader_float2")
    rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tx = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/tex")
    tx.CreateIdAttr("UsdUVTexture")
    tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex)
    tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return m


def box(path, size, tile, mat):
    """Box mesh centred at the origin, UVs in metres / tile so texture density is the same on every face."""
    sx, sy, sz = np.asarray(size) / 2
    faces = [  # (normal axis, sign) -> 4 corners
        [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, -sy, sz), (-sx, -sy, sz)],
        [(sx, sy, -sz), (-sx, sy, -sz), (-sx, sy, sz), (sx, sy, sz)],
        [(sx, -sy, -sz), (sx, sy, -sz), (sx, sy, sz), (sx, -sy, sz)],
        [(-sx, sy, -sz), (-sx, -sy, -sz), (-sx, -sy, sz), (-sx, sy, sz)],
        [(-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)],
        [(-sx, sy, -sz), (sx, sy, -sz), (sx, -sy, -sz), (-sx, -sy, -sz)],
    ]
    pts, uvs = [], []
    for f in faces:
        f = np.array(f)
        e1, e2 = np.linalg.norm(f[1] - f[0]), np.linalg.norm(f[3] - f[0])
        pts += [tuple(p) for p in f]
        uvs += [(0, 0), (e1 / tile, 0), (e1 / tile, e2 / tile), (0, e2 / tile)]
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    m.CreateFaceVertexCountsAttr([4] * 6)
    m.CreateFaceVertexIndicesAttr(list(range(24)))
    m.CreateSubdivisionSchemeAttr("none")
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    pv.Set(Vt.Vec2fArray([Gf.Vec2f(*u) for u in uvs]))
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return m


def set_T(xop, T):
    xop.Set(Gf.Matrix4d(np.asarray(T, float).T.tolist()))   # USD row-vector convention


mats = {}
for k in range(8):
    p = os.path.join(texdir, f"tex_{k}.png").replace("\\", "/")
    make_texture(p, 100 + k, "ground" if k == 0 else "wall")
    mats[k] = material(f"m{k}", p)

r = np.random.default_rng(fl.seed)
g = box("/World/Static/ground", (S.W + 4, S.H + 4, 0.2), 4.0, mats[0])
set_T(g.AddTransformOp(), np.r_[np.c_[np.eye(3), [0, 0, -0.1]], [[0, 0, 0, 1]]])
for i, (c, sz) in enumerate([((S.W / 2, 0), (0.3, S.H, S.WALL_H)), ((-S.W / 2, 0), (0.3, S.H, S.WALL_H)),
                             ((0, S.H / 2), (S.W, 0.3, S.WALL_H)), ((0, -S.H / 2), (S.W, 0.3, S.WALL_H))]):
    w = box(f"/World/Static/wall{i}", sz, 3.0, mats[1 + i % 3])
    set_T(w.AddTransformOp(), np.r_[np.c_[np.eye(3), [c[0], c[1], S.WALL_H / 2]], [[0, 0, 0, 1]]])
for i, (c, sz, yaw, kind) in enumerate(fl.statics):
    b = box(f"/World/Static/{kind}{i}", sz, 1.5, mats[4 + i % 2])
    set_T(b.AddTransformOp(), np.r_[np.c_[S.rot_z(yaw), c], [[0, 0, 0, 1]]])
movers = list(fl.movers)
mover_ops = {}
for k, name in enumerate(movers):
    size, kind, _ = fl.movers[name]
    tex = os.path.join(texdir, f"mover_{k}.png").replace("\\", "/")
    make_texture(tex, 200 + k, "mover")
    b = box(f"/World/Movers/{name}", size, 0.5 if kind == "walker" else 0.25, material(f"mv{k}", tex))
    mover_ops[name] = b.AddTransformOp()

UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(600.0)
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(2500.0)
sun.CreateAngleAttr(1.0)
UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(40, 0, 30))

A = 20.955
cam = UsdGeom.Camera.Define(stage, "/World/Cam")
cam.CreateFocalLengthAttr(A * S.K[0, 0] / S.WIDTH)
cam.CreateHorizontalApertureAttr(A)
cam.CreateVerticalApertureAttr(A * S.HEIGHT / S.WIDTH)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000.0))
cam_op = cam.AddTransformOp()
CV2USD = np.diag([1.0, -1.0, -1.0, 1.0])   # OpenCV camera axes -> USD camera axes (looks down -z, y up)

rp = rep.create.render_product("/World/Cam", (S.WIDTH, S.HEIGHT))
ann = {k: rep.AnnotatorRegistry.get_annotator(k) for k in ("rgb", "distance_to_image_plane", "instance_id_segmentation")}
for a in ann.values():
    a.attach(rp)


def set_time(t):
    set_T(cam_op, fl.T_wc(t) @ CV2USD)
    for name in movers:
        set_T(mover_ops[name], fl.T_wo(name, t))


def grab(sub):
    rep.orchestrator.step(rt_subframes=sub, delta_time=0.0, pause_timeline=True)
    rgb = np.asarray(ann["rgb"].get_data())[..., :3].astype(np.float32)
    d = np.asarray(ann["distance_to_image_plane"].get_data(), np.float32)
    seg = ann["instance_id_segmentation"].get_data()
    ids = np.asarray(seg["data"]).astype(np.int64)
    lab = seg["info"]["idToLabels"]
    inst = np.zeros(ids.shape, np.uint8)
    for sid, path in lab.items():
        path = str(path)
        for k, name in enumerate(movers):
            if path.startswith(f"/World/Movers/{name}"):
                inst[ids == int(sid)] = k + 1
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).round().astype(np.uint8)
    return gray, d, inst


set_time(0.0)
for _ in range(10):
    grab(8)

if args.smear_test:   # does a 1-subframe render after a large jump equal a converged render of the same pose?
    for t in (0.5, 1.0, 1.5):
        set_time(t - 0.01)
        grab(1)
        set_time(t)
        a = grab(args.subframes)[0].astype(np.float32)
        b = grab(16)[0].astype(np.float32)
        a2 = grab(args.subframes)[0].astype(np.float32)
        print(f"SMEAR t={t}: mean |{args.subframes}-sub - converged| = {np.abs(a - b).mean():.2f} DN, p99 {np.percentile(np.abs(a - b), 99):.1f};"
              f" same pose re-render p99 {np.percentile(np.abs(a2 - b), 99):.1f}", flush=True)
    Image.fromarray(a.astype(np.uint8)).save(os.path.join(out, "smear_test.png"))
    app.close()
    sys.exit()

ts = fl.times()
if args.frames:
    ts = ts[:args.frames]
T_wc = np.array([fl.T_wc(t) for t in ts])
T_wo = np.array([[fl.T_wo(n, t) for t in ts] for n in movers])
np.savez(os.path.join(out, "poses.npz"), t=ts, T_wc=T_wc, T_wo=T_wo, movers=np.array(movers), K=S.K,
         fps=S.FPS, depth_every=DEPTH_EVERY, sizes=np.array([fl.movers[n][0] for n in movers]))
tic = time.time()
for c0 in range(0, len(ts), CHUNK):
    f = os.path.join(out, "render", f"chunk_{c0 // CHUNK:04d}.npz")
    if os.path.exists(f):
        continue
    G, I, D = [], [], []
    for i in range(c0, min(c0 + CHUNK, len(ts))):
        set_time(ts[i])
        gray, d, inst = grab(args.subframes)
        G.append(gray)
        I.append(inst)
        if i % DEPTH_EVERY == 0:
            D.append(np.where(np.isfinite(d) & (d > 0) & (d < 65.0), d * 1000, 0).round().astype(np.uint16))
    np.savez_compressed(f, gray=np.stack(G), inst=np.stack(I), depth_mm=np.stack(D), first=c0)
    done = min(c0 + CHUNK, len(ts))
    print(f"{args.name}: {done}/{len(ts)} frames, {done / (time.time() - tic):.1f} fps", flush=True)
Image.fromarray(G[-1]).save(os.path.join(out, "last_gray.png"))
print("RENDER_DONE", args.name, flush=True)
app.close()
