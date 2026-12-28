"""Scene, mover paths and camera trajectory for the synthetic fast-drone sequences (pure numpy).

Shared by render_flight.py (Isaac Sim's python) and the event converter / loader (repo .venv), so both
sides compute the exact same poses from (seed, kind, speed). World: z up, metres. Camera frame: OpenCV
(x right, y down, z forward), T_wc = camera -> world, like EVIMO2. Object poses: T_wo = object -> world.

Layout: a 32 x 24 m walled arena. The camera flies a closed, wobbly loop (about 55 m) at constant speed
with banking and a sinusoidal yaw wiggle on top of the path heading. Static boxes and pillars sit off the
flight corridor. Movers: two walkers (people-sized boxes, back and forth across the loop, with pauses) and
two small drones: one chases the camera along the same loop at a lower speed, one circles across it.
"""

import numpy as np

W, H, WALL_H = 32.0, 24.0, 4.0
K = np.array([[556.0, 0, 319.5], [0, 556.0, 239.5], [0, 0, 1]])   # EVIMO2-like focal length (hfov 60 deg); centred, pixel-centre convention
WIDTH, HEIGHT = 640, 480
G = np.array([0, 0, -9.81])

# name -> (seed, camera speed m/s, yaw wiggle amplitude deg, wiggle Hz, duration s)
SEQS = {
    "train_0": (10, 4.0, 18, 1.0, 8.0),
    "train_1": (11, 6.0, 14, 1.1, 8.0),
    "train_2": (12, 8.0, 10, 1.0, 8.0),
    "val_0": (13, 5.0, 15, 1.0, 5.0),
    "eval_0": (20, 5.0, 15, 1.1, 8.0),
    "eval_1": (21, 7.0, 12, 1.0, 8.0),
    "slow_0": (30, 0.3, 8, 0.4, 8.0),   # EVIMO2-like control: 0.3 m/s, gentle rotation
}
FPS = 500


def loop_point(s, seed):
    """Closed loop through the arena, parameter s in [0, 2 pi): (x, y, z)."""
    r = np.random.default_rng(seed)
    a, b = 10.5 + r.uniform(-1, 1), 7.0 + r.uniform(-1, 1)
    ph = r.uniform(0, 2 * np.pi, 3)
    k = 1 + 0.07 * np.sin(2 * s + ph[0]) + 0.03 * np.sin(3 * s + ph[1])
    return np.stack([a * np.cos(s) * k, b * np.sin(s) * k, 2.3 + 0.3 * np.sin(2 * s + ph[2])], -1)   # z above the walkers (1.75 m)


class Loop:
    """Arc-length parametrisation of loop_point: pos(d) for distance d along the loop (wraps)."""

    def __init__(self, seed, n=20000):
        s = np.linspace(0, 2 * np.pi, n + 1)
        p = loop_point(s, seed)
        self.d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        self.s, self.length = s, self.d[-1]
        self.seed = seed

    def pos(self, dist):
        return loop_point(np.interp(np.mod(dist, self.length), self.d, self.s), self.seed)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def body_to_world(yaw, pitch, roll):
    """Body frame x forward, y left, z up (ZYX Euler)."""
    cp, sp, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rot_z(yaw) @ Ry @ Rx


# camera axes in body axes: x_cam = -y_body (right), y_cam = -z_body (down), z_cam = x_body (forward)
R_BC = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)


class Flight:
    """Everything time-dependent for one sequence: camera and object poses at any t."""

    def __init__(self, name):
        self.name = name
        self.seed, self.v, self.wig, self.fwig, self.dur = SEQS[name]
        self.loop = Loop(self.seed)
        r = np.random.default_rng(self.seed + 1000)
        self.d0 = r.uniform(0, self.loop.length)
        self.wph = r.uniform(0, 2 * np.pi)
        self.statics = self._statics(r)
        self.movers = self._movers(r)

    # ---- camera
    def cam_pos(self, t):
        return self.loop.pos(self.d0 + self.v * np.asarray(t, float))

    def T_wc(self, t, eps=0.03):
        p = self.cam_pos(t)
        dp = (self.cam_pos(t + eps) - self.cam_pos(t - eps)) / (2 * eps)
        acc = (self.cam_pos(t + eps) - 2 * p + self.cam_pos(t - eps)) / eps ** 2
        yaw = np.arctan2(dp[1], dp[0]) + np.radians(self.wig) * np.sin(2 * np.pi * self.fwig * t + self.wph)
        a_lat = np.cross(dp / max(np.linalg.norm(dp), 1e-9), acc)[2]   # signed lateral accel (left turn > 0)
        roll = -np.arctan2(a_lat, 9.81)                                 # bank into the turn
        pitch = 0.05 + 0.04 * np.sin(2 * np.pi * 0.37 * t)              # slight nose-down tilt
        T = np.eye(4)
        T[:3, :3] = body_to_world(yaw, pitch, roll) @ R_BC
        T[:3, 3] = p
        return T

    # ---- static scene: (centre xyz, size xyz, yaw, kind)
    def _statics(self, r):
        out = []
        while len(out) < 26:
            c = np.r_[r.uniform(-W / 2 + 1.5, W / 2 - 1.5), r.uniform(-H / 2 + 1.5, H / 2 - 1.5)]
            pillar = len(out) % 3 == 0
            sz = np.r_[0.5, 0.5, WALL_H] if pillar else np.r_[r.uniform(0.6, 2.5, 2), r.uniform(0.5, 2.5)]
            if self._near_loop(c, 1.6 + 0.5 * sz[:2].max()):
                continue
            out.append((np.r_[c, sz[2] / 2], sz, r.uniform(0, np.pi), "pillar" if pillar else "box"))
        return out

    def _near_loop(self, c, margin):
        pts = self.loop.pos(np.linspace(0, self.loop.length, 800))[:, :2]
        return np.linalg.norm(pts - c, axis=1).min() < margin

    # ---- movers: dict name -> (size xyz, kind, params)
    def _movers(self, r):
        L = self.loop.length
        m = {}
        # slow control: movers must be in front of a camera that travels only ~2.4 m
        span = (self.v * self.dur) if self.v > 1 else 8.0
        for k in range(2):  # walkers cross the loop at a point ahead of the camera, perpendicular to it
            d = self.d0 + (0.3 + 0.35 * k) * span + (3.0 if self.v < 1 else 0)
            p = self.loop.pos(d)
            tang = self.loop.pos(d + 0.5) - self.loop.pos(d - 0.5)
            nrm = np.r_[-tang[1], tang[0]] / np.linalg.norm(tang[:2])
            m[f"walker{k}"] = (np.r_[0.5, 0.4, 1.75], "walker",
                               dict(c=p[:2], n=nrm, half=r.uniform(2.5, 4.0), v=r.uniform(1.0, 2.0),
                                    pause=1.0 if k == 1 else 0.0, ph=r.uniform(0, 1)))
        # chaser drone: same loop, ahead of the camera, slower
        m["drone0"] = (np.r_[0.5, 0.5, 0.18], "chaser",
                       dict(d=self.d0 + (6.0 if self.v > 1 else 5.0), v=min(0.6 * self.v, 4.0) if self.v > 1 else 1.5,
                            dz=r.uniform(-0.6, -0.3), lat=1.5 * r.choice([-1, 1])))   # offset: the camera overtakes it, never hits it
        # crossing drone: circle centred on a loop point ahead, radius 3 m, 3-5 m/s
        p = self.loop.pos(self.d0 + (0.55 * span if self.v > 1 else 7.0))
        m["drone1"] = (np.r_[0.45, 0.45, 0.15], "circle",
                       dict(c=p[:2], z=r.uniform(1.0, 1.6), R=3.0, v=r.uniform(3.0, 5.0), ph=r.uniform(0, 2 * np.pi)))
        return m

    def T_wo(self, name, t):
        size, kind, q = self.movers[name]
        T = np.eye(4)
        if kind == "walker":
            per = 4 * q["half"] / q["v"] + 2 * q["pause"]        # out and back plus a pause at each end
            u = np.mod(t / per + q["ph"], 1.0) * per
            leg = 2 * q["half"] / q["v"]
            if u < leg:
                s = -q["half"] + q["v"] * u
            elif u < leg + q["pause"]:
                s = q["half"]
            elif u < 2 * leg + q["pause"]:
                s = q["half"] - q["v"] * (u - leg - q["pause"])
            else:
                s = -q["half"]
            T[:3, :3] = rot_z(np.arctan2(q["n"][1], q["n"][0]))
            T[:3, 3] = np.r_[q["c"] + s * q["n"], size[2] / 2]
        elif kind == "chaser":
            d = q["d"] + q["v"] * t
            p, p2 = self.loop.pos(d), self.loop.pos(d + 0.2)
            T[:3, :3] = rot_z(np.arctan2(p2[1] - p[1], p2[0] - p[0]))
            nrm = np.r_[p[1] - p2[1], p2[0] - p[0], 0] / max(np.linalg.norm(p2[:2] - p[:2]), 1e-9)
            T[:3, 3] = p + q["lat"] * nrm + np.r_[0, 0, q["dz"]]
        else:
            a = q["ph"] + q["v"] / q["R"] * t
            T[:3, :3] = rot_z(a + np.pi / 2)
            T[:3, 3] = np.r_[q["c"] + q["R"] * np.r_[np.cos(a), np.sin(a)], q["z"] + 0.2 * np.sin(1.7 * t)]
        return T

    def times(self):
        return np.arange(int(round(self.dur * FPS))) / FPS


if __name__ == "__main__":  # self-check: speeds and yaw rates per sequence, poses orthonormal
    for n in SEQS:
        f = Flight(n)
        ts = np.arange(0, f.dur, 0.01)
        P = np.array([f.cam_pos(t) for t in ts])
        Rs = np.array([f.T_wc(t)[:3, :3] for t in ts])
        assert np.allclose(Rs @ Rs.transpose(0, 2, 1), np.eye(3), atol=1e-9)
        sp = np.linalg.norm(np.diff(P, axis=0), axis=1) / 0.01
        dR = np.einsum("nji,njk->nik", Rs[:-1], Rs[1:])
        w = np.degrees(np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1))) / 0.01
        dmin = {k: min(np.linalg.norm(f.T_wo(k, t)[:3, 3] - f.cam_pos(t)) for t in ts) for k in f.movers}
        assert min(dmin.values()) > 1.0, dmin   # the camera never flies through a mover
        mv = {k: np.linalg.norm(np.diff([f.T_wo(k, t)[:3, 3] for t in ts], axis=0), axis=1).max() / 0.01 for k in f.movers}
        print(f"{n}: speed {sp.mean():.2f} m/s (max {sp.max():.2f}), |w| max {w.max():.0f} deg/s, loop {f.loop.length:.1f} m, "
              f"movers max m/s " + ", ".join(f"{k} {v:.1f}" for k, v in mv.items()) + ", min camera distance " + ", ".join(f"{v:.1f}" for v in dmin.values()))
