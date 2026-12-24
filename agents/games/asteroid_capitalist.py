"""Asteroid Capitalist: side-scrolling shooter (Phaser). Score = dollars from kills.

Policy: on the menu click Play. In play, read the ship (white hull with green trim), enemies
(red), enemy shots (blue); aim the pointer where the chosen enemy will be when the shot gets
there and hold the left button the whole time. Steer with a short look-ahead planner: every
decision it simulates the ship's own physics (it drifts after a key is let go) for each of a
few key plans and keeps the one that stays farthest from where enemies and shots will be.

Mechanics read from play, not from any level table: every enemy drifts left at the same speed
(curved flyers also move up and down), enemy shots fly straight at where the ship was when they
were fired, the brown and grey rocks are background and harmless, and after a death the ship
comes back blinking and cannot be hit for a few seconds.
"""
from __future__ import annotations

import json
import os

import numpy as np

from gga.protocol import Action

from .common import click, components, decode

PLAY = (800, 625)

# screen px (the 1920x1080 game is drawn at 1600x900, top-left)
G2S = 1600 / 1920
X_LO, X_HI = 50 * G2S, 1870 * G2S          # where the game clamps the ship's centre
Y_LO, Y_HI = 50 * G2S, 1030 * G2S
HOME_X = 230
ENEMY_VX = -150.0                           # px/s, measured: the same for every enemy
SHOT_SPEED = 750.0                          # enemy shots, px/s
LASER_SPEED = 750.0                         # our shots, px/s
R_ENEMY = 70 * G2S + 8                      # contact distance (two 35 px circles) plus a margin
R_SHOT = 40 * G2S + 8                       # a 5 px shot against the ship's 35 px circle

# the ship's physics in game px per 1/60 s, stepped at the game's 20 fps (scale 3 a frame)
ACCEL, VMAX, DRAG, SCALE = 1.5, 7.5, 0.005, 3.0
FRAME_S = 1 / 20
LAG_FRAMES = 4                              # a reply takes effect at the next grid point
SEG1_FRAMES = 8                             # the plan's first keys, then its second keys
HORIZON_FRAMES = 28                         # 1.4 s in all

DIRS = [(-1, 0), (1, 0), (0, 0), (-1, -1), (1, -1), (0, -1), (-1, 1), (1, 1), (0, 1)]  # (dy, dx)
PLANS = [(d1, d2) for d1 in DIRS for d2 in ((-1, 0), (1, 0), (0, 0))]


def _blobs(mask, min_cells, min_w=2):
    return [((c[0] + c[2]) / 2, (c[1] + c[3]) / 2, c) for c in components(mask, cell=4, min_w=min_w) if c[4] >= min_cells]


def _keys_dir(keys):
    dy = (1 if "s" in keys else 0) - (1 if "w" in keys else 0)
    dx = (1 if "d" in keys else 0) - (1 if "a" in keys else 0)
    return dy, dx


def _simulate(pos, vel, lag_dir, plans):
    """Ship centres (P, T, 2) in screen px for each plan. vel in game px per 1/60 s."""
    P = len(plans)
    p = np.tile(np.asarray(pos, float), (P, 1))
    v = np.tile(np.asarray(vel, float), (P, 1))
    d1 = np.array([[pl[0][1], pl[0][0]] for pl in plans], float)      # (dx, dy)
    d2 = np.array([[pl[0][1], pl[1][0]] for pl in plans], float)      # keep dx, second dy
    lag = np.tile(np.array([lag_dir[1], lag_dir[0]], float), (P, 1))
    out = np.empty((P, HORIZON_FRAMES, 2))
    for k in range(HORIZON_FRAMES):
        d = lag if k < LAG_FRAMES else (d1 if k < LAG_FRAMES + SEG1_FRAMES else d2)
        speed = np.hypot(v[:, 0], v[:, 1])[:, None]
        acc = ACCEL * d - DRAG * speed * v
        v = v + acc * SCALE
        speed = np.hypot(v[:, 0], v[:, 1])[:, None]
        v = np.where(speed > VMAX, v * (VMAX / np.maximum(speed, 1e-9)), v)
        v = np.where(np.hypot(v[:, 0], v[:, 1])[:, None] ** 2 < 0.5 * SCALE, 0.0, v)
        p = p + v * SCALE * G2S
        p[:, 0] = np.clip(p[:, 0], X_LO, X_HI)
        p[:, 1] = np.clip(p[:, 1], Y_LO, Y_HI)
        out[:, k] = p
    return out


class Policy:
    def __init__(self) -> None:
        self.no_ship = 0
        self.ship = None             # (x, y) last seen
        self.ship_t = None
        self.vel = np.zeros(2)       # game px per 1/60 s
        self.keys = []               # keys sent last decision
        self.prev_t = None
        self.enemies = []            # (x, y, vx, vy)
        self.shots = []
        self.safe_until = -1.0       # after a respawn the ship cannot be hit for a while
        self.lives = None
        self.n = 0
        self.big = []                # (t, x, y) of a hovering cluster at the right (a boss)

    # ---------------------------------------------------------------- seeing
    def _find_ship(self, img):
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
        green = (g > 150) & (r < 150) & (b < 100)
        green[:46, :720] = False                         # the lives icons
        white = (r > 185) & (g > 185) & (b > 185)
        best = None
        for x, y, c in _blobs(green, 4):
            x0, y0, x1, y1 = max(0, c[0] - 16), max(0, c[1] - 16), c[2] + 16, c[3] + 16
            hull = int(white[y0:y1, x0:x1].sum())
            if hull < 250:                                   # a laser bolt: little white nearby (hull ~600)
                continue
            if self.ship is not None and self.no_ship < 8 and np.hypot(x - self.ship[0], y - self.ship[1]) > 160:
                continue
            score = hull + 4 * c[4]
            if best is None or score > best[0]:
                best = (score, x, y)
        return None if best is None else (best[1], best[2])

    @staticmethod
    def _lives(img):
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
        green = (g > 150) & (r < 150) & (b < 100)
        n = 0
        for i in range(8):
            cx = int((30 + 80 * i) * G2S)
            if green[12:40, max(0, cx - 14):cx + 14].sum() > 6:
                n += 1
        return n

    def step(self, obs, tools) -> Action:
        self.n += 1
        img = decode(obs.image)[:900]
        h, w, _ = img.shape
        now = obs.elapsed_s
        if self.prev_t is not None and now < self.prev_t - 1:   # a new game: forget everything
            self.__init__()
        ship = self._find_ship(img)
        if ship is None:                                     # blinking after a respawn: look at older frames
            for _, jpg in reversed((obs.frames or [])[:-1]):
                ship = self._find_ship(decode(jpg)[:900])
                if ship is not None:
                    break
        lives = self._lives(img)

        if ship is None:
            self.no_ship += 1
            self.prev_t = now
            if self.no_ship >= 14 and self.no_ship % 5 == 4:     # menu (game over or not started)
                self.ship = None
                return click(*PLAY)
            self.keys = []
            return Action("sequence", {"steps": [{"keys": [], "buttons": ["left"], "x": 1400, "y": 450,
                                                  "duration_frames": 4}]})
        px, py = ship
        dt = max(0.05, now - self.prev_t) if self.prev_t is not None else None
        if self.ship is not None and self.no_ship >= 4:      # back after a death
            self.safe_until = now + 2.6
            self.vel = np.zeros(2)
        elif self.ship is not None and dt and self.no_ship == 0:
            meas = np.array([px - self.ship[0], py - self.ship[1]]) / dt / G2S / 60.0
            self.vel = 0.5 * self.vel + 0.5 * np.clip(meas, -VMAX, VMAX)
        self.no_ship = 0

        # ------------------------------------------------------------ objects
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
        red = (r > 140) & (g < 80) & (b < 80)
        red[:46, :720] = False
        enemies = [(x, y) for x, y, c in _blobs(red, 3)]
        blue = (b > 170) & (g > 110) & (r < 100)
        blue[:46, :720] = False
        shots = [(x, y) for x, y, c in _blobs(blue, 1, min_w=1)]

        self.enemies = self._track(enemies, self.enemies, dt, enemy=True, ship=(px, py))
        self.shots = self._track(shots, self.shots, dt, enemy=False, ship=(px, py))
        self.prev_t = now

        boss = self._boss(now, enemies)                                      # (tested: moving nearer it costs lives)
        home = HOME_X

        # ------------------------------------------------------------ steer
        traj = _simulate((px, py), self.vel, _keys_dir(self.keys), PLANS)     # (P, T, 2)
        ts = (np.arange(HORIZON_FRAMES) + 1) * FRAME_S                        # (T,)
        wt = np.where(ts < 0.7, 1.0, 1.0 - 0.6 * (ts - 0.7) / 0.7)           # nearer: surer
        cost = np.zeros(len(PLANS))
        invulnerable = now < self.safe_until
        for objs, radius, weight in ((self.enemies, R_ENEMY, 1.0), (self.shots, R_SHOT, 1.3)):
            if not objs or invulnerable:
                continue
            o = np.array(objs, float)                                          # (N, 4)
            ox = o[:, 0:1] + o[:, 2:3] * ts                                    # (N, T)
            oy = o[:, 1:2] + o[:, 3:4] * ts
            dx = traj[:, None, :, 0] - ox[None]                                # (P, N, T)
            dy = traj[:, None, :, 1] - oy[None]
            clear = np.hypot(dx, dy) - radius
            hit = (clear < 0) * (10.0 + 0.2 * -clear)
            near = np.exp(-np.maximum(clear, 0) / 22.0)
            per_obj = np.max((hit + near) * wt, axis=2)                       # (P, N) worst moment
            cost += weight * per_obj.sum(axis=1)
        end = traj[:, -1]
        mid = traj[:, LAG_FRAMES + SEG1_FRAMES]
        cost += 0.35 * ((end[:, 1] - 450) / 400) ** 2                         # keep room on both sides
        cost += 0.35 * ((end[:, 0] - home) / 300) ** 2
        cost += 0.6 * np.maximum(0, (end[:, 0] - home - 290) / 200) ** 2       # never wander to the right
        edge = np.minimum(mid[:, 1] - Y_LO, Y_HI - mid[:, 1])
        cost += 0.4 * np.exp(-edge / 40.0)                                    # walls take away escape routes
        top = traj[:, LAG_FRAMES:, 1].min(axis=1) - Y_LO
        cost += 1.5 * np.exp(-top / 35.0)                                     # the top band: the HUD hides the ship there
        best = int(np.argmin(cost))
        (dy1, dx1), _ = PLANS[best]
        keys = (["w"] if dy1 < 0 else ["s"] if dy1 > 0 else []) + (["a"] if dx1 < 0 else ["d"] if dx1 > 0 else [])
        self.keys = keys

        # ------------------------------------------------------------ aim
        ax, ay = self._aim_boss(px, py, now, boss) if boss else self._aim(px, py)
        self.ship = (px, py)
        if os.environ.get("AST_LOG"):
            with open(os.environ["AST_LOG"], "a") as f:
                f.write(json.dumps({"t": round(now, 2), "ship": [round(px), round(py)], "lives": lives,
                                    "keys": keys, "cost": round(float(cost[best]), 2), "inv": invulnerable, "boss": boss, "aim": [round(ax), round(ay)],
                                    "en": [[round(a), round(b), round(c), round(d)] for a, b, c, d in self.enemies],
                                    "sh": [[round(a), round(b), round(c), round(d)] for a, b, c, d in self.shots]}) + "\n")
        return Action("sequence", {"steps": [{"keys": keys, "buttons": ["left"],
                                              "x": int(np.clip(ax, 0, w - 1)), "y": int(np.clip(ay, 0, h - 1)),
                                              "duration_frames": 4}]},
                      {"ship": [round(px), round(py)], "n_enemies": len(self.enemies), "lives": lives})

    # ---------------------------------------------------------------- tracking
    def _track(self, objs, prev, dt, enemy, ship):
        """(x, y, vx, vy) per object, matched to last decision's objects moved by their velocity."""
        out = []
        used = set()
        for x, y in objs:
            best, bd = None, None
            if dt and prev:
                for j, (qx, qy, qvx, qvy) in enumerate(prev):
                    if j in used:
                        continue
                    fx, fy = qx + qvx * dt, qy + qvy * dt
                    d = np.hypot(x - fx, y - fy)
                    gate = 40 if enemy else 70
                    if d < gate and (bd is None or d < bd):
                        best, bd = j, d
            if enemy:
                vx, vy = ENEMY_VX, 0.0                          # new: drifting left like the rest
                if best is not None:                            # a hovering boss is measured, not assumed
                    q = prev[best]
                    vx = 0.5 * q[2] + 0.5 * float(np.clip((x - q[0]) / dt, -400, 200))
                    vy = 0.5 * q[3] + 0.5 * float(np.clip((y - q[1]) / dt, -400, 400))
            else:
                if best is not None:
                    q = prev[best]
                    vx, vy = (x - q[0]) / dt, (y - q[1]) / dt
                    s = np.hypot(vx, vy)
                    if s > 1:                                   # shots fly at one speed
                        vx, vy = vx / s * SHOT_SPEED, vy / s * SHOT_SPEED
                else:                                           # new shot: aimed at the ship
                    ux, uy = ship[0] - x, ship[1] - y
                    s = max(1.0, np.hypot(ux, uy))
                    vx, vy = ux / s * SHOT_SPEED, uy / s * SHOT_SPEED
            if best is not None:
                used.add(best)
            out.append((x, y, vx, vy))
        return out

    def _boss(self, now, blobs):
        """Centre of a red cluster that hovers at the right edge, once it has hovered for 1.5 s."""
        right = [(x, y) for x, y in blobs if x > 1250]
        if len(right) >= 2:
            self.big.append((now, float(np.mean([x for x, _ in right])), float(np.mean([y for _, y in right]))))
        self.big = [b for b in self.big if now - b[0] < 6.0]
        recent = [b for b in self.big if now - b[0] < 1.5]
        if len(recent) < 5 or not right or now - self.big[0][0] < 1.4:
            return None
        xs = [b[1] for b in recent]
        if max(xs) - min(xs) > 50:                             # still drifting: ordinary enemies
            return None
        vxs = [vx for x, _, vx, _ in self.enemies if x > 1250]
        if not vxs or np.median(vxs) < -80:                    # a stream of drifters, not one hovering ship
            return None
        return [round(float(np.median(xs))), round(self.big[-1][2])]

    def _aim_boss(self, px, py, now, boss):
        """It sweeps up and down smoothly: fit y = c + a sin(wt) + b cos(wt) to the last seconds and
        aim where it will be when a shot fired at the next grid point reaches it."""
        hist = [b for b in self.big if abs(b[1] - boss[0]) < 60]
        t = np.array([b[0] for b in hist]) - now
        y = np.array([b[2] for b in hist])
        best = None
        if len(t) >= 8 and t[-1] - t[0] > 2.0:
            for w in np.linspace(0.25, 2.5, 46):
                A = np.stack([np.ones_like(t), np.sin(w * t), np.cos(w * t)], 1)
                coef, *_ = np.linalg.lstsq(A, y, rcond=None)
                err = float(np.sum((A @ coef - y) ** 2))
                if best is None or err < best[0]:
                    best = (err, w, coef)
        bx = boss[0]
        travel = (bx - px) / LASER_SPEED
        ty = boss[1]
        for _ in range(2):
            ft = 0.2 + travel
            if best is not None and best[0] / len(t) < 30 ** 2:
                _, w, c = best
                ty = c[0] + c[1] * np.sin(w * ft) + c[2] * np.cos(w * ft)
            ty = float(np.clip(ty, y.min() - 40 if len(y) else 80, y.max() + 40 if len(y) else 820))
            travel = np.hypot(bx - px, ty - py) / LASER_SPEED
        return bx, ty

    def _aim(self, px, py):
        """Lead the enemy we can hit soonest, favouring ones heading into the ship."""
        best = None
        for x, y, vx, vy in self.enemies:
            if x < px + 20:                                    # gone past: it never comes back
                continue
            # time for a shot to meet it: |e + v t - s| = LASER_SPEED t
            ex, ey = x - px, y - py
            a = vx * vx + vy * vy - LASER_SPEED ** 2
            bq = 2 * (ex * vx + ey * vy)
            c = ex * ex + ey * ey
            disc = bq * bq - 4 * a * c
            if disc < 0:
                continue
            t = (-bq - np.sqrt(disc)) / (2 * a)
            if t <= 0:
                t = (-bq + np.sqrt(disc)) / (2 * a)
            if t <= 0:
                continue
            tx, ty = x + vx * t, float(np.clip(y + vy * t, 80, 820))
            reach = (x - px) / -vx if vx < -50 else 99.0      # seconds until it is at the ship's x
            threat = reach < 5 and abs(y + vy * reach - py) < 120
            score = t - (0.6 if threat else 0.0) + 0.0015 * abs(y - py)
            if best is None or score < best[0]:
                best = (score, tx, ty)
        if best is None:
            return px + 600, py
        return best[1], best[2]
