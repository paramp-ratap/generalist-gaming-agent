"""A Generalist Gaming Agent that plays Off Line well and falls back to the starter for other games.

Off Line (assets/Racing/off-line/web_build/src/js/script.js):
  * 512x512 canvas. A 5 px green line runs down the middle (canvas x 253.5..258.5).
  * The player is a 32x32 box that starts at x=240, y=448 and moves 4 px per game tick
    (60 ticks/s) while an arrow key is down; it stops when the key comes up.
  * Orange squares (16..32 px) and blue squares (16 px) fall straight down at
    4 px/tick, speeding up x1.0001 every tick.
  * Score = ticks spent touching the line / 10. Health is 32: off the line costs 0.2 per
    tick, touching an orange square 1 per tick, a blue square gives +8.
  * When health reaches 0 the menu returns; Space starts a new attempt.

Policy:
  * Menu showing (no line in the centre column) -> press Space.
  * In play -> read the frame (player, orange and blue squares), predict where everything is
    over the next ~1.2 s, and pick the left/right move (a multiple of one frame, 12 px)
    that stays on the line while not touching an orange square, grabbing blue squares when
    hurt. Reaction latency is one grid point (4 frames): the move picked now starts then,
    after the move picked last time has played out, so the plan starts from there.
"""
from __future__ import annotations

import io
import json
import os
import time

import numpy as np
from PIL import Image

from gga.protocol import Action, Observation, ToolSpec

# ---------------------------------------------------------------- game constants (canvas px)
CANVAS = 512
PLAYER = 32
LINE_X0, LINE_X1 = 253.5, 258.5                 # the line's left and right edges
ON_LINE_MIN, ON_LINE_MAX = LINE_X0 - PLAYER, LINE_X1   # player.x strictly between these touches it
HOME_X = 240                                     # player.x where it starts (centred on the line)
PLAYER_Y = 448
TICKS_PER_FRAME = 3                              # 60 Hz game ticks per 20 fps harness frame
STEP_PX = 4 * TICKS_PER_FRAME                    # player movement per frame a key is held
GRID = 4                                         # frames between decision points
HORIZON = 24                                     # frames of look-ahead
MAX_MOVE = 8                                     # frames of movement a plan may start with
HOLDS = (0, 2, 4, 7, 10, 99)                     # frames a plan waits before walking back
PROGRAM = 8                                      # frames of the plan sent each decision
DECAY = 0.96                                     # per-frame discount: further ahead is less certain

# ---------------------------------------------------------------- cost weights (per game tick)
W_HIT = 12.0          # per tick touching an orange square (1 health per tick)
W_OFF = 2.0           # per tick off the line (0.2 health per tick plus the lost score)
W_POTION = 20.0       # per blue square collected (+8 health), only near the line and when hurt
POTION_REACH = 60     # px from the line's middle a blue square may be to be worth a detour
W_MOVE = 0.01         # tiny preference for staying still

OPENING = ("Space", "Enter", "click")
RESTARTS = ("reload", "relaunch")


def _log_path():
    return os.environ.get("OFFLINE_AGENT_LOG")


class _Fallback:
    """The starter template's behaviour, for every game but Off Line."""

    def __init__(self) -> None:
        self.last_elapsed = float("inf")
        self.turn = self.restarts = 0

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        if obs.elapsed_s < self.last_elapsed or (
                obs.elapsed_s == self.last_elapsed and not obs.last_action):
            self.turn = self.restarts = 0
        elif self.restarts < 2 and any(d.get("code") in RESTARTS
                                       for d in (obs.last_action or {}).get("dropped", [])):
            self.turn, self.restarts = 0, self.restarts + 1
        self.last_elapsed = obs.elapsed_s
        self.turn += 1
        if self.turn <= len(OPENING):
            opener = OPENING[self.turn - 1]
            if opener == "click":
                xy = next(t for t in tools if t.name == "click").parameters["properties"]
                return Action("click", {"x": xy["x"]["maximum"] // 2, "y": xy["y"]["maximum"] // 2})
            return Action("press_key", {"key": opener})
        return Action("sequence", {"steps": [{"keys": ["ArrowRight"], "duration_frames": 0}]})


# ---------------------------------------------------------------- perception helpers
def _components(mask: np.ndarray, cell: int = 4, min_cells: int = 3):
    """Bounding boxes (x0, y0, x1, y1 in mask px) of blobs at least min_cells cells wide.

    The mask is pooled into cell x cell blocks (a block counts when half its pixels are set),
    and blocks are joined 4-connected, which drops particles (8 px or less) cheaply."""
    h, w = mask.shape
    hc, wc = h // cell, w // cell
    pooled = mask[:hc * cell, :wc * cell].reshape(hc, cell, wc, cell).mean(axis=(1, 3)) > 0.5
    cells = set(map(tuple, np.argwhere(pooled)))
    boxes = []
    while cells:
        stack = [cells.pop()]
        ys, xs = [], []
        while stack:
            cy, cx = stack.pop()
            ys.append(cy)
            xs.append(cx)
            for n in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if n in cells:
                    cells.remove(n)
                    stack.append(n)
        if max(xs) - min(xs) + 1 < min_cells:
            continue
        # refine to pixels inside the blob's cells, one cell of margin
        y0, y1 = max(0, (min(ys) - 1) * cell), min(h, (max(ys) + 2) * cell)
        x0, x1 = max(0, (min(xs) - 1) * cell), min(w, (max(xs) + 2) * cell)
        sub = mask[y0:y1, x0:x1]
        rows, cols = np.flatnonzero(sub.any(axis=1)), np.flatnonzero(sub.any(axis=0))
        if len(rows) and len(cols):
            boxes.append((x0 + cols[0], y0 + rows[0], x0 + cols[-1] + 1, y0 + rows[-1] + 1))
    return boxes


class _Scene:
    """What one Off Line frame shows, in canvas coordinates."""

    def __init__(self, jpeg: bytes, canvas_box):
        img = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"), dtype=np.int16)
        self.full = img
        if canvas_box is None:
            canvas_box = self.find_canvas(img)
        self.canvas_box = canvas_box
        self.ok = canvas_box is not None
        if not self.ok:
            self.playing = False
            return
        x0, y0, x1, y1 = canvas_box
        self.scale = (x1 - x0) / CANVAS
        c = img[y0:y1, x0:x1]
        if self.scale != 1:
            # nearest-neighbour resample to exactly 512x512 so everything below is in canvas px
            idx_y = (np.arange(CANVAS) * (y1 - y0) / CANVAS).astype(int)
            idx_x = (np.arange(CANVAS) * (x1 - x0) / CANVAS).astype(int)
            c = c[idx_y][:, idx_x]
        r, g, b = c[..., 0], c[..., 1], c[..., 2]

        # the line: yellowgreen (154,205,50) while touched, slateblue (106,90,205) while not
        strip_r, strip_g, strip_b = r[:, 254:258], g[:, 254:258], b[:, 254:258]
        green = (strip_g > 160) & (strip_b < 120) & (strip_r > 100) & (strip_r < 210)
        slate = (strip_b > 160) & (strip_r > 70) & (strip_r < 150) & (strip_g < 130)
        green_rows = green.mean(axis=1) > 0.5
        slate_rows = slate.mean(axis=1) > 0.5
        self.line_rows = float((green_rows | slate_rows).mean())
        self.playing = self.line_rows > 0.35
        self.on_line = bool(green_rows.mean() > slate_rows.mean())
        if not self.playing:
            return

        # the player: dodgerblue / slateblue fill or black (lost health), a 32x32 block
        blueish = ((b - r) > 60) & (b > 150)
        black = (r < 70) & (g < 70) & (b < 70)
        pmask = blueish | black
        pmask[:60, :160] = False                     # the score text, top left
        self.player_x, self.player_y, self.health = self._find_player(pmask, black)

        # orange squares (255,165,0); the player's hit particles are too small to count
        omask = (r > 200) & (g > 115) & (g < 205) & (b < 90)
        self.obstacles = []
        for (x0_, y0_, x1_, y1_) in _components(omask, cell=4, min_cells=3):
            bw, bh = x1_ - x0_, y1_ - y0_
            edge = y0_ <= 1 or y1_ >= CANVAS - 1                  # cut by the canvas edge
            if not (13 <= bw <= 35) or bh > 35 or (bh < 13 and not edge):
                continue
            if omask[y0_:y1_, x0_:x1_].mean() < 0.75:           # particles are sparse
                continue
            self.obstacles.append((x0_, y0_, x1_, y1_))

        # blue squares (dodgerblue 30,144,255) away from the player and the score text
        dmask = (b > 200) & (r < 100) & (g > 100) & (g < 190)
        dmask[:60, :160] = False
        if self.player_x is not None:
            px, py = int(self.player_x), int(self.player_y)
            dmask[max(0, py - 6):py + PLAYER + 6, max(0, px - 6):px + PLAYER + 6] = False
        self.potions = [bx for bx in _components(dmask, cell=4, min_cells=3)
                        if (bx[2] - bx[0]) <= 22 and (bx[3] - bx[1]) <= 22]

    @staticmethod
    def find_canvas(img):
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
        nw = (r > 225) & (g > 195) & (g < 240) & (b > 140) & (b < 205)      # navajowhite
        rows = np.flatnonzero(nw.mean(axis=1) > 0.3)
        cols = np.flatnonzero(nw.mean(axis=0) > 0.3)
        if len(rows) < 200 or len(cols) < 200:
            return None
        x0, x1, y0, y1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
        side = min(x1 - x0, y1 - y0)
        return (int(x0), int(y0), int(x0 + side), int(y0 + side))

    @staticmethod
    def _find_player(pmask, black):
        k = 28
        ii = np.pad(pmask.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        sums = ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]
        y, x = np.unravel_index(int(np.argmax(sums)), sums.shape)
        if sums[y, x] < 0.6 * k * k:
            return None, None, None
        # tighten to the block's columns/rows inside a 44 px window around the best match
        wy0, wx0 = max(0, y - 8), max(0, x - 8)
        win = pmask[wy0:y + k + 8, wx0:x + k + 8]
        cols = np.flatnonzero(win.mean(axis=0) > 0.6)
        rows = np.flatnonzero(win.mean(axis=1) > 0.6)
        if not len(cols) or not len(rows):
            return float(x - 2), float(y - 2), None
        # choose the run of columns that holds the match (the line can sit next to it)
        cx = x - wx0 + k // 2
        run = cols[np.abs(cols - cx) <= 20]
        px0, px1 = run.min(), run.max() + 1
        if px1 - px0 > PLAYER + 2:                     # merged with the line: keep 32 px
            px0 = px0 if abs(px0 - (cx - 16)) < abs(px1 - (cx + 16)) else px1 - PLAYER
        px, py = wx0 + px0, wy0 + rows.min()
        blk = black[py:py + PLAYER, px:px + PLAYER]
        lost = int((blk.mean(axis=1) > 0.5).sum()) if blk.size else 0
        return float(px), float(py), float(max(0, PLAYER - lost))


# ---------------------------------------------------------------- the agent
class Agent:
    def __init__(self) -> None:
        self.fallback = _Fallback()
        self.last_elapsed = float("inf")
        self._reset_game()

    def _reset_game(self) -> None:
        self.canvas_box = None
        self.pending_dx = 0.0           # displacement of the program issued last, still to play
        self.attempt = None             # dict for the attempt in progress
        self.attempts = []
        self.menu_presses = 0
        self.speed_hist = []

    # ------------------------------------------------------------ logging
    def _log(self, **rec):
        path = _log_path()
        if path:
            try:
                with open(path, "a") as f:
                    f.write(json.dumps(rec, default=float) + "\n")
            except Exception:
                pass

    # ------------------------------------------------------------ main entry
    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        info = obs.info or {}
        new_game = obs.elapsed_s < self.last_elapsed or (
            obs.elapsed_s == self.last_elapsed and not obs.last_action)
        self.last_elapsed = obs.elapsed_s
        is_off_line = info.get("game_id") == "off_line" or str(info.get("description") or "").startswith(
            "Stay on the green line")                       # its brief, in case the name is withheld
        if not is_off_line:
            return self.fallback.step(obs, tools)
        if new_game:
            self._reset_game()
        t_start = time.perf_counter()
        try:
            action = self._off_line(obs)
        except Exception as e:                      # never let a vision bug cost the game
            self._log(t=obs.elapsed_s, error=repr(e))
            self.pending_dx = 0.0
            action = Action("sequence", {"steps": [{"keys": [], "duration_frames": 0}]})
        action.meta = {"ms": round((time.perf_counter() - t_start) * 1000, 1)}
        return action

    # ------------------------------------------------------------ Off Line
    def _off_line(self, obs: Observation) -> Action:
        scene = _Scene(obs.image, self.canvas_box)
        if scene.ok and self.canvas_box is None and scene.playing:
            self.canvas_box = scene.canvas_box       # lock the canvas once play is seen

        if not scene.ok or not scene.playing:
            self._end_attempt(obs)
            self.pending_dx = 0.0
            self.menu_presses += 1
            # Space starts an attempt; alternate with a beat of nothing so it is a fresh press
            if self.menu_presses % 2 == 1:
                return Action("sequence", {"steps": [{"keys": ["Space"], "duration_frames": 2},
                                                     {"keys": [], "duration_frames": 0}]})
            return Action("sequence", {"steps": [{"keys": [], "duration_frames": 0}]})

        self.menu_presses = 0
        if self.attempt is None:
            self.attempt = {"start": obs.elapsed_s, "frames": 0, "on": 0, "hits": 0, "min_health": 32}
            self.pending_dx = 0.0
        a = self.attempt
        a["frames"] += 1
        a["on"] += int(scene.on_line)
        if scene.health is not None:
            a["min_health"] = min(a["min_health"], scene.health)

        if scene.player_x is None:                   # lost the player for a frame: hold still
            self.pending_dx = 0.0
            return Action("sequence", {"steps": [{"keys": [], "duration_frames": 0}]})

        # obstacle fall speed (px per frame) from the attempt's age: 4 px/tick x 1.0001^ticks
        ticks = max(0.0, (obs.elapsed_s - a["start"]) * 60.0)
        v = 4.0 * (1.0001 ** ticks) * TICKS_PER_FRAME

        x_obs = scene.player_x
        x_start = float(np.clip(x_obs + self.pending_dx, 0, CANVAS - PLAYER))
        y = scene.player_y
        if scene.health is not None:
            a.setdefault("hp_reads", []).append(scene.health)
            a["hp_reads"] = a["hp_reads"][-3:]
        reads = a.get("hp_reads") or [32.0]
        health = float(np.median(reads))                        # one odd reading (a wobble) is ignored

        k, traj, plan_cost = self._choose(x_obs, x_start, y, v, scene, health)
        # the program: the plan's moves for its first PROGRAM frames after it starts (frame GRID);
        # only GRID of them play before the next reply replaces the rest
        moves = []
        prev = x_start
        for x in traj[GRID:GRID + PROGRAM]:
            d = x - prev
            moves.append("ArrowRight" if d > 0.5 else "ArrowLeft" if d < -0.5 else None)
            prev = x
        steps = []
        for m in moves:
            keys = [m] if m else []
            if steps and steps[-1]["keys"] == keys:
                steps[-1]["duration_frames"] += 1
            else:
                steps.append({"keys": keys, "duration_frames": 1})
        if steps[-1]["keys"]:
            steps.append({"keys": [], "duration_frames": 0})
        else:
            steps[-1]["duration_frames"] = 0
        self.pending_dx = float(traj[2 * GRID - 1]) - x_start
        frames = sum(1 for m in moves[:GRID] if m)
        if _log_path() and (a["frames"] % 5 == 1 or frames):
            self._log(t=round(obs.elapsed_s, 2), x=x_obs, y=y, hp=health, on=scene.on_line,
                      v=round(v, 1), k=k, cost=round(plan_cost, 1),
                      obst=[list(map(int, o)) for o in scene.obstacles], pot=len(scene.potions),
                      lat=(obs.last_action or {}).get("wall_latency_s"))
        return Action("sequence", {"steps": steps})

    def _trajectories(self, x_obs, x_start):
        """Player x for every plan over the horizon. A plan: let the last program finish, move k
        frames, hold h frames, then walk back to the line's middle. Returns (plans, P[plan, t])."""
        sign_p = 1.0 if x_start >= x_obs else -1.0
        pend = abs(x_start - x_obs)
        plans, rows = [], []
        for k in range(-MAX_MOVE, MAX_MOVE + 1):
            for h in HOLDS:
                xs, x = [], x_start
                for t in range(1, HORIZON + 1):
                    if t <= GRID:
                        xs.append(x_obs + sign_p * min(pend, STEP_PX * t))
                        continue
                    s = t - GRID
                    if s <= abs(k):
                        x = x_start + STEP_PX * s * (1 if k > 0 else -1)
                    elif s > abs(k) + h and abs(x - HOME_X) >= STEP_PX:
                        x += STEP_PX if x < HOME_X else -STEP_PX
                    x = min(max(x, 0.0), CANVAS - PLAYER)
                    xs.append(x)
                plans.append((k, h))
                rows.append(xs)
        return plans, np.array(rows)

    def _choose(self, x_obs, x_start, y, v, scene, health):
        plans, P = self._trajectories(x_obs, x_start)            # (n_plans, H)
        t = np.arange(1, HORIZON + 1, dtype=float)
        w = DECAY ** t

        def touches(boxes):
            """(n_plans, n_boxes, H): the player overlaps each falling box at each frame."""
            if not boxes:
                return np.zeros((len(plans), 0, HORIZON), bool)
            b = np.array(boxes, dtype=float)
            ydy0 = b[:, 1:2] + v * t                                # box top over time
            ydy1 = b[:, 3:4] + v * t
            yov = (y < ydy1) & (y + PLAYER > ydy0)                  # (n, H)
            xov = (P[:, None, :] < b[None, :, 2:3]) & (P[:, None, :] + PLAYER > b[None, :, 0:1])
            return xov & yov[None]

        hit = touches(scene.obstacles).any(axis=1)                  # (plans, H)
        off = ~((P > ON_LINE_MIN) & (P < ON_LINE_MAX))
        hp_loss = TICKS_PER_FRAME * (1.0 * hit + 0.2 * off)
        cost = (w * TICKS_PER_FRAME * (W_HIT * hit + W_OFF * off)).sum(axis=1)
        near = [q for q in scene.potions if abs((q[0] + q[2]) / 2 - (HOME_X + PLAYER / 2)) < POTION_REACH]
        if near and health < PLAYER - 6:
            got = touches(near).any(axis=2)                         # (plans, n_potions)
            cost -= W_POTION * got.sum(axis=1)
        dead = (np.cumsum(hp_loss, axis=1) >= health).any(axis=1)
        cost += 500.0 * dead
        cost += np.array([W_MOVE * abs(k) + 0.002 * h for k, h in plans])
        i = int(np.argmin(cost))
        return plans[i][0], P[i], float(cost[i])

    def _end_attempt(self, obs: Observation) -> None:
        if self.attempt is None:
            return
        a = self.attempt
        a["end"] = obs.elapsed_s
        a.pop("hp_reads", None)
        a["est_score"] = round(a["on"] * GRID * TICKS_PER_FRAME / 10)   # observed frames are every 4th
        self.attempts.append(a)
        self._log(attempt=len(self.attempts), **a)
        self.attempt = None
