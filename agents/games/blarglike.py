"""Blarglike: turn-based dungeon (assets/Adventure/blarglike, GameMaker).

Rules (Blarglike.js, scr_move_player): a 30x20 grid. Every move costs 1 battery, bumping a wall
too. Walking onto an orange battery: +5 net. Bumping a pink creature kills it: +1 nutrient and
+10 battery net (the player stays put). Walking onto the stairs: floor +1 and a new map. Battery
starts at 50 (max 50); at 0 the run ends and R restarts. Score = floor x nutrients.

Policy: read the grid every decision; hunt the nearest reachable creature (BFS, creatures move
one random step per turn), otherwise take the stairs. Batteries are picked up when the estimate
runs low. One arrow press per decision, only when the player sprite sits on a tile (presses during
the step animation are ignored by the game anyway).
"""
from __future__ import annotations

import json
import os
from collections import deque

import numpy as np

from gga.protocol import Action

from .common import decode, idle, key

COLS, ROWS = 30, 20
WALL, FLOOR, PLAYER, ENEMY, BATTERY, EXIT = range(6)
DIRS = {"ArrowUp": (0, -1), "ArrowDown": (0, 1), "ArrowLeft": (-1, 0), "ArrowRight": (1, 0)}
HUNT_MAX = 10            # chase a creature at most this many steps away (a kill is +10 battery)
LOW_BATTERY = 14


class Board:
    def __init__(self, img: np.ndarray):
        self.ok = False
        nonblack = img.max(-1) > 40
        rows = np.flatnonzero(nonblack.mean(1) > 0.5)
        cols = np.flatnonzero(nonblack.mean(0) > 0.5)
        if len(rows) < 300 or len(cols) < 500:
            return
        x0, x1, y0, y1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
        tw, th = (x1 - x0) / COLS, (y1 - y0) / ROWS
        if not (0.85 < tw / th < 1.15):
            return
        self.x0, self.y0, self.tw, self.th = x0, y0, tw, th
        m = max(3, int(tw * 0.09))
        s = int(min(tw, th)) - 2 * m
        tiles = np.zeros((ROWS, COLS, s, s, 3), np.int16)
        for cy in range(ROWS):
            for cx in range(COLS):
                ty, tx = int(y0 + cy * th) + m, int(x0 + cx * tw) + m
                tiles[cy, cx] = img[ty:ty + s, tx:tx + s]
        r, g, b = tiles[..., 0], tiles[..., 1], tiles[..., 2]
        bright = (tiles.max(-1) > 120).mean((2, 3))
        yellow = ((r > 180) & (g > 170) & (b < 130)).mean((2, 3))
        pink = ((r > 200) & (g < 140) & (b > 90)).mean((2, 3))
        orange = ((r > 200) & (g > 80) & (g < 175) & (b < 90)).mean((2, 3))
        wallish = bright > 0.3
        grid = np.full((ROWS, COLS), FLOOR)
        if wallish.sum() > 20:
            tmpl = np.median(tiles[wallish], axis=0)
            diff = np.abs(tiles - tmpl).mean((2, 3, 4))
            grid[wallish] = WALL
            grid[wallish & (diff > 62)] = EXIT
        grid[orange > 0.06] = BATTERY
        grid[pink > 0.06] = ENEMY
        grid[yellow > 0.03] = PLAYER
        self.grid = grid
        self.yellow = yellow
        ps = np.argwhere(grid == PLAYER)
        self.player = None
        self.aligned = False
        self.n_yellow = len(ps)              # 1 in play; many on the title and death screens (flowers)
        if len(ps) == 1:
            cy, cx = ps[np.argmax(yellow[ps[:, 0], ps[:, 1]])]
            self.player = (int(cx), int(cy))
            # aligned: the yellow pixels sit centred in the tile (not mid-step)
            ty, tx = int(y0 + cy * th), int(x0 + cx * tw)
            sub = img[max(0, ty - int(th)):ty + 2 * int(th), max(0, tx - int(tw)):tx + 2 * int(tw)]
            ym = (sub[..., 0] > 180) & (sub[..., 1] > 170) & (sub[..., 2] < 130)
            yy, xx = np.nonzero(ym)
            if len(xx):
                ox = xx.mean() + max(0, tx - int(tw)) - (tx + tw / 2)
                oy = yy.mean() + max(0, ty - int(th)) - (ty + th / 2)
                self.aligned = abs(ox) < tw * 0.18 and abs(oy) < th * 0.18
            else:
                self.aligned = False
        # floor the creatures and the player can stand on, ignoring who stands there now
        self.static = (grid == FLOOR) | (grid == PLAYER) | (grid == ENEMY)
        self.layout_key = hash(self.static.tobytes())
        self.ok = True

    def grid_static_floor(self, n):
        x, y = n
        return 0 <= x < COLS and 0 <= y < ROWS and self.static[y, x]

    def passable(self, x, y, allow_exit=True):
        if not (0 <= x < COLS and 0 <= y < ROWS):
            return False
        t = self.grid[y, x]
        return t in (FLOOR, BATTERY, PLAYER) or (allow_exit and t == EXIT)

    def bfs(self, start, allow_exit, from_enemy=False):
        """Distances and first moves from start over passable tiles (from_enemy: walls only block)."""
        dist = {start: 0}
        first = {start: None}
        q = deque([start])
        while q:
            x, y = q.popleft()
            for k, (dx, dy) in DIRS.items():
                n = (x + dx, y + dy)
                if n in dist:
                    continue
                if from_enemy:
                    if not (0 <= n[0] < COLS and 0 <= n[1] < ROWS) or self.grid[n[1], n[0]] in (WALL, EXIT):
                        continue
                elif not self.passable(*n, allow_exit=allow_exit):
                    continue
                dist[n] = dist[(x, y)] + 1
                first[n] = first[(x, y)] or k
                q.append(n)
        return dist, first


class Policy:
    def __init__(self) -> None:
        self.battery = 50
        self.no_player = 0
        self.no_board = 0
        self.last_pos = None
        self.last_key = None
        self.waiting = 0
        self.enemies_before = None
        self.lost = 0
        self.expect = None
        self._dcache = {}

    def step(self, obs, tools) -> Action:
        img = decode(obs.image)
        board = Board(img)
        if not board.ok:                      # title, transition or end screen without a board
            self.no_board += 1
            if self.no_board % 4 == 1:
                return key("Space")
            return idle()
        self.no_board = 0
        if board.player is None:              # title ("any key") or run over ("R"): try both in turn
            self.no_player += 1
            self.last_key = None
            if self.no_player % 3 == 0:
                self.battery = 50
                self.last_pos = None
                return key("r" if (self.no_player // 3) % 2 == 0 else "Space")
            return idle()
        self.no_player = 0

        # bookkeeping of the last press (battery estimate)
        enemies = int((board.grid == ENEMY).sum())
        if self.last_key is not None:
            self.waiting += 1
            moved_far = abs(board.player[0] - self.last_pos[0]) + abs(board.player[1] - self.last_pos[1]) > 1
            if self.expect is not None:      # a step onto a free tile: wait until we stand on it
                done = board.player == self.expect or moved_far
            else:                            # a bump (creature or wall): the player stays; let the turn play out
                done = self.waiting >= 2
            if done and board.aligned:
                self.last_key = None
                self.lost = 0
            elif self.waiting < 5:
                return idle()
            else:
                self.last_key = None          # the press was lost (or the step was blocked); decide again
                self.lost += 1
                if self.lost >= 4:            # presses do nothing: the run is over (dead sprite)
                    self.lost = 0
                    self.battery = 50
                    self.last_pos = None
                    return key("r")
        if not board.aligned:
            return idle()
        if self.battery <= 0:
            self.battery = 1                  # estimate drifted; the screen says we are alive

        choice = self.plan(board)
        if choice is None:
            return idle()
        k, kind = choice
        if os.environ.get("BLARG_LOG"):
            with open(os.environ["BLARG_LOG"], "a") as f:
                f.write(json.dumps({"t": round(obs.elapsed_s, 2), "pos": board.player, "k": k, "kind": kind,
                                    "bat": self.battery, "en": [[int(x), int(y)] for y, x in np.argwhere(board.grid == ENEMY)],
                                    "ex": [[int(x), int(y)] for y, x in np.argwhere(board.grid == EXIT)]}) + "\n")
        dx, dy = DIRS[k]
        target = (board.player[0] + dx, board.player[1] + dy)
        t = board.grid[target[1], target[0]]
        self.battery -= 1
        if t == ENEMY:
            self.battery = min(50, self.battery + 11)
        elif t == BATTERY:
            self.battery = min(50, self.battery + 6)
        self.last_key, self.last_pos, self.enemies_before = k, board.player, enemies
        self.expect = target if t in (FLOOR, BATTERY, EXIT) else None
        self.waiting = 0
        return key(k)

    def plan(self, board):
        px, py = board.player
        enemies = [(int(x), int(y)) for y, x in np.argwhere(board.grid == ENEMY)]
        # 1) a creature next to us: bump it
        for k, (dx, dy) in DIRS.items():
            if (px + dx, py + dy) in enemies:
                return k, "kill"
        dist, first = board.bfs((px, py), allow_exit=False)
        # 2) low battery: nearest battery (unless a creature is close: it gives more)
        near = sorted((min((dist.get((ex + dx, ey + dy), 999) for dx, dy in DIRS.values())), (ex, ey))
                      for ex, ey in enemies)
        near = [e for d, e in near if d < 999]
        bats = sorted((dist[(int(x), int(y))], first[(int(x), int(y))])
                      for y, x in np.argwhere(board.grid == BATTERY) if (int(x), int(y)) in dist)
        if bats and bats[0][1] and (bats[0][0] <= 2 and self.battery <= 45 or
                                    self.battery <= LOW_BATTERY and (not near or min(abs(near[0][0] - px), abs(near[0][1] - py)) > 4)):
            return bats[0][1], "battery"
        # 3) hunt. Player and creatures each take one step per turn, so the parity of the distance
        #    between them never changes by walking: at an even distance we can never become
        #    adjacent. Bumping a wall is a turn in which only the creature moves, flipping it.
        cands = []
        for e in enemies:
            d = self._dist_from(board, e).get((px, py))
            if d is not None:
                cands.append((d + (1 if d % 2 == 0 else 0), d, e))
        if cands:
            cost, d, e = min(cands)
            if cost <= HUNT_MAX:
                if d % 2 == 0:
                    for k, (dx, dy) in DIRS.items():
                        x, y = px + dx, py + dy
                        if not (0 <= x < COLS and 0 <= y < ROWS) or board.grid[y, x] == WALL:
                            return k, "wait"
                de = self._dist_from(board, e)
                steps = [(de.get((px + dx, py + dy), 999), k) for k, (dx, dy) in DIRS.items()
                         if board.passable(px + dx, py + dy, allow_exit=False)
                         and (px + dx, py + dy) not in enemies]
                if steps and min(steps)[0] < 999:
                    return min(steps)[1], "hunt"
        exit_dist, exit_first = board.bfs((px, py), allow_exit=True)
        exits = [(exit_dist[(int(x), int(y))], exit_first[(int(x), int(y))])
                 for y, x in np.argwhere(board.grid == EXIT) if (int(x), int(y)) in exit_dist]
        if exits and min(exits)[1]:
            return min(exits)[1], "exit"
        for k, (dx, dy) in DIRS.items():
            if board.passable(px + dx, py + dy):
                return k, "wander"
        return None

    # ---------------------------------------------------------------- hunting
    def _dist_from(self, board, e):
        """BFS distances from tile e over floor (no exits), cached per floor layout."""
        key_ = (board.layout_key, e)
        if key_ not in self._dcache:
            if len(self._dcache) > 4000:
                self._dcache.clear()
            d, _ = board.bfs(e, allow_exit=False, from_enemy=True)
            self._dcache[key_] = d
        return self._dcache[key_]

