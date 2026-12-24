"""GGA agent: one policy per published sample game, the starter's behaviour for anything else.

Files (all in the submission directory, which the server puts on sys.path):
  agent.py               this dispatcher
  off_line_agent.py      Off Line planner (and the starter-style fallback)
  games/                 asteroid_capitalist, blarglike, cavebots policies
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gga.protocol import Action, Observation, ToolSpec  # noqa: E402

from off_line_agent import Agent as OffLineAgent, _Fallback  # noqa: E402
from games import asteroid_capitalist, blarglike, cavebots  # noqa: E402

POLICIES = {
    "asteroid_capitalist": asteroid_capitalist.Policy,
    "blarglike": blarglike.Policy,
    "cavebots": cavebots.Policy,
}
# each game's brief, in case the name is withheld
BRIEFS = {
    "off_line": "Stay on the green line",
    "asteroid_capitalist": "Fly home through a lawless solar system",
    "blarglike": "Traverse a turn-based dungeon",
    "cavebots": "Dig out from your Core's tunnel",
}


def _which(info) -> str | None:
    gid = info.get("game_id")
    if gid in BRIEFS:
        return gid
    desc = str(info.get("description") or "")
    for g, brief in BRIEFS.items():
        if desc.startswith(brief):
            return g
    return None


class Agent:
    def __init__(self) -> None:
        self.off_line = OffLineAgent()
        self.fallback = _Fallback()
        self.policy = None
        self.game = None
        self.last_elapsed = float("inf")

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        info = obs.info or {}
        game = _which(info)
        if game == "off_line" or game is None:
            self.last_elapsed = obs.elapsed_s
            return self.off_line.step(obs, tools) if game else self.fallback.step(obs, tools)
        new_game = obs.elapsed_s < self.last_elapsed or game != self.game
        self.last_elapsed = obs.elapsed_s
        if new_game or self.policy is None:
            self.game, self.policy = game, POLICIES[game]()
        t0 = time.perf_counter()
        try:
            action = self.policy.step(obs, tools)
        except Exception as e:                       # a vision bug must not end the episode
            action = Action("sequence", {"steps": [{"keys": [], "duration_frames": 0}]})
            action.meta = {"error": repr(e)[:200]}
        meta = dict(action.meta or {})
        meta["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        action.meta = meta
        return action
