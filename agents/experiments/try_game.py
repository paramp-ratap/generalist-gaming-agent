"""Run one games.<name>.Policy as a standalone agent: TRY_GAME=blarglike."""
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
Policy = importlib.import_module("games." + os.environ["TRY_GAME"]).Policy


class Agent:
    def __init__(self):
        self.p = Policy()

    def step(self, obs, tools):
        return self.p.step(obs, tools)
