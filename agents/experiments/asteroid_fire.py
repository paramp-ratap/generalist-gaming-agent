"""Experiment: click Play, then hold fire aimed right of the ship."""
from gga.protocol import Action


class Agent:
    def __init__(self):
        self.n = 0

    def step(self, obs, tools):
        self.n += 1
        if self.n % 10 == 3:            # Play (harmless click while playing: it fires)
            return Action("click", {"x": 800, "y": 625})
        return Action("sequence", {"steps": [{"keys": [], "buttons": ["left"], "x": 1400, "y": 450,
                                              "duration_frames": 4}]})
