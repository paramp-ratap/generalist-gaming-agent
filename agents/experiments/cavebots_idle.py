"""Experiment: click PLAY (and OK after a battle), otherwise do nothing; pointer parked mid-screen."""
from gga.protocol import Action


class Agent:
    def __init__(self):
        self.n = 0

    def step(self, obs, tools):
        self.n += 1
        if self.n in (3, 8):            # PLAY on the main menu
            return Action("click", {"x": 800, "y": 335})
        if self.n % 25 == 0:            # park the pointer in the middle (edges scroll the camera)
            return Action("move", {"x": 800, "y": 450})
        return Action("skip", {})
