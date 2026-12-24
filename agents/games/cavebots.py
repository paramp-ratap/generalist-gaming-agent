"""Cavebots: real-time strategy (Ebitengine). Score = whole seconds the Core survives in the best battle.

Minimal policy: click PLAY, then keep hands off (any stray click in battle digs or moves the Core;
a pointer resting at a window edge scrolls the camera). After a defeat click OK, then PLAY again;
only the best battle counts, so another battle can only help.

Screens (1600x900): menu and defeat screens are mostly black; the battle is not. The menu has a
black gap between PLAY and SETTINGS at y~400, where the defeat screen has its stats panel.
"""
from __future__ import annotations

from gga.protocol import Action

from .common import click, decode, idle, key

PLAY = (800, 335)
OK = (800, 593)


class Policy:
    def __init__(self) -> None:
        self.dark_steps = 0

    def step(self, obs, tools) -> Action:
        img = decode(obs.image)
        h, w, _ = img.shape
        sx, sy = w / 1600.0, h / 900.0
        dark = (img.max(-1) < 30).mean()
        if dark < 0.6:                                   # battle: hands off
            self.dark_steps = 0
            return idle()
        self.dark_steps += 1
        if self.dark_steps % 3 != 1:                     # give each click time to take effect
            return idle()
        if self.dark_steps > 30 and self.dark_steps % 12 == 1:
            return key("Escape")                         # stuck on settings or credits
        band = img[int(395 * sy):int(405 * sy), int(600 * sx):int(1000 * sx)]
        if band.mean() > 20:                             # defeat or victory panel
            return click(OK[0] * sx, OK[1] * sy)
        return click(PLAY[0] * sx, PLAY[1] * sy)
