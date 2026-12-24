"""TRY_GAME policy plus HUD crops (lives and dollars) every 5 s into HUD_DIR, for reading scores by eye."""
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
Policy = importlib.import_module("games." + os.environ["TRY_GAME"]).Policy
from games.common import decode  # noqa: E402

OUT = Path(os.environ["HUD_DIR"])


class Agent:
    def __init__(self):
        self.p = Policy()
        self.game = 0
        self.last = -1.0
        self.next = 5.0
        OUT.mkdir(parents=True, exist_ok=True)

    def step(self, obs, tools):
        t = obs.elapsed_s
        if t < self.last - 1:
            self.game += 1
            self.next = 5.0
        self.last = t
        if t >= self.next:
            self.next += 5.0
            from PIL import Image
            img = decode(obs.image)[0:45, 0:800].astype("uint8")
            Image.fromarray(img).save(OUT / f"g{self.game}_{t:06.1f}.png")
        return self.p.step(obs, tools)
