"""Probe wrapper: runs another agent file and saves what it sees.

Env:
  PROBE_AGENT   path to the agent.py to wrap (default: off_line_agent.py next to this file)
  PROBE_DIR     folder for frames (obs.image every PROBE_EVERY steps) and steps.jsonl
  PROBE_EVERY   default 5 (one frame a second)
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
target = Path(os.environ.get("PROBE_AGENT", HERE / "off_line_agent.py"))
sys.path.insert(0, str(target.parent))
spec = importlib.util.spec_from_file_location("probed_agent", target)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

OUT = Path(os.environ.get("PROBE_DIR", "/tmp/probe"))
EVERY = int(os.environ.get("PROBE_EVERY", "5"))


class Agent:
    def __init__(self) -> None:
        self.inner = mod.Agent()
        self.n = 0
        OUT.mkdir(parents=True, exist_ok=True)

    def step(self, obs, tools):
        action = self.inner.step(obs, tools)
        if self.n % EVERY == 0:
            (OUT / f"f{obs.elapsed_s:07.2f}.jpg").write_bytes(obs.image)
        with open(OUT / "steps.jsonl", "a") as f:
            f.write(json.dumps({"t": obs.elapsed_s, "tool": action.tool, "params": action.params,
                                "last": {k: v for k, v in (obs.last_action or {}).items()
                                         if k in ("tool", "ok", "error")}}, default=str) + "\n")
        self.n += 1
        return action
