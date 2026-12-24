"""Test the notebook end to end locally, through the competition's inference server code.

Usage: python test_notebook.py <notebook.ipynb> <dataset root> <work dir> <minutes> [game_id]
PUBLISHED=0 withholds the game's name, as the gateway does for unpublished games.
"""
import json
import os
import sys
import time
from pathlib import Path

nb_path, root, work, minutes = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4])
game_id = sys.argv[5] if len(sys.argv) > 5 else "off_line"
work.mkdir(parents=True, exist_ok=True)

# 1. the agent exactly as the notebook's %%writefile cells write it
nb = json.loads(nb_path.read_text())
for c in nb["cells"]:
    text = "".join(c["source"])
    if c["cell_type"] == "code" and text.startswith("%%writefile /kaggle/working/"):
        head, body = text.split("\n", 1)
        dest = work / head[len("%%writefile /kaggle/working/"):].strip()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body + ("\n" if not body.endswith("\n") else ""))
        print("from notebook:", dest.relative_to(work), len(body), "chars")

# 2. the notebook's setup cell, pointed at the local dataset
sys.path.insert(0, str(root))
os.environ["GGA_ROOT"] = str(root)
os.environ["GGA_HEADLESS"] = "1"

import kaggle_evaluation.gga.gga_inference_server as srv   # noqa: E402
srv.DEFAULT_SUBMISSION_DIR = work                           # /kaggle/working stands in here
server = srv.GGAInferenceServer()                           # loads agent.py like the real run

# 3. the placeholder submission that makes a version submittable
server.run_local_gateway()
print("placeholder parquet:", (work / "submission.parquet").exists())

# 4. play off_line the way the gateway does: serialize -> predict -> parse -> handle_tool
from kaggle_evaluation.gga_gateway import _parse_action, _serialize_observation, _serialize_tools  # noqa: E402
from gga.game import Game  # noqa: E402

game = Game(game_id)
game.initialize({"minutes": minutes})
tools = _serialize_tools(game.tools())
steps = skips = refused = errors = 0
worst = 0.0
ms = []
while not game.is_terminal():
    try:
        obs = game.get_observation()
    except RuntimeError:
        if game.is_terminal():
            break
        raise
    if game.is_terminal():
        break
    req = {"observation": _serialize_observation(obs, game_id=game_id, published=os.environ.get("PUBLISHED", "1") == "1"), "tools": tools}
    t0 = time.perf_counter()
    reply = srv.predict(req)
    worst = max(worst, time.perf_counter() - t0)
    meta = reply.get("meta") or {}
    if meta.get("error"):
        errors += 1
        if errors <= 5:
            print("agent error:", meta["error"])
    if "ms" in meta:
        ms.append(meta["ms"])
    name, params = _parse_action(reply)
    skips += name == "skip"
    res = game.handle_tool(name, params)
    refused += not res.get("ok", False)
    steps += 1
game.stop()
ms.sort()
print(json.dumps({"game": game_id, "steps": steps, "skips": skips, "refused": refused, "errors": errors,
                  "slowest_step_ms": round(worst * 1000, 1),
                  "agent_ms_p50": ms[len(ms) // 2] if ms else None, "agent_ms_max": ms[-1] if ms else None}))
