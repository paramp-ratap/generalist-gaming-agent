"""Build the Kaggle submission notebook from agents/ (agent.py, off_line_agent.py, games/*.py).

Run again after changing the agent:  python3 kaggle_notebook/build_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENTS = HERE.parent / "agents"
# (path under /kaggle/working, source) in import order; agent.py is the entry point the server loads
FILES = [(name, (AGENTS / name).read_text()) for name in
         ["agent.py", "off_line_agent.py", "games/__init__.py", "games/common.py",
          "games/asteroid_capitalist.py", "games/blarglike.py", "games/cavebots.py"]]
SLUG = "gga-off-line-planner"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


cells = [
    md("""
# GGA: sample-game agents

One agent for every game; it reads the screen and picks a policy by the game's name (or its brief):

- **Off Line**: predicts the falling squares about 1.2 s ahead and steers to stay on the green line, restarting after every crash.
- **Asteroid Capitalist**: clicks Play and holds fire; it leads its shots (a hovering boss's up-and-down sweep is fitted and
  predicted) and steers with a short look-ahead that simulates the ship's drift against where enemies and aimed shots will be.
- **Blarglike**: reads the dungeon grid, hunts the creatures (they give battery and nutrients), then takes the stairs.
- **Cavebots**: clicks PLAY and keeps its hands off the battle; after a defeat it clicks OK and PLAY again.
- Every other game gets the starter template's behaviour (Space, Enter, a centre click, then hold the right arrow).

| Step | What it does |
|---|---|
| 1. Setup | Finds the competition dataset and puts the harness on the import path. |
| 2. The agent | Writes `/kaggle/working/agent.py` and the modules it imports. |
| 3. Play (optional) | Plays Off Line here for a short while. Off by default; never runs in the competition rerun. |
| 4. Submit | Starts the inference server. In your own run it writes a placeholder `submission.parquet`. |

To submit: **Save Version → Save & Run All**, wait for it to finish, then **Submit to Competition** from the version viewer.
The score appears about 6 hours later.
"""),
    md("## 1. Setup"),
    code("""
import os, sys
from pathlib import Path

candidates = [Path('/kaggle/input/generalist-gaming-agent'),
              Path('/kaggle/input/competitions/generalist-gaming-agent')]
harness = next((p for p in candidates if (p / 'gga' / 'protocol.py').is_file()), None)
if harness is None:  # fall back to a search; only the competition dataset is attached, so it is quick
    harness = next(Path('/kaggle/input').rglob('gga/protocol.py')).parents[1]
sys.path.insert(0, str(harness))
os.environ['GGA_ROOT'] = str(harness)
print('GGA harness:', harness)
"""),
    md("## 2. The agent\n\nThe same files as `agents/` in the local project. `agent.py` is the entry point."),
    code("os.makedirs('/kaggle/working/games', exist_ok=True)"),
    *[code(f"%%writefile /kaggle/working/{name}\n" + src) for name, src in FILES],
    md("""
## 3. Play (optional)

Set `PLAY_DEMO = True` to watch the agent play Off Line in this notebook (installs Chromium from the dataset's `kit/`,
about a minute). It saves a recording to the output files. Leave it `False` when you save a version to submit:
it never runs in the competition rerun either way.
"""),
    code("""
PLAY_DEMO = False
DEMO_MINUTES = 2

if PLAY_DEMO and not os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    import subprocess
    kit = harness / 'kit'
    subprocess.run(f'cp -r {kit}/browsers /tmp && chmod -R +x /tmp/browsers'
                   f' && dpkg -i {kit}/debs/*.deb > /dev/null 2>&1', shell=True)
    subprocess.run(f'pip install -q --no-index --find-links {kit}/wheels playwright', shell=True, check=True)
    subprocess.Popen(['Xvfb', ':99', '-screen', '0', '1920x1080x24'],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.environ.update(DISPLAY=':99', PLAYWRIGHT_BROWSERS_PATH='/tmp/browsers', GGA_HEADLESS='1',
                      OFFLINE_AGENT_LOG='/kaggle/working/off_line_log.jsonl')
    result = subprocess.run([sys.executable, '-m', 'gga.game', '--game', 'off_line',
                             '--agent', '/kaggle/working/agent.py', '--minutes', str(DEMO_MINUTES),
                             '--video-dir', '/kaggle/working'],
                            cwd=harness, capture_output=True, text=True)
    print(result.stdout[-2000:] or result.stderr[-2000:])
    import json
    for line in open('/kaggle/working/off_line_log.jsonl'):
        rec = json.loads(line)
        if 'attempt' in rec:
            print(f"attempt {rec['attempt']}: {rec['end'] - rec['start']:.1f} s, estimated score {rec['est_score']}")
else:
    print('Demo skipped.')
"""),
    md("""
## 4. Submit

Starts the competition's inference server with the agent from step 2. In the competition rerun it plays all 32
games; in your own run it writes a placeholder `submission.parquet` so the version can be submitted.
"""),
    code("""
from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer

server = GGAInferenceServer()
server.run()
"""),
]

nb = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
(HERE / f"{SLUG}.ipynb").write_text(json.dumps(nb, indent=1))

meta = {
    "id": f"parampratap/{SLUG}",
    "title": "GGA Off Line Planner",
    "code_file": f"{SLUG}.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "kernel_sources": [],
    "competition_sources": ["generalist-gaming-agent"],
    "model_sources": [],
}
(HERE / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote", HERE / f"{SLUG}.ipynb", "and kernel-metadata.json")
