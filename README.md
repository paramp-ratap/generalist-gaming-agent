# Generalist Gaming Agent

An agent for the Kaggle [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent)
competition. It reads only the screen and plays each game through the competition's harness.

## What it does

`agents/agent.py` is the entry point. It identifies the game from `game_id`, or from the start of its
description when the name is withheld, and hands each turn to that game's policy:

| Game | Policy |
|---|---|
| Off Line | `agents/off_line_agent.py`: vision-based steering along the green line, restarting after each crash |
| Asteroid Capitalist | `agents/games/asteroid_capitalist.py`: short look-ahead planner that simulates the ship's drift against predicted enemies and aimed shots; leads its own shots and fits a hovering boss's sweep |
| Blarglike | `agents/games/blarglike.py`: reads the grid, hunts creatures by step parity, picks up batteries, takes the stairs |
| Cavebots | `agents/games/cavebots.py`: clicks through Play and the Defeat panel to keep battles going |
| Any other game | the starter's fallback |

## Layout

- `agents/`: the agent and per-game policies; `agents/experiments/` holds local test wrappers
- `kaggle_notebook/build_notebook.py`: writes the submission notebook (`%%writefile` cells for every agent file)
- `kaggle_notebook/test_notebook.py`: runs that notebook end to end through the competition's inference server locally

## Running locally

Download the competition data into `data/generalist-gaming-agent`, then:

```bash
cd data/generalist-gaming-agent
GGA_HEADLESS=1 python -m gga.game --game asteroid_capitalist --agent ../../agents/agent.py --minutes 3
```

Rebuild the notebook after changing an agent file:

```bash
python kaggle_notebook/build_notebook.py
```

The competition data, rules text and the starter notebook are not included; get them from Kaggle.
