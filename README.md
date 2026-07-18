# showdown-vgc-agent

An agent that learns to play VGC (doubles) Pokemon through self-play on
[Pokemon Showdown](https://pokemonshowdown.com/), with an eye toward
eventually porting the trained policy to play Pokemon Champions.

## Approach

- **Environment**: [`poke-env`](https://github.com/hsahovic/poke-env) wraps
  a local or remote Showdown server as a doubles-battle Gymnasium
  environment (`VGCDoublesEnv` in `src/showdown_vgc_agent/envs.py`).
- **Training**: reinforcement learning via self-play. `train.py` starts by
  pitting the agent against poke-env's scripted opponents
  (`RandomPlayer`, `MaxBasePowerPlayer`, `SimpleHeuristicsPlayer`) using
  `sb3-contrib`'s `MaskablePPO`, since legal-move masking matters a lot in
  a game with switch/Tera/target constraints. True self-play (agent vs.
  snapshots of itself) is the natural next step once this loop is solid.
- **Observation**: a minimal hand-rolled embedding of the two active
  pokemon on each side (move power/accuracy, HP fraction, fainted/status).
  It deliberately ignores the bench, field conditions, and item/ability
  inference for now — see `envs.py` for where to extend it.
- **Later**: once the agent is competent on Showdown, the same policy
  (and ideally the same feature embedding, adapted to whatever interface
  Pokemon Champions exposes) can be retargeted there.

## Project layout

```
src/showdown_vgc_agent/
  config.py    battle format + team-loading helpers
  envs.py      VGCDoublesEnv: the doubles Gymnasium environment
  masking.py   adapts poke-env's action-mask observation for MaskablePPO
  train.py     self-play training entrypoint
  play.py      run a trained model against the ladder or a single opponent
teams/         Showdown export-format team files
tests/         unit tests that don't require a live server
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### Running a local Showdown server

Training needs *something* to battle against over websocket. Easiest is a
local server:

```bash
git clone https://github.com/smogon/pokemon-showdown.git
cd pokemon-showdown
npm install
cp config/config-example.js config/config.js
node pokemon-showdown start --no-security
```

This serves at `ws://localhost:8000`, which is what
`LocalhostServerConfiguration` (used throughout this repo) points at.

### Team

`teams/sample_team.txt` is a **placeholder** — it is not guaranteed to be
legal for the current ladder ruleset. Replace it with a real, legal VGC
team (export it from the teambuilder) before training or laddering, and
make sure `BATTLE_FORMAT` in `config.py` (or the `SVA_BATTLE_FORMAT` env
var) matches the regulation that team is legal in. VGC regulations rotate
periodically, so double-check the current one on the ladder/Smogon before
relying on the default.

## Training

```bash
python -m showdown_vgc_agent.train --opponent max_damage --timesteps 100000
```

This saves a model to `models/ppo_vgc.zip`.

## Evaluating / playing

```bash
python -m showdown_vgc_agent.play models/ppo_vgc.zip --battles 5
# or, to queue on the ladder instead of accepting a direct challenge:
python -m showdown_vgc_agent.play models/ppo_vgc.zip --ladder --battles 10
```

## Tests

```bash
pytest
```

## Roadmap

- [x] Doubles Gymnasium env + action masking wired up end to end
- [ ] Train against scripted opponents until consistently beating them
- [ ] Richer observation: full bench, field/weather/terrain, Tera state
- [ ] True self-play (train against snapshots of the agent itself)
- [ ] Evaluate against human-level ladder play
- [ ] Port the trained policy to Pokemon Champions
