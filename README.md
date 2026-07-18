# showdown-vgc-agent

An agent that learns to play VGC (doubles) Pokemon through self-play on
[Pokemon Showdown](https://pokemonshowdown.com/), targeting the current
**VGC 2026 Regulation M-B (Pokemon Champions)** format
(`gen9championsvgc2026regmb`), with the goal of eventually running the
trained policy in Pokemon Champions itself.

## Approach

- **Environment**: [`poke-env`](https://github.com/hsahovic/poke-env) wraps
  a local Showdown server as a doubles Gymnasium environment
  (`VGCDoublesEnv` in `src/showdown_vgc_agent/envs.py`).
- **Training**: `sb3-contrib` `MaskablePPO` (legal-move masking matters a
  lot in a game with switch/Tera/Mega/target constraints). Curriculum:
  scripted opponents (`random`, `max_damage`, `heuristic`) to bootstrap,
  then self-play against frozen snapshots (`--opponent snapshot`).
- **Teampreview**: the policy itself picks the bring-4 — poke-env
  surfaces teampreview as two extra env steps (two picks each), and
  `TrainedAgentPlayer` mirrors the same logic at inference time.
- **Observation** (327 features): both full teams (opponent limited to
  revealed info), HP/status/boosts per mon, per-move base power, accuracy,
  PP, and type effectiveness against both opposing actives,
  weather/terrain/screens/Tailwind/Trick Room, Tera and Mega availability.
  Not yet encoded: items, abilities, revealed opponent moves, Tera types.

### Known limitation: joint action constraints

MaskablePPO masks each active slot independently, so it can still emit
jointly-illegal pairs (both slots Terastallizing the same turn, or both
switching into the same mon). The env runs with `strict=False`, so these
fall back to a random legal move with a logged warning instead of
crashing. Fixing this properly means an autoregressive action head
(pick slot 1's action, then mask slot 2 conditioned on it).

### poke-env 0.15 teampreview workarounds

Current Showdown servers mark the two lead slots as `active` in the
teampreview request, which makes poke-env 0.15's `valid_orders` reject
previewing slots 1-2, and its random fallback can emit a duplicate
`/team` order that the server silently drops — deadlocking training.
`VGCDoublesEnv.action_to_order` therefore converts teampreview actions
itself (with deterministic dedup). See the regression tests in
`tests/test_env.py`. Reg M-B also uses Open Team Sheets; all entry points
pass `accept_open_team_sheet=True` so the opponent's full team is visible
to the observation from turn 1.

## Project layout

```
src/showdown_vgc_agent/
  config.py    battle format + team-loading helpers
  envs.py      VGCDoublesEnv + the observation embedding
  masking.py   adapts poke-env's action-mask observation for MaskablePPO
  agent.py     TrainedAgentPlayer: a Player driven by a saved policy
  train.py     training entrypoint (scripted opponents or self-play)
  evaluate.py  win-rate evaluation of a saved model
  play.py      ladder / challenge play with a saved model
teams/         Showdown export-format team files
tests/         unit tests that don't require a live server
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### Running a local Showdown server

Training needs a local server. **Use a current checkout from GitHub** — the
`pokemon-showdown` npm package is stale (published Feb 2025) and does not
include the Champions VGC 2026 formats:

```bash
git clone https://github.com/smogon/pokemon-showdown.git
cd pokemon-showdown
npm install
cp config/config-example.js config/config.js
node pokemon-showdown start --no-security
```

This serves at `ws://localhost:8000`, which is what
`LocalhostServerConfiguration` (used throughout this repo) points at.

Sanity-check that the format exists and the team is legal:

```bash
./pokemon-showdown validate-team gen9championsvgc2026regmb < packed-team.txt
```

## Teams and formats

- `teams/regmb_team.txt` — the real Reg M-B team (Champions EV system,
  Mega Charizard Y). Default for all scripts.
- `teams/sample_team.txt` — a Reg G (`gen9vgc2025regg`) team kept for
  smoke-testing against older simulators.
- Format defaults to `gen9championsvgc2026regmb` in `config.py`; override
  per-run with the `SVA_BATTLE_FORMAT` / `SVA_TEAM` env vars. Regulations
  rotate every couple of months — keep the format id and team in sync.

## Training

```bash
# Bootstrap against a scripted opponent:
python -m showdown_vgc_agent.train --opponent max_damage --timesteps 200000

# Continue with self-play against the frozen result:
python -m showdown_vgc_agent.train --opponent snapshot \
    --snapshot-path models/ppo_vgc.zip --resume-from models/ppo_vgc.zip \
    --timesteps 500000 --save-path models/ppo_vgc_sp1
```

Checkpoints are written to `models/checkpoints/` every `--checkpoint-freq`
steps (default 20k). Pass `--tensorboard-log runs/` for TensorBoard curves
(requires `pip install tensorboard`).

## Evaluating / playing

```bash
python -m showdown_vgc_agent.evaluate models/ppo_vgc.zip --opponent heuristic --battles 50
python -m showdown_vgc_agent.play models/ppo_vgc.zip --battles 5
```

Note on the official ladder: Showdown requires prior authorization for
bots on the public ladder — train and evaluate locally, or use
challenge-only play against your own account.

## Tests

```bash
pytest
```

## Roadmap

- [x] Doubles Gymnasium env + action masking, smoke-tested end to end
- [x] Policy-controlled teampreview (bring-4)
- [x] Rich observation (teams, moves, effectiveness, field state)
- [x] Self-play against frozen snapshots; checkpointing; resume
- [x] Reg M-B team validated and training smoke-tested on a current
      Showdown checkout (Mega Charizard Y, Champions EVs, OTS all working)
- [ ] Long training runs; tune reward weights against learning curves
- [ ] Autoregressive action head for joint slot constraints
- [ ] Encode items/abilities/revealed opponent moves/Tera types
- [ ] Snapshot *pool* self-play league (not just latest snapshot)
- [ ] Port the trained policy to Pokemon Champions
