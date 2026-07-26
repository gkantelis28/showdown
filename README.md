# showdown-vgc-agent

An agent that learns to play VGC (doubles) Pokemon through self-play on
[Pokemon Showdown](https://pokemonshowdown.com/), with an eye toward
eventually porting the trained policy to play Pokemon Champions.

## Approach

- **Format**: `gen9championsvgc2026regmb` — "[Gen 9 Champions] VGC 2026
  Reg M-B". This is the Champions ruleset: Mega Evolution is on,
  Terastallization is off, and "EVs" are Champions Stat Points (max 32
  per stat, 66 total, added directly to stats; IVs forced to 31). Teams
  that look under-invested by normal VGC standards are correct here.
- **Environment**: [`poke-env`](https://github.com/hsahovic/poke-env) wraps
  a local or remote Showdown server as a doubles-battle Gymnasium
  environment (`VGCDoublesEnv` in `src/showdown_vgc_agent/envs.py`).
- **Training**: reinforcement learning via self-play. `train.py` starts by
  pitting the agent against poke-env's scripted opponents
  (`RandomPlayer`, `MaxBasePowerPlayer`, `SimpleHeuristicsPlayer`) using
  `sb3-contrib`'s `MaskablePPO`, since legal-move masking matters a lot in
  a game with switch/mega/target constraints. By default the opponent
  plays a different randomly-drawn team every battle from a pool of ~550
  validated Reg M-B teams (`teams/pool/`), so the agent doesn't overfit
  to one matchup. True self-play (agent vs. snapshots of itself) is the
  natural next step once this loop is solid.
- **Observation** (v4, 654 dims): both teams' full rosters (active *and*
  bench) — per mon: active/revealed/fainted flags, HP, status, five
  stats, defensive type profile — plus **per-move tactical detail for all
  four active mons**, including the opponent's *revealed* moves: base
  power, accuracy, category, priority, spread/hits-ally, protect flag, PP
  and type effectiveness against each target. Stat boosts, consecutive-
  protect counters, weather, terrain, Trick Room, and both sides' screens
  are encoded, and every mon's item/ability plus every active's moves get
  **learned embeddings** over the format's legal vocabulary
  (`data/reg_mb_vocab.json`: 572 items / 316 abilities / 954 moves).
  Closed team sheets are respected: opponent items, abilities and moves
  enter the observation only once revealed (index 0 = not yet revealed).
  See `envs.py` for the exact layout and `features.py` for the extractor.

  *Why v4:* v3 encoded a move as base power + accuracy + effectiveness
  only, so every 0-power status move was the **identical vector** —
  Protect, Helping Hand, Wide Guard, Baneful Bunker, Parting Shot, Trick
  Room, Tailwind and Follow Me were indistinguishable — and boosts,
  protect state and the opponent's moves were absent entirely. v3
  benchmarked 49.8% against the mega-heuristic versus v2's 64%.
  `tests/test_env.py::test_status_moves_are_distinguishable` guards the
  regression.
- **Later**: once the agent is competent on Showdown, the same policy
  (and ideally the same feature embedding, adapted to whatever interface
  Pokemon Champions exposes) can be retargeted there.

## Project layout

```
src/showdown_vgc_agent/
  config.py        battle format + team-loading helpers
  envs.py          VGCDoublesEnv: the doubles Gymnasium environment
  masking.py       adapts poke-env's action-mask observation for MaskablePPO
  team_pool.py     samples validated opponent teams from teams/pool/
  ingest_teams.py  downloads + validates teams from the VGCPastes spreadsheet
  vocab.py         legal item/ability vocab + type helpers for the observation
  features.py      SB3 feature extractor: item/ability embedding tables
  players.py       scripted opponents (mega-enabled) + policy-driven player
  data/            reg_mb_vocab.json (generated legal item/ability lists)
  train.py         training entrypoint (checkpoints, TensorBoard, win rate)
  play.py          run a trained model against the ladder or a single opponent
teams/             Showdown export-format team files
teams/pool/        ingested opponent-team pool + manifest.csv (validation results)
tests/             unit tests that don't require a live server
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

### Teams

`teams/sample_team.txt` is a validated Reg M-B team the agent plays.
Swap in any team file under `teams/` via `--team`; validate against the
local Showdown checkout first:

```bash
node ./pokemon-showdown validate-team gen9championsvgc2026regmb < team.txt
```

The opponent-team pool under `teams/pool/` is built from the VGCPastes
spreadsheet (`RegMBTeams/VGCPastes Repository.xlsx`):

```bash
python -m showdown_vgc_agent.ingest_teams
```

This downloads every pokepaste link, validates each team, and writes
`teams/pool/manifest.csv`. It's idempotent — re-run it after updating
the spreadsheet and only new pastes are fetched. Regulations rotate
periodically; when that happens, update `BATTLE_FORMAT` in `config.py`
(or set `SVA_BATTLE_FORMAT`) and re-validate.

## Training

```bash
python -m showdown_vgc_agent.train --opponent max_damage --timesteps 100000
```

The opponent draws a random pool team each battle (`--opponent-team
pool`, the default); pass a team file name instead to fight a fixed
team. Checkpoints land in `models/checkpoints/` every 20k steps
(`--checkpoint-freq`), and `--load models/ppo_vgc.zip` resumes a
previous run. The final model saves to `models/ppo_vgc.zip`
(`--save-path`).

Scripted opponents (`max_damage`, `heuristic`) mega evolve
stochastically (60%/turn when legal) so timing varies. Once the win
rate plateaus against them, switch to self-play:

```bash
python -m showdown_vgc_agent.train --opponent self --load models/ppo_vgc.zip \
    --timesteps 1000000 --save-path models/ppo_vgc_sp
```

Self-play pits the learner against frozen snapshots of its own policy
(a rolling pool of the last 10 rollouts, re-sampled each rollout, with
sampled rather than argmax actions). The training win rate stays well
above 50% because the matchup is asymmetric (the learner plays its own
tuned team, snapshots play random pool teams) - so track real progress
with the benchmark below, not the training win rate.

Win rate and PPO diagnostics are logged to TensorBoard:

```bash
tensorboard --logdir runs
```

## Evaluating / playing

```bash
# Benchmark: 100 battles vs the mega-enabled heuristic playing pool teams
python -m showdown_vgc_agent.play models/ppo_vgc.zip --vs heuristic --battles 100

# Accept a direct challenge (challenge it from the browser at localhost:8000)
python -m showdown_vgc_agent.play models/ppo_vgc.zip --battles 5

# Queue on the local ladder
python -m showdown_vgc_agent.play models/ppo_vgc.zip --ladder --battles 10
```

`--vs` is the yardstick to compare models across training phases, since
training-time win rates aren't comparable between opponents (and are
pinned near 50% under self-play).

## Tests

```bash
pytest
```

## Roadmap

- [x] Doubles Gymnasium env + action masking wired up end to end
- [x] Opponent-team pool: 550+ validated Reg M-B teams, random per battle
- [x] Observation v2: type effectiveness, speed, status, weather/Trick
      Room/Tailwind, mega availability, fainted counts
- [x] Observation v3: bench, item/ability embeddings — **regressed to
      49.8% vs the mega-heuristic (v2 scored 64%)**
- [x] Observation v4: move-identity embeddings, opponent revealed moves,
      boosts, protect counters, terrain/screens, stats; normalized
      continuous head
- [ ] Retrain on obs-v4 and beat the 64% bar (n≥400 benchmark)
- [ ] Parallel envs — 66 fps on a single env is the iteration bottleneck
- [ ] Learned team preview (leads are random for now — poke-env's VGC
      teampreview masks are buggy, see the note in train.py)
- [ ] Train the agent on pool teams too, not just one fixed team
- [ ] True self-play (train against snapshots of the agent itself)
- [ ] Evaluate against human-level ladder play
- [ ] Port the trained policy to Pokemon Champions

### Benchmark history

Deterministic, vs the mega-enabled heuristic playing random pool teams:

| Model | Observation | Net | Steps | Win rate |
|---|---|---|---|---|
| `ppo_vgc_v2` | v2 | 64,64 | 1M | 64% (n=100) |
| `ppo_vgc_v3` | v2 | 64,64 | +1M self-play | 64% (n=100) |
| `ppo_obs3` | v3 (359) | 64,64 | 1M | 47.2% (n=400) |
| `ppo_obs3_big` | v3 (359) | 256,256 | 1.5M | 49.8% (n=400) |

n=100 carries a ±10% confidence interval, so use n≥400 for any real
comparison. Note that obs-v2's source no longer exists — it was never
committed and obs-v3 overwrote it — so `ppo_vgc_v2.zip` can no longer be
re-benchmarked. Commit before each observation revision.
