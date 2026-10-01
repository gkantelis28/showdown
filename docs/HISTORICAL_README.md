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
  vec_env.py       spawn-safe env factory for parallel (multi-process) training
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

Showdown is a **single-threaded Node process and it is the throughput
ceiling for training**: it saturates one core at roughly 147 steps/s no
matter how many envs are pointed at it. Past ~8 parallel envs the only
thing that buys more speed is another server, so start a few on
consecutive ports and hand them all to `--server-ports`:

```bash
node pokemon-showdown start --no-security 8001
node pokemon-showdown start --no-security 8002
```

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
(`--save-path`), including on a crash or Ctrl-C.

### Throughput

`--n-envs` (default 8) runs that many battles in parallel, each in its
own process. Battles are websocket-latency-bound, not compute-bound, so
this is most of the difference between a 6-hour experiment and a
2-hour one. Measured on a 12-core box:

| envs | servers | steps/s |
|---|---|---|
| 1 | 1 | 63 |
| 8 | 1 | 136 |
| 16 | 1 | 146 |
| 24 | 1 | 147 |
| 16 | 2 | 176 |
| 18 | 3 | 199 |

Note where it flattens: one Showdown server tops out near 147 steps/s
(see above), so scaling past that means `--server-ports 8000,8001,8002`
with a Node process behind each. Beyond ~18 envs the box itself runs out
of cores.

`--n-steps` is the rollout length *per env*, and defaults to
`2048 // n_envs` so that the total rollout stays 2048 steps whatever
`--n-envs` is. That is deliberate: leaving it at SB3's per-env default
would give 8 envs 8x fewer gradient updates for the same timestep
budget, and no run would be comparable to the ones before it.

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
# Benchmark: 1000 battles vs the mega-enabled heuristic playing pool teams
python -m showdown_vgc_agent.play models/ppo_vgc.zip --vs heuristic --battles 1000

# Accept a direct challenge (challenge it from the browser at localhost:8000)
python -m showdown_vgc_agent.play models/ppo_vgc.zip --battles 5

# Queue on the local ladder
python -m showdown_vgc_agent.play models/ppo_vgc.zip --ladder --battles 10
```

`--vs` is the yardstick to compare models across training phases, since
training-time win rates aren't comparable between opponents (and are
pinned near 50% under self-play). It prints a 95% Wilson interval
alongside the win rate, because the differences worth detecting here are
about 5 points wide and n=100 carries a ±10% interval.

**Use n=1000.** It runs in about six minutes (~3 battles/s), so the
reason to keep n small never really existed; three inconclusive 6-hour
experiments were decided at n=400, where the interval is ±5% and nothing
separates. `--seed` (default 0) fixes the sequence of pool teams the
opponent draws, so two models meet the same matchups instead of two
independent draws. Only the teams are paired — Showdown's own RNG
(damage rolls, crits, speed ties) is server-side and still unseeded.

`--concurrency` (default 8) runs battles simultaneously, though it only
buys ~1.2x: poke-env handles every battle on one event loop thread, so
the per-step Python work serializes regardless. To really parallelize,
start a second server and run two benchmarks at once with
`--server-port`.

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
- [x] Parallel envs + multi-server sharding — 63 → 199 steps/s
- [x] Benchmark with enough power to decide anything: n=1000 in ~6 min,
      seeded opponent teams, Wilson intervals
- [x] Retrain on obs-v4 and reach the 64% bar — `ppo_obs4_lr3e4`,
      64.2% at n=1000. The blocker was run length, not the observation
- [ ] Train past 2.5M and past the heuristic — it is close to converged
      against this opponent, so the next bar needs a stronger one
- [ ] Learned team preview (built on the `teampreview` branch; needs a
      2.5M-step A/B against this baseline to be judged)
- [ ] Train the agent on pool teams too, not just one fixed team
- [ ] True self-play (train against snapshots of the agent itself)
- [ ] Evaluate against human-level ladder play
- [ ] Port the trained policy to Pokemon Champions

### Benchmark history

Deterministic, vs the mega-enabled heuristic playing random pool teams:

| Model | Observation | Net | Steps | Win rate | 95% CI |
|---|---|---|---|---|---|
| `ppo_vgc_v2` | v2 | 64,64 | 1M | 64% (n=100) | 54.2-72.7% |
| `ppo_vgc_v3` | v2 | 64,64 | +1M self-play | 64% (n=100) | 54.2-72.7% |
| `ppo_obs3` | v3 (359) | 64,64 | 1M | 47.2% (n=400) | 42.4-52.1% |
| `ppo_obs3_big` | v3 (359) | 256,256 | 1.5M | 49.8% (n=400) | 44.9-54.6% |
| `ppo_obs4` (lr 3e-4, 10 epochs) | v4 (654) | 512,256 | 1.5M | 54.3% (n=1000) | 51.2-57.4% |
| `ppo_obs4_kl` (lr 1e-4) | v4 (654) | 512,256 | 1.5M | 50.3% (n=1000) | 47.2-53.4% |
| `ppo_obs4_lr2e4` | v4 (654) | 512,256 | 2.5M | 58.4% (n=1000) | 55.3-61.4% |
| **`ppo_obs4_lr3e4`** | v4 (654) | 512,256 | 2.5M | **64.2% (n=1000)** | **61.2-67.1%** |

`ppo_obs4_lr3e4` is the best model the project has produced, by a margin
that is finally not arguable: +9.9 points over the previous best
(p=0.000007) and +5.8 over its own sweep partner at lr 2e-4 (p=0.0078).
It reaches obs-v2's long-standing 64% bar — and unlike that bar, which
was set at n=100 with a ±10% interval, this one is ±3%.

**The runs were too short.** That, not the observation, is what the whole
obs-v3/v4 saga was measuring. Benchmarking the lr 3e-4 checkpoints at
n=1000 each:

| steps | 500k | 1M | 1.5M | 2M | 2.5M |
|---|---|---|---|---|---|
| win rate | 50.9% | 57.5% | 58.3% | 62.8% | **64.2%** |

Every previous experiment stopped at 1.5M — right at the flat spot before
the climb. 1.5M→2M is a real gain (p=0.040); 2M→2.5M is not
(p=0.516), so 2.5M is near enough to converged, but 1.5M was nowhere
near it. Note also that this config scores 58.3% at 1.5M against the old
config's 54.3% at the same step count: dropping `n_epochs` 10→4 is worth
a few points at most, and the rest of the gain is simply training longer.

The obs-v4 rows are measured at n=1000 with a
seeded opponent-team sequence. They settle one thing: `ppo_obs4_kl` — the
run whose trust region was "fixed" to lr 1e-4 — is **statistically
indistinguishable from a coin flip** against the heuristic, while
`ppo_obs4` is genuinely above 50%. The 4-point gap between them is still
only p≈0.07, but the direction is now consistent across n=400 and
n=1000: lowering the learning rate to tame `approx_kl` left the policy
under-trained (its win-rate curve was still climbing at 1.5M steps).

Nothing yet touches obs-v2's 64%, though that bar was itself set at n=100
(±10%) and may never have been 64%. obs-v2's source no longer exists — it
was never committed and obs-v3 overwrote it — so `ppo_vgc_v2.zip` can no
longer be re-benchmarked. Commit before each observation revision.
