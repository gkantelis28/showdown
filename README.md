# Showdown VGC learning agent

A Pokémon Champions **Regulation M-D** doubles policy that learns team selection
and battle decisions across many teams. High-level strength is the research
target, not an established result of this repository.

See [the audit and training plan](docs/TRAINING_PLAN.md). The previous README
and historical M-B benchmark claims are preserved in
[HISTORICAL_README.md](docs/HISTORICAL_README.md).

## Status: ported to M-D (December 22)

The M-C league champion, carried into M-D without further training, on held-out
teams (1,000 games each, deterministic, seed 909):

| Opponent | Win rate | 95% interval |
| --- | ---: | ---: |
| DamagePlayer | 39.5% | 36.5-42.6% |
| Heuristic | 51.0% | 47.9-54.1% |
| Max-damage | 67.6% | 64.6-70.4% |

These are the baseline for M-D fine-tuning. The team pool changed, so they are
not comparable with M-C numbers.

Four 500,000-step M-D league rounds (`models/md_league`, to 9,528,804 steps) did
not earn a promotion, so the run stopped at its patience limit:

| Round | Head to head vs carried | Heuristic (start 51.9%) | Max-damage (start 70.7%) |
| --- | ---: | ---: | ---: |
| 0 | 51.8% | 52.0% | 70.3% |
| 1 | 53.0% | 51.7% | 72.9% |
| 2 | 52.4% | 53.5% | 71.6% |
| 3 | 50.3% | 55.5% | 72.8% |

Each round is 1000 games per column (scripted opponents on seed 303); no
head-to-head 95% interval cleared 50%. Against DamagePlayer on seed 909 the last
model scored 42.0% (39.0-45.1%) versus 39.5% at the start. Any gain is too small
to separate from noise at this sample size. The carried model is still champion.

A damage-calculator check on the champion's attacks (no retraining) does help:
50.5% vs 43.2% against DamagePlayer over 1000 games each, with similar gains
against the other scripted bots ([details](docs/LOSS_ANALYSIS.md)). Turn it on
with `--damage-check`, for example to challenge the agent from the browser:

```powershell
.venv/Scripts/python.exe -m showdown_vgc_agent.play models/md/carried.zip --damage-check
```

Earlier M-C work: [loss analysis and preview experiment](docs/LOSS_ANALYSIS.md)
and [league results](docs/LONG_RUN.md). High-level competitive strength has not
been demonstrated.

## Current design

- **Teams:** 301 M-D, 406 M-C and 551 M-B exports validate against M-D. After
  exact packed-team deduplication: 1249 teams, split into 991 training and
  258 evaluation teams. Variants with the same six species stay in one split.
  Both players sample teams; M-D provenance gets 80% of draws.
- **Actions:** one masked distribution over 47 × 47 action pairs. Same-target
  switches and double Mega Evolution cannot be sampled. Battle actions use
  strict validation. Bring-four/lead-two preview is learned in two pair picks.
- **Observation:** preview/selection state, both rosters, bench moves, active
  move features, items, abilities and field state. Opponent information follows
  closed-sheet visibility. Champions metadata is pinned to the simulator.
- **Learning:** MaskablePPO warmup, then 80% frozen-snapshot opponents and 20%
  heuristic opponents. The league retains its original anchor plus nine
  recent snapshots, with new snapshots about every 25k steps. Opponent
  policies change between battles. The campaign persists the league.
- **Reliability:** actual battle outcomes, checkpoints/final saves, bounded
  turn waits and a battle-progress guard. CLI learning settings apply on resume.

## Setup (Windows PowerShell)

Use Python 3.12 and Node.js 22.18 or newer. `requirements-tested.txt` records
the tested environment.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-tested.txt
.venv/Scripts/python.exe -m pip install -e ".[dev]"
git clone https://github.com/smogon/pokemon-showdown.git vendor/pokemon-showdown
git -C vendor/pokemon-showdown checkout 8d01c971dc3896917e331e34fa43fe266fc71f93
Set-Location vendor/pokemon-showdown
npm.cmd ci --ignore-scripts
node build
node pokemon-showdown start --no-security 8010
```

Leave the local server running and open a second terminal in this repository.
The older sibling server at `../pokemon-showdown` lacks M-D; port 8010 avoids
accidentally using it. The server checkout is ignored by Git.

M-C is no longer in current Showdown. To reproduce M-C results, check out
`a5df8274e85b0889bf2a9b3422a08b39732374fc` in a second directory (here
`vendor/pokemon-showdown-regmc`), build and start it, and set
`SVA_BATTLE_FORMAT=gen9championsvgc2026regmc`. The M-C pool manifest is saved
as `teams/pool/manifest_regmc.csv`; copy it over `manifest.csv` first.

## Carrying a checkpoint into M-D

M-D adds items and abilities to the vocabulary, so M-C checkpoints need wider
embedding tables before they load:

```powershell
.venv/Scripts/python.exe -m showdown_vgc_agent.carry_over models/league_run/round_001.zip models/md/carried.zip
```

## Training

Short health check:

```powershell
.venv/Scripts/python.exe -m showdown_vgc_agent.train --server-ports 8010 --n-envs 2 --timesteps 4096 --save-path models/mc_check
```

Extended campaign, with held-out evaluation after every phase:

```powershell
.venv/Scripts/python.exe -m showdown_vgc_agent.campaign --directory models/mc_campaign --server-ports 8010 --n-envs 8 --warmup-steps 2000000 --round-steps 500000 --rounds 10 --battles 1000
```

This runs heuristic warmup followed by ten self-play phases, each with separate
models, logs and held-out heuristic/max-damage reports. Re-run the same command
to resume. Completed steps and reports are reused; `--rounds` can be increased.
Other protocol changes require a new directory. Budgets round up to rollout
boundaries. Seven million steps at 100 steps/second take about 19 hours before
evaluation; measure throughput before scaling.

Individual continuation and evaluation:

```powershell
.venv/Scripts/python.exe -m showdown_vgc_agent.train --server-ports 8010 --opponent self --load models/mc_check.zip --league-dir models/mc_league --learning-rate 0.0003 --timesteps 500000 --save-path models/mc_self
.venv/Scripts/python.exe -m showdown_vgc_agent.play models/mc_self.zip --vs heuristic --server-port 8010 --battles 1000 --report reports/mc_self.json
```

Training defaults to the training pool on both sides; evaluation defaults to
`pool:eval` on both sides. `pool:all` is for exploratory play, not held-out
evaluation. `--team sample_team.txt` uses a fixed team. Seeds control team draws
and learner initialization; Showdown battle RNG remains unseeded.

Old M-B checkpoints have a different observation, vocabulary and action space
and cannot be carried over this way.

## Updating teams/data and testing

```powershell
.venv/Scripts/python.exe -m showdown_vgc_agent.ingest_teams --xlsx "VGCPastes Repository - Champions M-D.csv"
.venv/Scripts/python.exe -m pytest -q
tensorboard --logdir runs
```

The importer preserves older manifest entries and revalidates all cached
exports. It records provenance and errors in `teams/pool/manifest.csv` and
never executes spreadsheet content. It accepts an `.xlsx` tab or its `.csv`
export. Invalid teams are excluded; their spreads and moves are not guessed.

After deliberately updating/rebuilding Showdown, run
`node scripts/sync_champions.cjs` (server directory and format are optional
arguments), revalidate teams and rerun tests. Preserve
old code/data alongside old checkpoints: changed metadata can change policy
semantics even when vector dimensions match.

The current feedforward policy has no search or recurrent opponent memory.
Scripted opponents and repeated use of a development holdout cannot establish
human-level play. The plan describes the remaining evaluation and modeling work.
