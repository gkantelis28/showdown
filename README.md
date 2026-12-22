# Showdown VGC learning agent

A Pokémon Champions **Regulation M-C** doubles policy that learns team selection
and battle decisions across many teams. High-level strength is the research
target, not an established result of this repository.

See [the audit and training plan](docs/TRAINING_PLAN.md). The previous README
and historical M-B benchmark claims are preserved in
[HISTORICAL_README.md](docs/HISTORICAL_README.md).

[Latest loss analysis and preview experiment](docs/LOSS_ANALYSIS.md), November
11: 81 tests pass. The retained league champion wins 42.9% against DamagePlayer
with learned preview versus 37.8% with random preview (1,000 games each).
Training is stopped; the next work is tactical analysis of Protect and joint
targeting. [League results](docs/LONG_RUN.md) document the earlier gains.
High-level competitive strength has not been demonstrated.

## Current design

- **Teams:** 406 new M-C and 551 older exports validate against M-C. After
  exact packed-team deduplication: 949 teams, split into 751 training and 198
  evaluation teams. Variants with the same six species stay in one split.
  Both players sample teams; M-C provenance gets 80% of draws when available.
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
git -C vendor/pokemon-showdown checkout a5df8274e85b0889bf2a9b3422a08b39732374fc
Set-Location vendor/pokemon-showdown
npm.cmd ci --ignore-scripts
node build
node pokemon-showdown start --no-security 8010
```

Leave the local server running and open a second terminal in this repository.
The older sibling server at `../pokemon-showdown` lacks M-C; port 8010 avoids
accidentally using it. The new server checkout is ignored by Git.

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

**Start a fresh M-C policy.** Old M-B checkpoints are preserved, but have a
different observation, vocabulary and action space. Their benchmark scores are
not directly comparable to the multi-team M-C task.

## Updating teams/data and testing

```powershell
.venv/Scripts/python.exe -m showdown_vgc_agent.ingest_teams --xlsx "VGCPastes Repository (1).xlsx" --sheet "Champions M-C"
.venv/Scripts/python.exe -m pytest -q
tensorboard --logdir runs
```

The importer preserves older manifest entries and revalidates all cached
exports. It records provenance and errors in `teams/pool/manifest.csv` and
never executes spreadsheet content. Three new exports and five older exports
are excluded for validation errors; their spreads/moves were not guessed.

After deliberately updating/rebuilding Showdown, run
`node scripts/sync_champions.cjs`, revalidate teams and rerun tests. Preserve
old code/data alongside old checkpoints: changed metadata can change policy
semantics even when vector dimensions match.

The current feedforward policy has no search or recurrent opponent memory.
Scripted opponents and repeated use of a development holdout cannot establish
human-level play. The plan describes the remaining evaluation and modeling work.
