# Long self-play run: runbook

`showdown_vgc_agent.league` runs rounds of self-play from a chosen start
model and promotes a new champion only when it earns it. This replaces
"train overnight, then look at the last save".

## Per round

1. **Train** `round_steps` from the previous round, or from the champion
   after a rollback. Opponents are rolling snapshots plus the start model
   and up to six most recent champions (`--league-fixed`), mixed with
   the 20% scripted anchor already built into the league player.
2. **Scripted benchmarks:** 1,000 deterministic games each vs heuristic
   and max-damage, team seed 303 every round, so rounds are comparable.
3. **Head-to-head vs the champion:** 1,000 deterministic games in two
   halves with sides swapped, so the team draws cancel.
4. **Behaviour audit:** 200 battles vs heuristic (seed 505), giving
   targeting, immunity, lower-HP targeting, voluntary switching and
   Protect rates.
5. **Decision:**
   - *promote* if the head-to-head 95% lower bound is above 50% and
     neither scripted score is significantly below the champion's
     (one-sided p < 0.05);
   - *rollback* if the upper bound is below 50%;
   - otherwise *keep_training*.

   The run stops after `patience` rounds without a promotion.

## Launch

The server port must be free; the supervisor starts and owns the simulator.

    .venv\Scripts\python.exe -m showdown_vgc_agent.league --init-only ^
        --directory models\league_run --start <start model> ^
        --round-steps 500000 --rounds 20 --patience 4 --n-envs 4 --server-port 8030
    .venv\Scripts\python.exe -m showdown_vgc_agent.supervise --workflow league ^
        --directory models\league_run

Settings are frozen in `protocol.json`. Re-running the same command
resumes from the last finished artifact, and `--rounds` may only grow.

## Monitor

- `models\league_run\status.json`: champion, rounds completed, rounds
  since promotion, and per-round head-to-head, scripted and behaviour metrics.
- `models\league_run\supervisor\status.json`: process and server health.
- `models\league_run\round_NNN.decision.json`: the full record of each gate.

Red flags to act on, not wait out:
- the more-effective-foe rate falling back toward 50%;
- immune hits rising above ~2%;
- a Protect-after-Protect rate climbing;
- repeated rollbacks.

## Throughput

One Showdown server tops out near 147 steps/s. With 4 envs on a loaded
16 GB machine this project measured 62-107 steps/s, or about 0.25-0.4M
steps/hour, so a 500k round plus its ~20 min of evaluation takes roughly
1.5-2.5 h. Freeing memory (other applications) allows `--n-envs 8`.

## First run (models/league_run, Sep 30 - Oct 1)

The run started from the v5 control (6.5M steps) and trained 500k steps
per round. Round 1 was promoted (head-to-head 53.9% vs the start).
Rounds 2-5 stayed at 50.4-51.4% head-to-head against round 1, so the run
stopped after four rounds without a promotion (9.5M steps). Behaviour per
round: more-effective targeting rose from 96% to 99%; switching stayed
near zero; Protect-after-Protect rose from 14% to 30-39%.

Independent confirmation on team seeds 909 and 910, never used for
training or selection (2,000 games per cell, deterministic):

| Model | vs heuristic | vs max-damage | vs round 8, head-to-head |
| --- | ---: | ---: | ---: |
| Round 8 | 39.0% | 57.8% | |
| League start | 51.9% | 70.8% | |
| Round 1 (champion) | 54.7% | 72.6% | 65.9% |
| Round 5 | 56.4% | 74.0% | |

Against the damage-calculator player (400 games, seed 909), round 8 won
29.0% and round 1 won 41.2%. Total progress over round 8 is large and
confirmed. Within the run, gains after round 1 were small: round 5 is
1-2 points better than round 1 against the bots and level with it
head-to-head. That is the plateau the damage experiment
(`models/damage_branch/experiment.json`) targets.

## Damage experiment (Oct 1, models/damage_branch)

The protocol is in `experiment.json`, written before training. Three
250k-step arms from round 1 with identical settings; deterministic,
2,000 games per cell (seeds 303 and 404):

| Arm | vs DamagePlayer (primary) | vs heuristic | vs max-damage |
| --- | ---: | ---: | ---: |
| Round 1 (start) | 41.2% | 53.8% | 74.0% |
| A: control | 43.8% | 53.0% | 71.5% |
| B: observation v7 (damage block) | 42.9% | 56.0% | 76.4% |
| C: DamagePlayer as 50% anchor | 42.6% | 56.3% | 72.9% |

Neither B nor C beats the control on the primary metric (B −0.95 points,
p = 0.54; C −1.25), so the rule says no demonstrated improvement.

B changed behaviour in the intended direction (400-battle audits vs
heuristic, A vs B):
- weaker foe targeted at a 50-point HP gap: 54% → 74%;
- low-HP foe left alone for a healthy one: 1.3% → 0.1%;
- no-effect moves: 4.0% → 2.4%;
- Protect after Protect: 10% → 6%.

B also gains against the exploitable bots (max-damage +5.0 points,
p = 0.0004; heuristic +3.1, p = 0.053), but not against the one
opponent that plays sensibly. C changed none of these. Every model still
loses about 57% of games to DamagePlayer, so the next step is an audit of
those losses (`loss_report.py`), not another representation guess.

## Loss analysis and preview ablation (November 11)

The repaired reporter and 1,200 fresh damage-opponent audit games are recorded
in [LOSS_ANALYSIS.md](LOSS_ANALYSIS.md). A subsequent predeclared 2,000-game
preview ablation scored 42.9% with learned preview versus 37.8% with random
preview (1,000 games per arm, two-sided p = 0.0201). Keep learned preview and
the round-1 champion. Protect interactions and joint targeting are the next
tactical diagnostics; no further policy training or promotion occurred.

## Evidence standard

Promotions use the fixed seed 303 sequence many times, so the final
champion must be confirmed on unused team seeds and a second training seed
before any strength claim (see TRAINING_PLAN.md). Scripted opponents
saturate. Head-to-head progress against earlier champions is the main
signal, and it measures relative strength, not absolute competitive level.
