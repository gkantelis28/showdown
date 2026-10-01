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

## Evidence standard

Promotions use the fixed seed 303 sequence many times, so the final
champion must be confirmed on unused team seeds and a second training seed
before any strength claim (see TRAINING_PLAN.md). Scripted opponents
saturate. Head-to-head progress against earlier champions is the main
signal, and it measures relative strength, not absolute competitive level.
