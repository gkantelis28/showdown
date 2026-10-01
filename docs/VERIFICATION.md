# Verification — September 24, 2026

## September 25 recovery

The overnight campaign stopped after about 1 hour 47 minutes, at 722,664
saved steps (last full logged rollout: 720,896 steps / 68,915 battles).
The scripted heuristic's random fallback could already request a Mega;
the stochastic wrapper could then add a second one, violating the joint
action constraint. The wrapper now clears inherited Mega flags before
choosing at most one eligible slot. Regression coverage includes inherited
Mega flags on either or both slots, and turns that should not Mega Evolve.

Failed-worker cleanup also waited indefinitely for surviving battle workers.
On an exceptional exit, the trainer now saves first and terminates its own
worker processes without waiting for pending battle replies. The stuck
campaign was stopped and resumed from its final save; no restart from zero.
The regression suite now passes **46 tests**.

A copy of the recovered checkpoint is `models/mc_recovery_720k.zip`.
It won **310 / 1,000 held-out games (31.0%, Wilson 95% CI 28.2–33.9%)**;
the report is `reports/mc_recovery_720k_eval.json`. The scripted opponent's
Mega timing policy changed in this repair, so scores before and after it
are not strictly comparable without re-evaluating the earlier model.

## Automated checks

`python -m pytest -q`: **37 passed**. Coverage includes joint constraints,
double force-switches, preview selections, numeric-nickname switches, Champions
move parsing, Z Mega forms, pool vocabulary/holdout isolation, preservation of
older manifest rows, bounded turn waits and exclusion of concurrent campaigns.

The workbook in the project matches the user-specified Downloads workbook:
SHA-256 `f10bffcd1fa41c98d263501a200742ed6c37fb3dc4b6884bc6be4f7daec3edb7`.

## Live tests

| Test | Result |
|---|---|
| Four-worker heuristic training | 16,384 steps; 1,490 completed battles |
| Corrected two-worker self-play continuation | 32,768 additional steps; 2,433 completed battles |
| Snapshot refresh | Initial and new snapshot present; policy schema 709 observations / 2,209 actions |
| Checkpoint resume | 16,384 → 49,152 total steps; 64 → 320 PPO update epochs |
| Parameter verification | 1,307,378 parameter values changed; all finite |
| Campaign | Warmup, evaluation, self-play, restart skipping completed phases, and an added round using the persistent league completed |

Machine-readable parameter verification:
[`reports/checkpoint_verification.json`](../reports/checkpoint_verification.json).
The corrected run had no logged traceback, illegal-action fallback, or
progress-watchdog failure. `MEGA_SOL` auxiliary-effect warnings remain, as
documented in the training plan.

## Strength measurement

`models/mc_selfplay_verified.zip` won **180 / 1,000 (18.0%)** against the
heuristic on held-out teams; Wilson 95% interval **15.7–20.5%**. The report is
[`reports/mc_selfplay_verified_eval.json`](../reports/mc_selfplay_verified_eval.json).

This is a functioning but weak policy. The earlier 14 / 100 baseline result
has too much uncertainty, and the intervening mechanics fixes add confounding,
so these results do **not** establish a statistically reliable strength gain.
The self-play training win rate of 52% is not a competitive benchmark.

`models/mc_selfplay.zip` and `models/mc_selfplay_checked.zip` are artifacts of
the failed/stall-diagnostic runs. Do not use them as successful training results.
The verified checkpoint is `models/mc_selfplay_verified.zip`.

## Extended run started

September 26 check: connections to the simulator closed together at
21:10:33 on September 25; the trainer saved and exited at 21:11:33. No warmup
evaluation was produced. The prior successful rollout was 1,568,244 steps.
The simulator is no longer present and the old server error log contains no
matching-time crash explanation, so the cause of its exit remains unknown.

A new `supervise` entry point launches an owned simulator and the resumable
campaign, records logs and a five-second status heartbeat, and permits at
most three recoveries when the simulator exits. It stops on training errors
with a live server, and refuses occupied ports. Launched with PowerShell
`Start-Process -WindowStyle Hidden` and redirected output, rather than leaving
the server attached to an interactive execution session. Full suite: 49
passed; the additional occupied-port regression plus recovery test: 2 passed
(50 tests in total). A subsequent full-suite run passed all 50 tests. This
does not establish immunity to future failures.

Live verification at 11:31 AM: 1,590,756 total steps, 1,985 completed battles
since restart, and a new `round_000_1590276_steps.zip` checkpoint written at
11:30:54. The supervisor heartbeat remained running with zero restarts.

September 25 evening check: the campaign had stopped at 10:42 AM with
1,564,148 saved steps. Its last full rollout logged 81,451 completed battles
since the morning resume. The eight-transition watchdog terminated a stalled
turn; save-on-failure preserved the model and the runner exited.

Reconstructing the captured request exposed a concrete target mismatch:
Mudsdale's Curse was `self` in the server request, but the client mask offered
targeted Curse. The adapter now propagates request targets onto available
moves. New regression tests cover the actual mask/order path for non-Ghost
and Ghost Curse and changes between requests. **48 tests pass.** Training
also logs server choice rejections at poke-env's level 25 so future failures
retain the server's explanation. The original log lacked that explanation,
so this is a reproduced legality defect, not proof that every possible
cause of stalled turns is eliminated.

Directory: `models/mc_campaign`. Four workers, port 8010, two million heuristic
warmup steps followed by ten 500k-step self-play phases. Each completed phase
runs 1,000 held-out games against each of two scripted baselines. This run
starts a fresh policy and retains per-phase models and a persistent league.

Follow current progress:

```powershell
Get-Content models/mc_campaign/round_000.train.log -Tail 30 -Wait
```

Resume or extend using the same protocol:

```powershell
.venv/Scripts/python.exe -m showdown_vgc_agent.campaign --directory models/mc_campaign --server-ports 8010 --n-envs 4 --warmup-steps 2000000 --round-steps 500000 --rounds 10 --battles 1000
```

Only one runner may use that directory. A second invocation while it is active
fails clearly. The server must remain running. Completion and high-level
playing strength are not yet established by this ongoing campaign.
