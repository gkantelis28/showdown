# M-C audit and training plan

## Goal and evidence standard

Learn to select and pilot many legal teams against varied opponents, and
improve through sustained experience. Battle completion, legal actions,
parameter updates and held-out playing strength are separate requirements.
Loss curves and training-time win rate alone are insufficient.

## Findings

### Completed campaign: September 27

The supervised campaign finished at 02:45 AM local time on September 27,
with 7,017,956 total steps, all ten self-play rounds, and 22,000 evaluation
battles (1,000 per opponent per checkpoint). Supervisor exit was successful
with zero server restarts since the September 26 relaunch. Training is now
complete, not running in the background.

| Checkpoint | Heuristic win rate | Max-damage win rate |
| --- | ---: | ---: |
| Warmup (round 0) | 33.7% | 52.0% |
| Round 5 | 40.6% | 57.7% |
| Round 8 | 42.1% | 57.4% |
| Round 9 | 39.6% | 58.4% |
| Final (round 10) | 35.8% | 54.2% |

Round 8 is the best observed heuristic checkpoint, not an independently
confirmed champion. Its 95% Wilson interval is 39.1-45.2%; final round 10
is 32.9-38.8%. Selecting among eleven checkpoints on the same development
holdout adds selection bias. These scripted-opponent scores do not establish
high-level competitive play. Preserve all round models; do not automatically
promote the last save.

Next experiments, before another long campaign:

1. Re-evaluate rounds 0, 5, 8, 9 and 10 on additional matched team-sampling
   seeds, reporting deterministic and sampled policy results separately.
2. Inspect replays and results by roster/matchup to distinguish preview,
   targeting and tactical weaknesses from opponent-specific adaptation.
3. Compare short branches from a confirmed strong checkpoint: current
   settings versus a lower learning rate and separately a greater scripted
   opponent share. Change one variable per branch and use fixed evaluations.
4. Add checkpoint promotion criteria and keep an independently evaluated
   incumbent; extend training only after a branch demonstrates improvement.

The original reports and models remain in `models/mc_campaign`.

### Follow-up experiment authorized September 27

`models/mc_followup` holds a resumable, supervised experiment:

- Confirm rounds 0, 5, 8, 9, 10 using team-sampling seeds 101 and 202,
  1,000 games per opponent/seed, with deterministic and sampled actions
  reported separately: 40,000 games total.
- Predeclared selection: highest aggregate deterministic heuristic score,
  with deterministic max-damage score as a tie-breaker. Input model SHA256
  hashes are recorded and checked when resuming.
- Train two 250k-step branches from that checkpoint, both seed 410 and four
  environments with separate new leagues anchored at the same checkpoint.
  Control learning rate 3e-4; experimental rate 1e-4. Other settings match.
- Evaluate unchanged incumbent and both branches on seeds 303 and 404,
  again 1,000 games per opponent/seed/mode: 24,000 games total. Preserve
  the incumbent; review results before promotion.

This uses the same development roster holdout with new sampling seeds,
not a fresh final roster split. Simulator and action RNG remain stochastic;
team sequences do not establish fully paired battle randomness. One training
seed provides a pilot comparison, not multi-seed proof. Replay/matchup
diagnostics and scripted-opponent-share experiments remain subsequent work.

Status: `models/mc_followup/progress.json` and
`models/mc_followup/supervisor/status.json`. Aggregates:
`confirmation.json` and `comparison.json` in that directory.

#### Follow-up outcome (completed September 27, 8:40 PM local)

The supervisor completed successfully with zero restarts. The confirmation
stage selected round 8. Both 250k-step training branches and all 64,000
evaluation games finished. Final deterministic results, 2,000 games per cell:

| Model | Heuristic | Max-damage |
| --- | ---: | ---: |
| Unchanged round 8 | 37.55% | 58.30% |
| Control, learning rate 3e-4 | 36.75% | 58.60% |
| Lower learning rate 1e-4 | 38.05% | 57.45% |

Neither branch demonstrates a clear improvement over the unchanged model.
Sampled-action heuristic rates were 38.55%, 35.25%, and 38.10%, respectively;
sampled play does not remove the plateau. Retain round 8 as the incumbent,
without claiming that its earlier 42.1% score generalizes to all samples.
No additional training is running after this completed experiment.

Next priority is collecting per-battle matchup/action records and replays,
then inspecting preview choices, targeting, switches and status-move use.
Use those observations to motivate a controlled opponent-mixture or
representation change. Learning-rate reduction alone has not established
a benefit; do not extend the same training merely to accumulate steps.

#### Decision audit and target-aware head (September 28)

See `docs/AUDIT_ROUND8.md`. Recorded battles and counterfactual probes
showed every checkpoint choosing between the two foes at chance (51% vs
the heuristic's 99%), though effectiveness was already observed. A
zero-initialised target-aware action head (`target_policy.py`), trained
250k steps with the control branch's exact settings, reached 47.5%
deterministic vs heuristic and 67.4% vs max-damage (2,000 games each).
Round 8 re-run scored 37.7% and 58.1%; the control scored 36.8% and 58.6%.
That meets the predeclared rule. Candidate incumbent:
`models/target_branch/target.zip`; one training seed so far.

September 30: confirmed on a second seed (411: 44.4% / 66.6%). Observation
v6 (position-bound HP) showed no win-rate gain over a matched v5 control,
so v5 was kept. The v5 control (50.3% / 69.7%) seeds the long league
run in `models/league_run`. It uses champion promotion gates, head-to-head
evaluation and per-round behaviour audits; see `docs/LONG_RUN.md`.

The existing PPO/embedding/parallel-worker foundation was useful and its 22
tests passed. The audit nevertheless found:

1. A July simulator without M-C; a fixed-team learner default.
2. Independent action heads could request incompatible switches or two Megas.
   Random fallbacks changed executed actions without matching PPO's likelihood.
3. Disabled learned preview, with no bench move identities/selection flags.
4. An importer that replaced the manifest, no regulation provenance, no holdout.
5. Vanilla Gen 9 observation data for Champions; four unknown new Mega Stones;
   incorrect Z Mega form selection in poke-env.
6. Reward-sign win counting, shared snapshot paths and mid-battle policy swaps.
7. Unbounded turn waits after parser failures and overly broad KeyError suppression.
8. A live self-play run advanced thousands of training steps after battles
   stopped completing. Zero entropy and apparently healthy updates concealed
   the stall. Its checkpoint is diagnostic only, not evidence of learning.
   One reproduced cause was a nickname starting with a digit (`5 BIG BOOMS`):
   Showdown interpreted the nickname as switch slot 5. Switches now use the
   current request's numeric slot, with canonical Pokémon objects retained
   for internal action validation.

The historical claim that short runs were the only problem was too strong.
The historical scores confound architectures, team distributions, budgets and
sample sizes. Existing user edits to seeded team sampling were preserved.

## Implemented approach

- Official M-C simulator pinned at `a5df8274e85b0889bf2a9b3422a08b39732374fc`.
- 406 new + 551 older validated exports; 949 after exact packed deduplication;
  roster-group split into 751 train / 198 eval, 80/20 M-C sampling on both sides.
- Joint masked action pairs, strict battle validation and explicit learned
  preview conversion. Observation v5 adds preview flags and roster moves.
- Pinned raw Champions dex, extended stable vocabulary and Mega stone mapping.
- Direct outcome metrics, turn timeout, progress watchdog and saved run settings.
- Frozen-policy league: initial anchor + recent snapshots, 20% heuristic
  opponents; persistent league option and resumable campaign with evaluation.

## Training and decision gates

1. **Correctness:** unit regressions and live multi-worker tests for preview,
   force switches, Mega forms, save/load and self-play. Require completed
   battles throughout the run, finite updates and no illegal-action fallbacks.
   Stop when progress stalls, rather than counting no-op transitions as learning.
2. **Warmup:** roughly 2M heuristic steps, learning rate 3e-4, four PPO epochs.
   These are initial experiment settings, not established optima. Compare
   checkpoints on held-out teams before increasing the budget.
3. **League:** 500k-step self-play phases. Retain old snapshots and scripted
   anchors; benchmark every phase against both heuristic and max-damage.
   Never promote a policy based only on its self-play win rate.
4. **Evidence of improvement:** at least 1,000 evaluation games per baseline,
   three independent training seeds, deterministic and sampled policies, and
   a fresh final team split. Inspect weak roster groups and preview choices.
5. **Stronger play:** add saved-policy tournaments and stronger opponents;
   consider expert replay imitation, recurrence and search only through
   controlled evaluation. A league of weak policies is not a human-level test.

## Remaining limitations

- September 26 check: the previous restart lost all simulator connections at
  21:10 on September 25 and stopped before completing warmup or evaluation.
  The simulator process was absent; its old logs do not establish why it
  exited. `showdown_vgc_agent.supervise` now runs the campaign with an owned
  simulator, server logs, a status heartbeat and at most three recoveries
  after server exits. Training errors while the server remains alive stop
  for investigation. The hidden background launcher is independent of the
  interactive tool command; Windows shutdown/sleep still interrupts work.

  Read status: `Get-Content models/mc_campaign/supervisor/status.json`.
  Read progress: `Get-Content models/mc_campaign/round_000.train.log -Tail 30`.

- September 25 evening recovery: warmup stopped at 1,564,148 saved steps.
  The captured Mudsdale request marked Curse as `self`, but poke-env discarded
  request targets and offered targeted Curse orders. The runtime adapter now
  preserves simulator request targets for masks and scripted opponents;
  Ghost/non-Ghost regression cases pass (48 tests total). Training resumes
  from the saved model. The 2M warmup and subsequent evaluations are still
  pending; elapsed wall time must not be treated as training progress.

- `MEGA_SOL` can appear as an unknown transient poke-env effect. Ability
  identity is encoded and Showdown applies the mechanic, but there is no
  dedicated feature for that auxiliary effect. New-effect coverage needs work.
- No recurrent history/belief state, explicit speed-order inference, full
  volatile-condition encoding or damage calculator. Bench move identities
  are present without all the active-move tactical features.
- Closed-sheet observations; open-sheet competition needs a deliberate
  observation/evaluation protocol. Rewards are shaped and need ablation once
  a competent baseline exists.
- Repeated checkpoint selection can overfit the development holdout. Meta
  sampling and missing spreads bias the source corpus. Invalid teams are
  quarantined without inventing spreads or replacing illegal moves.
- Checkpoints retain learned parameters and optimizer state, not a live battle
  or partial rollout. Simulator RNG is unseeded. Long training and independent
  competitive evaluation remain necessary before any high-level-play claim.

## Sources

- Official rules: https://champions-news.pokemon-home.com/en/page/816.html
- Simulator: https://github.com/smogon/pokemon-showdown/tree/a5df8274e85b0889bf2a9b3422a08b39732374fc
- User workbook, `VGCPastes Repository (1).xlsx`, `Champions M-C` tab; older
  manifest/workbook retained. Workbook content was treated as data.
