# Round 8 battle-decision audit

September 28. Reference model: `models/mc_campaign/round_008.zip`, the
incumbent after the September 27 follow-up. Question: what does it
actually do wrong in battle, and is the cause missing information, the
action interface, or learning?

## What was recorded

`python -m showdown_vgc_agent.audit` plays the model exactly as `play.py`
does (evaluation roster on both sides, deterministic policy) and records:

- per battle: both teams, preview picks with probabilities, leads, the
  four brought, winner and turn count (`battles.jsonl`);
- per decision, for both sides: actives with HP/status/boosts, field, the
  number of legal joint actions, the chosen orders with move, target,
  type effectiveness against each foe and foe HP, and for the policy its
  top-5 distribution and value estimate (`decisions.jsonl`);
- the exact observation and joint mask of every policy decision
  (`observations.npz`), used for counterfactual probes;
- simulator protocol logs and HTML replays.

Runs, with team seeds not used by any earlier evaluation:

| Run | Battles | Round 8 win rate (95% CI) |
| --- | ---: | --- |
| vs heuristic, seed 505 | 600 | 40.7% (36.8-44.6) |
| vs max-damage, seed 606 | 300 | 57.3% (51.7-62.8) |

Both agree with the earlier 1,000-game evaluations. Re-scoring the saved
observations reproduces 100% of the recorded actions, so the probes act
on exactly what the policy saw. Raw data is in `models/audit/`
(gitignored); summaries are `reports/audit_r8_heuristic.json` and
`reports/audit_r8_maxdmg.json` (`python -m showdown_vgc_agent.audit_report`).

## Findings, by severity

### 1. Target choice is at chance and was never learned

When the two foes take different damage from the chosen move, a policy
that reads the board should prefer the one it hits harder.

| Single-target attacks | Round 8 vs heuristic | Heuristic (reference) | Round 8 vs max-damage | Max-damage bot |
| --- | ---: | ---: | ---: | ---: |
| Aimed at the more effective foe | 51.2% | 99.0% | 47.7% | 50.5% |
| Aimed at an immune foe, other foe hittable | 4.5% | 0.0% | 5.2% | 4.3% |
| Turns with an attack at the less effective foe | 28.9% | 0.8% | | |

Round 8 targets no better than the max-damage bot, which picks targets at
random. Recorded examples: Sneasler's Close Combat into Gholdengo (97%
confidence) beside a Hisuian Arcanine that takes 2x; Hawlucha's Cross
Chop into Gengar beside Incineroar. The 4.5% into immunities shows up in
the simulator logs as moves with no effect: Earthquake, Close Combat,
Shadow Ball, Expanding Force, Dragon Pulse and Fake Out into immune
targets.

The encoding is not at fault. The protocol logs show target code 1
hitting foe slot a and code 2 hitting foe slot b (967 vs 59 and 1,657 vs
294; the rest are redirections after faints and Follow Me). What's
missing is use of the information. Per-move effectiveness against each
foe position is already in the observation, but counterfactual probes on
recorded states show the policy ignores it:

- Swapping only those effectiveness features between the two foes leaves
  the chosen joint action unchanged in 90.8% of states.
- Mirroring the foe positions (swapping everything position-specific, an
  equivalent state) produces the correspondingly mirrored action in only
  2.7% of states. The policy has a positional habit: it aims at foe slot
  b in 64% of attacks.
- Swapping the two active foes' HP changes any target in only 1.8% of
  states.

The same held for every checkpoint scored on the same 2,313 states:

| Checkpoint | More effective foe | Into immunity | Action unchanged by effectiveness swap |
| --- | ---: | ---: | ---: |
| Round 0 (2M heuristic warmup) | 52.3% | 4.4% | 94.1% |
| Round 5 | 54.3% | 4.6% | 92.3% |
| Round 8 | 52.4% | 4.3% | 90.8% |
| Round 10 | 51.4% | 4.4% | 90.8% |
| Sep 27 control branch | 51.9% | 4.4% | 90.4% |
| Sep 27 lower-LR branch | 53.4% | 4.4% | 90.4% |

Six million steps did not teach targeting, which explains why more steps
and lower learning rates plateaued. The likely cause is the action head.
Every one of the 47 x 47 joint actions has its own independent logit.
"Close Combat into the Ghost is bad" must therefore be learned separately
for every partner action, move slot and target. Nothing connects the
effectiveness feature for move k against foe t to the logits for "move k
at target t".

### 2. Active-foe HP is not tied to position

The active-slot blocks carry moves, status, boosts and Protect counters,
but no HP. HP appears only in the roster block, sorted by species, with
an `is_active` flag that doesn't say which slot. Neither round 8 (51%)
nor the heuristic (53%) favours the weaker foe, and the HP-swap probe
shows round 8 doesn't react to it. This is genuinely missing information.
It was left out of this experiment to keep it to one change.

### 3. No voluntary switching

Round 8 switched voluntarily in 0 of 5,843 slot decisions vs heuristic
(2 of 3,129 vs max-damage). Switches were legal most turns. It never
repositions out of bad matchups or re-uses Intimidate.

### 4. Preview is only partly opponent-aware

Replacing the opponent's six in the preview observation with another
battle's leaves round 8's leads unchanged in 65% of previews. When the
same team met different opponents, leads were identical in half the
cases. Round 8 leads attackers (Gardevoir 90% of its appearances) and
rarely leads common support leads (Rillaboom 8%, Indeedee-F 8%,
Whimsicott 3%). Whether that is wrong against these opponents is not
established.

### 5. Smaller misuses of information it has

- Protect: 7.7% of slot decisions. It is effective against these bots
  (387 successful Protects blocked 478 attacks), but 15% are consecutive
  Protects, and 38 of 449 failed.
- Tailwind while its own Tailwind was up: 13 and 17 times in the two
  runs; 12 of 48 Tailwinds failed. The Tailwind flag is in the
  observation.
- Rare server rejections: 7 in about 22,800 control-branch battles,
  mostly switches into undisclosed trapping.

### Checked and not a problem

Fake Out after a mon's first turn: 0 of 84. Damaging moves at its own
ally: 0. Double Protect: 0.09% of turns. Mega Evolution: used in 96% of
battles where available, 71% on turn 1.

## The change: a target-aware action head

`target_policy.TargetAwarePolicy` keeps the joint logits and adds a
per-slot bonus for each (move, target) option. The bonus is built from
observation features: expected damage (power x accuracy x effectiveness
on that foe), effectiveness relative to the other foe, an immunity flag,
a damaging-move-at-own-side flag, and spread damage. A linear gate on
the policy latent weights them:

    logit(x, y) = joint(x, y) + gate(h) . phi_a(x) + gate(h) . phi_b(y)

This change was chosen because the evidence points at action handling,
not missing data. It changes no observation, environment, opponent or
reward, so only one thing varies. The gate is zero-initialised: the
upgraded round 8 (`python -m showdown_vgc_agent.target_policy`) gives
identical action probabilities and values on 3,000 recorded states and
keeps its optimizer state. A hand-set gate lifts the more-effective-foe
rate on recorded states from 52% to 76% and cuts immune hits from 4.3% to
0.5%, confirming the head can express targeting; training has to learn
the weights.

## Experiment

The protocol was written before training, in
`models/target_branch/experiment.json`. The branch trains 250k steps
from the upgraded round 8 with every setting of the Sep 27 control
branch: self-play league, seed 410, four environments, learning rate
3e-4, four epochs, target KL 0.03. It is evaluated on the same schedule:
seeds 303 and 404, 1,000 games per opponent, mode and seed. The primary
metric is aggregate deterministic heuristic win rate. The branch counts
as an improvement only if it beats both the unchanged round 8 and the
control branch at p < 0.05 without a significant max-damage drop.
Unchanged round 8 was re-evaluated the same day to check reproducibility.

## Results

The branch meets the predeclared rule
(`models/target_branch/comparison.json`). Win rates over 2,000 games per
cell, seeds 303 + 404:

| Model | Heuristic det. | Heuristic sampled | Max-damage det. | Max-damage sampled |
| --- | ---: | ---: | ---: | ---: |
| Round 8, Sep 27 | 37.6% | 38.6% | 58.3% | 57.0% |
| Round 8, re-run Sep 28 | 37.7% | 36.5% | 58.1% | 58.1% |
| Control branch (+250k, original head) | 36.8% | 35.3% | 58.6% | 57.3% |
| **Target-aware branch (+250k)** | **47.5%** | **45.7%** | **67.4%** | **67.2%** |

Every cell improves by 7-11 points over unchanged round 8 and over the
control. On the primary metric the branch gains 9.8 points over round 8
and 10.7 over the control: z ≈ 6.3 and 6.8, two-sided p < 1e-9. The
same-day re-run of round 8 reproduces Sep 27 within 0.1 points. Round 8's
previous best observed heuristic score, 42.1%, came from a selection that
favoured it; the branch exceeds it on seeds that played no part in any
selection.

Mechanism check: a fresh 600-battle audit of the branch vs heuristic on
seed 505, the same team sequence as round 8's audit
(`reports/audit_target_heuristic.json`):

| Vs heuristic, seed 505 | Round 8 | Branch |
| --- | ---: | ---: |
| Aimed at the more effective foe | 51.2% | 82.0% |
| Aimed at an immune foe | 4.5% | 0.7% |
| Moves with no effect (simulator log) | 4.5% | 2.5% |
| Protects straight after a Protect | 15% | 10% |
| Mirror-consistent action | 2.7% | 18.1% |
| Aimed at the lower-HP foe (50-point gap) | 53% | 53% |
| Voluntary switches | 0 | 0 |
| Win rate (600 games; secondary) | 40.7% | 43.2% |

On the round-8 recorded states the more-effective-foe rate rose steadily
during training: 52% at the start, 58% after 40k steps, 74% after 160k
and 84% at 250k. The gain comes from the targeting the head was built
for. HP-based targeting and switching, which it does not address, are
unchanged. That also shows what is still missing.

Limits: one training seed; the development evaluation roster (new team
sequences, not a fresh roster split); unseeded simulator randomness; only
scripted opponents. The 600-game audit win rate is consistent with the
evaluation within its interval. None of this establishes strong
competitive play.

### Second training seed (September 30)

`models/target_seed411` repeats the branch from the same upgraded round
8 with seed 411 instead of 410; the protocol was predeclared in
`models/position_branch/experiment.json`.

| Deterministic, 2,000 games | Heuristic | Max-damage | More effective foe | Into immunity |
| --- | ---: | ---: | ---: | ---: |
| Round 8 (Sep 28 re-run) | 37.7% | 58.1% | 52.4% | 4.3% |
| Seed 410 branch | 47.5% | 67.4% | 84.3% | 0.9% |
| Seed 411 branch | 44.4% | 66.6% | 78.4% | 0.8% |

Seed 411 beats round 8 by 6.8 points against the heuristic (z ≈ 4.3,
p ≈ 2e-5) and by 8.5 points against max-damage. Its sampled heuristic
rate is 44.8%. The improvement and its mechanism replicate; the size of
the gain varies by seed, by 3 points between these two.

The audit's switching finding was also followed up. Across the recorded
states, the probability the policy puts on any voluntary switch while one
is legal fell from 2.4% (round 0) to 0.4% (round 8) to 0.2% (target
branch), although switches are 29% of legal actions. Training actively
suppressed switching, most likely because it rarely pays against scripted
attackers. It is tracked per round in the league, not changed here.

### Position-bound HP, observation v6 (September 30)

Observation v6 appends, for each active slot, presence, HP, speed and
whether the mon is on its first turn out. The target head gains a
target-HP feature. Both are zero-initialised, so the upgraded model is
exactly the target-aware model. Treatment and control both trained 250k
steps from `models/target_branch/target.zip` with identical settings; the
protocol is in `models/position_branch/experiment.json`.

| 2,000 games per cell | Heuristic det. | Heuristic sampled | Max-damage det. | Max-damage sampled |
| --- | ---: | ---: | ---: | ---: |
| v5 control | 50.3% | 50.4% | 69.7% | 71.5% |
| v6 position | 49.1% | 52.0% | 70.9% | 68.1% |

No improvement was demonstrated (primary metric −1.2 points, p = 0.47).
One cell, sampled max-damage, is significantly worse (p = 0.02). Per the
rule, v5 stays the representation for the long run.

The v6 audit shows the information starting to be used, weakly: swapping
the foes' HP changes a target in 6.9% of states (control 0.9%), and the
weaker foe is targeted 62.5% of the time at a 50-point HP gap (control
56.3%). That did not translate into wins within 250k steps. v6 remains
available (`--observation 6`) for a longer-budget test later.

The control itself kept improving: 47.5% to 50.3% against the heuristic
and 67.4% to 69.7% against max-damage after another 250k steps, with
more-effective targeting at 93%. It is the start model for the long
league run (`docs/LONG_RUN.md`, `models/league_run`).

## Next steps

1. Promote the branch as incumbent candidate and confirm with a second
   training seed from the upgraded round 8. Also evaluate on a fresh
   roster split before any larger claim.
2. Tie foe HP (and speed) to active position in the observation, which
   is finding 2. The HP probe gives a direct, measurable target.
3. Investigate the complete absence of voluntary switching: whether it
   is learnable at all under the current head, and whether it matters
   against these opponents.
4. Keep running the audit on every candidate. Behavioural probes caught a
   problem that six million steps of win-rate curves did not.
