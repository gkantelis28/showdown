# Loss analysis and preview ablation — November 11, 2026

The loss reporter is repaired and validated. We collected 1,200 fresh
diagnostic games against DamagePlayer, then completed a 2,000-game preview
ablation. All games use `gen9championsvgc2026regmc` and held-out development
teams. The retained champion is still `models/league_run/round_001.zip`.
No new policy training or checkpoint promotion occurred.

## Repairs and verification

`loss_report.py` now distinguishes selected attacks, actual attempts, and
observed outcomes. It:

- Initializes HP from opening switches and updates healing, HP-setting moves,
  replacements and later switches; accepts public HP colour suffixes such as
  `20/100r`. Opponent HP remains approximate because Showdown rounds it.
- Credits direct opposing-move damage to the move user, separates friendly
  fire, and excludes recoil/residual damage from that measure.
- Counts a KO before attacking only for a Pokémon that selected a damaging
  move and fainted before attempting it. Status users and replacement Pokémon
  cannot inflate that numerator. Fixed-damage moves count as attacks.
- Compares attack order only on turns when both sides attempted a selected
  attack. Failed attempts still count as attempts. This is not a speed estimate.
- Measures intended focus fire using single-target attacks, and whether the
  original target fainted by turn end. Spread moves are excluded. Redirection,
  switching, recoil and other actions mean this is not a causal KO attribution.
- Reports the first chronological faint separately from trades on the first
  faint turn. It does not automatically credit residual/recoil faints as KOs.
- Counts each attempted attack at most once when Protect or a related guard
  blocked a target. A spread move can still damage another target, so this
  does not mean the entire attack was wasted.
- Reports wins/losses separately, coverage gaps, retried decisions, denominators
  and per-battle examples. The last normal request wins on a retry; forced
  replacements cannot overwrite it. Empty recordings fail with a clear error.

The original `r1_damage` and `B_v7_damage` audit folders contained zero battles.
Fresh recordings use new directories. A concurrent control audit exposed
colliding seeded login names and was stopped without scoring it. `audit.py`
now uses UUID-derived names, refuses to overwrite recordings, and supports a
seeded evaluation-only random-preview mode. Battle records also save the
policy's actual simulator side. Torch threads default to one for these small
CPU inference batches.

Validation: **81 tests passed**, including HP accounting, fixed-damage moves,
switches, swapped positions, retry handling, conditional attack order, Protect
blocks, focus-fire outcomes, empty inputs and preview legality. A four-game
live smoke test also completed. All five scored runs have complete decision
coverage, zero unmatched attack orders, and zero unattributed direct-damage
events. Retry counts were 0/0/5 for champion/control/v7 and 2/0 for the two
preview arms. Retries are disclosed and resolved, not counted twice.

## Fresh damage-opponent audit

Deterministic battle policies; seed 1102; 400 games per model. Both teams
sample `pool:eval`. These are diagnostics, not a new promotion test.

| Metric | Champion | A: control | B: damage features v7 |
| --- | ---: | ---: | ---: |
| Wins | 170/400 (42.5%) | 166/400 (41.5%) | 181/400 (45.25%) |
| Turn-1 direct damage, policy / opponent | 0.733 / 0.868 | 0.782 / 0.870 | 0.831 / 0.845 |
| Policy suffered first faint | 243/400 | 229/400 | 215/400 |
| Focus target fainted by turn end, policy / opponent | 49.7% / 62.8% | 50.2% / 59.0% | 59.1% / 59.1% |
| Policy attack attempts with a protected target | 22.6% | 23.3% | 22.2% |

Damage units are fractions of one Pokémon's maximum HP summed across targets.
The v7 behavioural improvement persists, but this small audit does not establish
a win-rate improvement or overturn the October experiment's decision.

For the champion, attack order is nearly balanced: 847/1,703 eligible turns
(49.7%) start with its attack. KO-before-attack rates are 15.6% for the champion
and 16.3% for the opponent. These aggregate measures do not support a simple
"the model always loses because it is slower" explanation. In losses alone,
the champion's KO-before-attack rate rises to 22.6%, a descriptive association
with losing rather than proof of the cause.

One inspectable loss is
`models/audit/loss_20261111_r1_damage/logs/battle-gen9championsvgc2026regmc-1094867.log`:
Gardevoir and Tyranitar both faint before attacking on turn 1, to Sneasler's
Close Combat and Gholdengo's Make It Rain. Four champion losses have both
selected lead attacks prevented by turn-1 KOs. Such examples motivated testing
preview instead of assuming another representation change was needed.

## Controlled preview ablation

The [protocol](../reports/preview_ablation_20261111_protocol.json) was written
before either arm was collected. Same champion, deterministic battle actions,
seed 1103, 1,000 games per arm against DamagePlayer. Only the policy's preview
changes: learned bring-four/lead-two versus a uniform random ordered four.

| Preview | Wins | 95% Wilson interval |
| --- | ---: | ---: |
| Learned | 429/1,000 (42.9%) | 39.9–46.0% |
| Random | 378/1,000 (37.8%) | 34.8–40.8% |

Learned preview gains **5.1 percentage points**. The predeclared unpaired
two-proportion test gives two-sided **p = 0.0201**; the approximate 95% normal
interval for learned minus random is **+0.81 to +9.39 points**. Keep learned
preview. This establishes an advantage over random in this diagnostic, not an
optimal preview strategy or a generally competitive agent.

The learned arm still dealt 0.716 maximum-HP units on turn 1 against 0.865,
and suffered the first faint in 601/1,000 games. It won 29.3% after suffering
the first faint versus 63.4% when the opponent fainted first. Both sides lost
a Pokémon during that first faint turn in 229 games, so chronological first
faint is not always a lasting material advantage.

Protect remains a concrete tactical diagnostic: 1,669/7,733 champion attack
attempts (21.6%) had a target protected, versus 519/7,123 (7.3%) for the
opponent. Intended focus fire produced a target faint by turn end in 51.4%
of champion cases versus 59.5% for the opponent. These observations motivate
examining joint targeting and protection decisions; they do not prove that
simply using Protect more often or suppressing focused attacks will help.

## Correction and M-D follow-up — December 22, 2026

The protected-target gap above is **not evidence of worse targeting**. It mostly
reflects how often each side uses Protect. Measured on the M-C recordings above
and on 1,000 new M-D games (champion `models/md/carried.zip`, DamagePlayer,
seed 1103, won 43.2%):

| Metric | M-C policy / opponent | M-D policy / opponent |
| --- | ---: | ---: |
| Attack attempts with a protected target | 21.6% / 7.3% | 22.4% / 5.9% |
| Protect-type moves as a share of selected moves | 4.6% / 15.9% | 4.4% / 15.8% |
| Single-target attacks aimed at the only protecting foe | 57.5% / 56.1% | 55.4% / 55.8% |

The last row counts turns where exactly one opposing Pokémon protected and both
were alive. Both sides run into it about equally often. What differs is that
DamagePlayer protects about 3.5 times as much. Whether the policy should Protect
more is untested.

Reproduce with `python scripts/protect_breakdown.py RUN_DIR`.

### Forced-Protect experiment (M-D)

`scripts/protect_rule.py` forced a protection move whenever a foe could knock
a Pokemon out and it had not just protected. The rule raised the Protect share of
moves from 4.4% to 24.5% and won 439/1,000 against the control's 432/1,000:
+0.7 points (95% interval -3.7 to +5.1, p = 0.75). It did not pass the
[predeclared test](../reports/protect_rule_md_protocol.json)
([result](../reports/protect_rule_md_result.json)). This rules out a large gain
from this simple rule, not every smarter use of Protect.

### Damage-calculator check on attacks (M-D) - passed

`scripts/damage_rerank.py` takes the policy's five most likely joint actions and
plays the one DamagePlayer's damage scoring rates highest. Only the attack and its
foe target may change; switches, support moves and Mega flags stay as chosen. It
changed 2,385 of 5,529 move turns. Champion weights are unchanged; 1,000 games per
cell, seed 1103:

| Opponent | Without | With | Difference (95% interval) |
| --- | ---: | ---: | ---: |
| DamagePlayer (primary) | 43.2% | 50.5% | +7.3 (+2.9 to +11.7), p = 0.001 |
| Heuristic | 51.6% | 59.4% | +7.8 (+3.5 to +12.1) |
| Max-damage | 68.4% | 73.3% | +4.9 (+0.9 to +8.9) |

The DamagePlayer test was [predeclared](../reports/damage_rerank_md_protocol.json);
the other two were run afterwards as that protocol's generalization check
([results](../reports/damage_rerank_md_result.json)). All are scripted opponents.
Five candidates is the only setting tried. Use it with `play.py --damage-check`.

### Turn order in the check (M-D) - not shown to help

`play.py --turn-order` adds who moves first (priority, Speed, Tailwind, Trick
Room) to the damage check, and blocks a repeated Tailwind or a Trick Room that
would end a favourable one. Against DamagePlayer, seed 1103, it won 497/1,000
versus 481/1,000 for `--damage-check` alone: +1.6 points (95% interval
-2.8 to +6.0, p = 0.47), so it did not pass the
[predeclared test](../reports/turn_order_md_protocol.json). DamagePlayer almost
never uses speed control, so the Tailwind and Trick Room rules are untested by
this benchmark.

## Decision and next work

Retain the champion, its learned preview, and current training settings.
The next bounded task is to inspect protected-target decisions and their
available alternatives: whether the other foe was a useful target, whether
a spread attack still connected, and whether the policy's own Protect would
have preserved an attack on a later turn. Use those cases to specify one
tactical intervention, then compare it with an unchanged control. No long
training run is justified by the preview result alone.

All runs reuse the development roster holdout. Team seeds are not complete
simulator RNG seeds or paired battles; scripted actions and concurrency can
change matchups. The results are against one scripted opponent and one
checkpoint, not independent human-level validation.

## Artifacts and reproduction

- [Damage audit](../reports/loss_20261111_damage.json): summaries, outcome
  splits and per-battle records for champion/control/v7.
- [Preview result](../reports/preview_ablation_20261111_result.json): primary
  comparison and decision; [full analysis](../reports/preview_ablation_20261111_loss.json).
- [Manifest](../reports/loss_20261111_manifest.json): source run settings,
  model hashes, recording hashes and analysis-code hash.
- Raw protocol logs, decisions, observations and HTML replays remain under
  the corresponding `models/audit/loss_20261111_*` and
  `models/audit/preview_20261111_*` directories (ignored by Git).

Recompute a report without a simulator:

```powershell
.venv/Scripts/python.exe -m showdown_vgc_agent.loss_report models/audit/loss_20261111_r1_damage --json reports/recomputed_loss.json
```

Reproduce one preview arm against a running local server, using a fresh output
directory; replace `learned` with `random` for the second arm:

```powershell
.venv/Scripts/python.exe -m showdown_vgc_agent.audit models/league_run/round_001.zip --vs damage --preview learned --battles 1000 --seed 1103 --concurrency 4 --server-port 8040 --timeout 2400 --out models/audit/preview_repeat_learned
```
