"""Evaluation only: audit a model with a forced-Protect rule.

Same arguments as `python -m showdown_vgc_agent.audit`. On a move turn, an
active Pokemon that a foe could knock out (DamagePlayer's trigger: at least the
maximum damage roll), and that did not just use a protection move, must use one
if legal. The policy still chooses everything else from the restricted actions.
"""
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

from showdown_vgc_agent import audit, damage as D
from showdown_vgc_agent.joint_actions import SLOT_ACTIONS
from showdown_vgc_agent.loss_report import PROTECTION

# Guards like Wide Guard do not stop a single-target knockout.
SELF_PROTECT = PROTECTION - {"wideguard", "quickguard", "matblock", "craftyshield"}
counts = Counter()


def threatened(battle):
    """Slots whose Pokemon a foe could knock out this turn."""
    slots = []
    with D.filled_stats(battle):
        for pos, mon in enumerate(battle.active_pokemon):
            if mon is None or mon.fainted or mon.protect_counter:
                continue
            threat = max((D.ko_score(D.hit(battle, foe, mon, m), mon.current_hp_fraction)
                          for foe in battle.opponent_active_pokemon if foe is not None and not foe.fainted
                          for m in D.threat_moves(foe)), default=0.0)
            if threat >= 0.5:
                slots.append(pos)
    return slots


def restrict(mask, pos, moves):
    """Keep only joint actions in which slot `pos` uses a protection move."""
    keep = [a for a in range(7, SLOT_ACTIONS)
            if (i := (a - 7) % 20 // 5) < len(moves) and moves[i].id in SELF_PROTECT]
    grid = mask.reshape(SLOT_ACTIONS, SLOT_ACTIONS)
    out = grid & False
    if pos == 0:
        out[keep, :] = grid[keep, :]
    else:
        out[:, keep] = grid[:, keep]
    return out.ravel()


class ProtectRulePlayer(audit.AuditPolicyPlayer):
    def _choose(self, battle, observation, mask, kind):
        forced = []
        if kind == "move":
            counts["move_turns"] += 1
            for pos in threatened(battle):
                counts["threatened_slots"] += 1
                restricted = restrict(mask, pos, list(battle.active_pokemon[pos].moves.values())[:4])
                if restricted.any():
                    mask, forced = restricted, forced + [pos]
            counts["forced_slots"] += len(forced)
        action, record = super()._choose(battle, observation, mask, kind)
        record["forced_protect"] = forced
        return action, record


if __name__ == "__main__":
    audit.AuditPolicyPlayer = ProtectRulePlayer
    asyncio.run(audit.main())
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    result = dict(counts, calculator_failures=D.failures)
    (out / "rule_counts.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)
