"""Evaluation only: audit a model with the damage check switched on.

Same arguments as `python -m showdown_vgc_agent.audit`; see
showdown_vgc_agent/damage_check.py for what the check does.
"""
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

from showdown_vgc_agent import audit, damage as D
from showdown_vgc_agent.damage_check import action_probabilities, checked_action
from showdown_vgc_agent.joint_actions import decode_action

counts = Counter()


class RerankPlayer(audit.AuditPolicyPlayer):
    def _choose(self, battle, observation, mask, kind):
        action, record = super()._choose(battle, observation, mask, kind)
        if kind != "move":
            return action, record
        counts["move_turns"] += 1
        probs = action_probabilities(self._policy, observation, mask)
        best, options = checked_action(battle, probs, action)
        counts["turns_with_alternatives"] += options > 1
        if best != action:
            counts["changed_turns"] += 1
            record.update(policy_action=[int(a) for a in decode_action(action)],
                          action=[int(a) for a in decode_action(best)], prob=round(float(probs[best]), 4))
        return best, record


if __name__ == "__main__":
    audit.AuditPolicyPlayer = RerankPlayer
    asyncio.run(audit.main())
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    result = dict(counts, calculator_failures=D.failures)
    (out / "rule_counts.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)
