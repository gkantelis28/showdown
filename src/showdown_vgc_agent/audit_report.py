"""Summarize recorded audit battles (see audit.py) into decision metrics.

    python -m showdown_vgc_agent.audit_report models/audit/r8_heuristic \
        --model models/mc_campaign/round_008.zip --json reports/audit_r8_heuristic.json

Three kinds of evidence:

- behaviour: what each side chose (preview, targets, Protect, switches,
  Mega, Fake Out), with the scripted opponent as a reference;
- outcomes: what the simulator did with those choices (fails, immunities,
  misses, attacks blocked by Protect), parsed from the protocol logs;
- probes: counterfactual edits of recorded observations, re-scored by the
  policy. They separate "the policy never sees X" from "it sees X and
  doesn't use it", which behaviour alone cannot.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from showdown_vgc_agent import envs as E

OWN_ACTIVE = [E._GLOBAL + i * E._OWN_ACTIVE for i in range(2)]
OPP_ACTIVE = [E._GLOBAL + 2 * E._OWN_ACTIVE + i * E._OPP_ACTIVE for i in range(2)]
OPP_ROSTER = E._GLOBAL + E._ACTIVE + E.TEAM_SIZE * E._ROSTER_MON
OPP_ACTIVE_MOVES = [E.MOVE_OFFSET + 8, E.MOVE_OFFSET + 12]
# Observation v6 position block: foe a / foe b entries.
FOE_POSITION = [E.POSITION_OFFSET + (2 + i) * E._POSITION_MON for i in range(2)]
HP, IS_ACTIVE = 3, 0


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def rate(numerator, denominator):
    return {"n": denominator, "rate": round(numerator / denominator, 4) if denominator else None}


# ---------------------------------------------------------------- behaviour
def damaging_foe_moves(decision):
    """Single-target damaging moves aimed at a foe while both foes stand."""
    hp = None
    for pos, order in enumerate(decision.get("orders", [])):
        if order.get("kind") != "move" or not order.get("bp") or order.get("target") not in (1, 2):
            continue
        hp = order["foe_hp"]
        if None in hp or None in order["eff"]:
            continue
        yield pos, order


def targeting(decisions):
    stats = Counter()
    for d in decisions:
        for pos, o in damaging_foe_moves(d):
            t = o["target"] - 1
            hp, eff = o["foe_hp"], o["eff"]
            stats["attacks"] += 1
            if hp[0] != hp[1]:
                stats["hp_differs"] += 1
                stats["lower_hp"] += hp[t] < hp[1 - t]
                if abs(hp[0] - hp[1]) >= 0.5:
                    stats["hp_gap"] += 1
                    stats["hp_gap_lower"] += hp[t] < hp[1 - t]
            if eff[0] != eff[1]:
                stats["eff_differs"] += 1
                stats["higher_eff"] += eff[t] > eff[1 - t]
            if eff[t] == 0 and eff[1 - t] > 0:
                stats["into_immune"] += 1
            # A weakened foe the move hits at least neutrally, ignored for a
            # healthy one it does not hit better.
            if hp[1 - t] <= 0.25 and hp[t] >= 0.6 and eff[1 - t] >= 1 and eff[t] <= eff[1 - t]:
                stats["ignored_low_foe"] += 1
    return {
        "single_target_attacks": stats["attacks"],
        "targets_lower_hp_foe": rate(stats["lower_hp"], stats["hp_differs"]),
        "targets_lower_hp_foe_gap_50": rate(stats["hp_gap_lower"], stats["hp_gap"]),
        "targets_more_effective_foe": rate(stats["higher_eff"], stats["eff_differs"]),
        "attacks_into_immune_foe": rate(stats["into_immune"], stats["attacks"]),
        "ignores_low_hp_foe": rate(stats["ignored_low_foe"], stats["attacks"]),
    }


def move_choices(decisions):
    stats = Counter()
    by_move = Counter()
    for d in decisions:
        if d.get("kind") != "move":
            continue
        own = d["own"]
        protects = 0
        for pos, o in enumerate(d["orders"]):
            if own[pos] is None:
                continue
            stats["slot_decisions"] += 1
            kind = o.get("kind")
            if kind == "switch":
                stats["switches"] += 1
                continue
            if kind != "move":
                continue
            by_move[o["move"]] += 1
            if o.get("mega"):
                stats["megas"] += 1
            if o.get("targets_ally") and o.get("bp"):
                stats["damaging_ally_target"] += 1
            if o["protect"]:
                protects += 1
                stats["protect"] += 1
                stats["protect_repeat"] += (own[pos].get("protect_counter") or 0) > 0
            if o["move"] == "fakeout":
                stats["fakeout"] += 1
                stats["fakeout_not_first_turn"] += not own[pos]["first_turn"]
            if o["move"] == "trickroom" and "TRICK_ROOM" in d.get("field", {}).get("fields", []):
                stats["trickroom_cancels_own"] += 1
            if o["move"] == "tailwind" and "TAILWIND" in d.get("field", {}).get("own_side", []):
                stats["tailwind_while_up"] += 1
        stats["double_protect"] += protects == 2
        stats["turns"] += 1
    return {
        "slot_decisions": stats["slot_decisions"],
        "voluntary_switch": rate(stats["switches"], stats["slot_decisions"]),
        "protect": rate(stats["protect"], stats["slot_decisions"]),
        "protect_after_protect": rate(stats["protect_repeat"], stats["protect"]),
        "both_slots_protect": rate(stats["double_protect"], stats["turns"]),
        "fakeout_not_first_turn": rate(stats["fakeout_not_first_turn"], stats["fakeout"]),
        "trickroom_while_active": stats["trickroom_cancels_own"],
        "tailwind_while_active": stats["tailwind_while_up"],
        "damaging_move_at_ally": stats["damaging_ally_target"],
        "top_moves": by_move.most_common(15),
    }


def mega_usage(battles, decisions):
    first_mega = {}
    could = set()
    for d in decisions:
        if d.get("kind") != "move":
            continue
        if any(d.get("can_mega", [])):
            could.add(d["battle"])
        if any(o.get("mega") for o in d["orders"]) and d["battle"] not in first_mega:
            first_mega[d["battle"]] = d["turn"]
    turns = Counter(first_mega.values())
    return {"battles_with_mega_available": len(could),
            "battles_mega_used": rate(len(set(first_mega) & could), len(could)),
            "first_mega_turn": dict(sorted(turns.items())[:6])}


def preview(battles, decisions):
    picks = defaultdict(list)
    for d in decisions:
        if d["side"] == "policy" and d["kind"].startswith("preview"):
            picks[d["battle"]].append(d)
    lead_slots, back_slots = Counter(), Counter()
    by_team = defaultdict(list)
    win_by_lead_prob = []
    for b in battles:
        steps = picks.get(b["battle"])
        if not steps or len(steps) < 2:
            continue
        lead_slots.update(steps[0]["action"])
        back_slots.update(steps[1]["action"])
        key = tuple(sorted(m["species"] for m in b["team"]))
        by_team[key].append((frozenset(steps[0]["picked"]), frozenset(steps[0]["picked"] + steps[1]["picked"]),
                             tuple(sorted(steps[0]["opponent_preview"]))))
        win_by_lead_prob.append((steps[0]["prob"], b["won"]))
    repeated = [v for v in by_team.values() if len({x[2] for x in v}) > 1]
    same_leads = sum(len({x[0] for x in v}) == 1 for v in repeated)
    same_four = sum(len({x[1] for x in v}) == 1 for v in repeated)
    return {
        "lead_team_slot_counts": dict(sorted(lead_slots.items())),
        "back_team_slot_counts": dict(sorted(back_slots.items())),
        "teams_seen_vs_several_opponents": len(repeated),
        "identical_leads_regardless_of_opponent": rate(same_leads, len(repeated)),
        "identical_four_regardless_of_opponent": rate(same_four, len(repeated)),
        "mean_lead_confidence": round(float(np.mean([p for p, _ in win_by_lead_prob])), 3) if win_by_lead_prob else None,
    }


# ---------------------------------------------------------------- outcomes
def log_outcomes(log_dir: Path, policy_side_name: str = "AuditPolicy"):
    per_move = defaultdict(Counter)
    protect = Counter()
    for path in log_dir.glob("*.log"):
        lines = path.read_text(encoding="utf-8").splitlines()
        side = next((l.split("|")[2] for l in lines if l.startswith("|player|") and policy_side_name in l), "p1")
        current = None
        for line in lines:
            parts = line.split("|")
            if len(parts) < 3:
                continue
            tag = parts[1]
            if tag == "move":
                mine = parts[2].startswith(side)
                current = (parts[3], mine, parts[2][:3])
                if mine:
                    per_move[parts[3]]["uses"] += 1
                    if parts[3] in {"Protect", "Detect", "Spiky Shield", "King's Shield", "Baneful Bunker",
                                    "Silk Trap", "Burning Bulwark", "Obstruct"}:
                        protect["uses"] += 1
                continue
            if current is None or tag in {"turn", "upkeep", "switch", "drag"}:
                if tag == "turn":
                    current = None
                continue
            name, mine, user = current
            if tag == "-fail" and mine and parts[2].startswith(side):
                per_move[name]["fail"] += 1
                if name in {"Protect", "Detect"}:
                    protect["failed"] += 1
            elif tag == "-immune" and mine:
                per_move[name]["immune"] += 1
            elif tag == "-miss" and mine:
                per_move[name]["miss"] += 1
            elif tag == "-activate" and ("move: Protect" in line or "move: Detect" in line):
                if mine:
                    per_move[name]["blocked_by_protect"] += 1
                elif parts[2].startswith(side):
                    protect["blocked_attacks"] += 1
            elif tag == "-singleturn" and mine and name in {"Protect", "Detect"}:
                protect["succeeded"] += 1
    wasted = {m: dict(c) for m, c in per_move.items()
              if c["fail"] + c["immune"] + c["blocked_by_protect"] > 0}
    total = Counter()
    for c in per_move.values():
        total.update(c)
    return {
        "move_uses": total["uses"],
        "failed": rate(total["fail"], total["uses"]),
        "no_effect_immune": rate(total["immune"], total["uses"]),
        "missed": rate(total["miss"], total["uses"]),
        "blocked_by_protect": rate(total["blocked_by_protect"], total["uses"]),
        "protect": dict(protect),
        "worst_moves": sorted(wasted.items(), key=lambda kv: -(kv[1].get("fail", 0) + kv[1].get("immune", 0)))[:12],
    }


# ---------------------------------------------------------------- probes
def mirror_slot_action(a: int) -> int:
    if a < 7:
        return a
    base, t = a - (a - 7) % 5, (a - 7) % 5
    return base + {3: 4, 4: 3}.get(t, t)


_MIRROR = np.array([mirror_slot_action(a) for a in range(47)])


def mirror_observation(obs):
    o = obs.copy()
    a, b = OPP_ACTIVE
    o[a:a + E._OPP_ACTIVE], o[b:b + E._OPP_ACTIVE] = obs[b:b + E._OPP_ACTIVE], obs[a:a + E._OPP_ACTIVE]
    for start in OWN_ACTIVE:
        for k in range(4):
            e = start + k * E._MOVE_SLOT + E.N_MOVE_PROPS
            o[e], o[e + 1] = obs[e + 1], obs[e]
    a, b = OPP_ACTIVE_MOVES
    o[a:a + 4], o[b:b + 4] = obs[b:b + 4], obs[a:a + 4]
    if len(obs) > E.OBSERVATION_SIZE:
        a, b = FOE_POSITION
        n = E._POSITION_MON
        o[a:a + n], o[b:b + n] = obs[b:b + n], obs[a:a + n]
    return o


def mirror_joint(action: int) -> int:
    x, y = divmod(action, 47)
    return _MIRROR[x] * 47 + _MIRROR[y]


def probes(model_path: Path, run_dir: Path, decisions, sample=1500, seed=0):
    import torch
    from sb3_contrib import MaskablePPO

    policy = MaskablePPO.load(model_path, device="cpu").policy
    policy.set_training_mode(False)
    data = np.load(run_dir / "observations.npz")
    index = {i: n for n, i in enumerate(data["ids"])}
    n_actions = policy.action_space.n

    def argmax(obs_batch, masks):
        with torch.no_grad():
            t, _ = policy.obs_to_tensor(obs_batch)
            dist = policy.get_distribution(t, action_masks=masks)
            return dist.distribution.probs.argmax(dim=1).cpu().numpy()

    def unpack(i):
        return np.unpackbits(data["masks"][i])[:n_actions].astype(bool)

    rng = random.Random(seed)
    candidates = []
    for d in decisions:
        if d["side"] != "policy" or d["kind"] != "move" or d["id"] not in index:
            continue
        if any(True for _ in damaging_foe_moves(d)):
            candidates.append(d)
    rng.shuffle(candidates)
    candidates = candidates[:sample]
    rows = [index[d["id"]] for d in candidates]
    obs = data["obs"][rows]
    masks = np.stack([unpack(i) for i in rows])
    base = argmax(obs, masks)
    recorded = np.array([d["action"][0] * 47 + d["action"][1] for d in candidates])

    # Swap the two active foes' hp in the opponent roster block.
    swapped = obs.copy()
    for n in range(len(obs)):
        slots = [OPP_ROSTER + s * E._ROSTER_MON for s in range(E.TEAM_SIZE)
                 if obs[n, OPP_ROSTER + s * E._ROSTER_MON + IS_ACTIVE] > 0.5]
        if len(slots) == 2:
            swapped[n, slots[0] + HP], swapped[n, slots[1] + HP] = obs[n, slots[1] + HP], obs[n, slots[0] + HP]
        if obs.shape[1] > E.OBSERVATION_SIZE:
            a, b = FOE_POSITION[0] + 1, FOE_POSITION[1] + 1
            swapped[n, a], swapped[n, b] = obs[n, b], obs[n, a]
    hp_after = argmax(swapped, masks)

    def targets(action):
        return [((a - 7) % 5) - 2 if a >= 7 else None for a in divmod(int(action), 47)]

    changed_target = sum(targets(x) != targets(y) for x, y in zip(base, hp_after))
    follows_hp = Counter()
    for d, before, after in zip(candidates, base, hp_after):
        for pos, o in damaging_foe_moves(d):
            hp = o["foe_hp"]
            if abs(hp[0] - hp[1]) < 0.5:
                continue
            low = 1 if hp[0] < hp[1] else 2
            follows_hp["n"] += 1
            follows_hp["before_low"] += targets(before)[pos] == low
            # After the swap the low-hp foe is the other one.
            follows_hp["after_low"] += targets(after)[pos] == 3 - low
    # Mirror foe positions: an equivalent state; targets should mirror too.
    mirrored = np.stack([mirror_observation(o) for o in obs])
    mirrored_masks = np.stack([m.reshape(47, 47)[np.ix_(np.argsort(_MIRROR), np.argsort(_MIRROR))].ravel()
                               for m in masks])
    mirror_after = argmax(mirrored, mirrored_masks)
    consistent = sum(int(mirror_joint(int(b))) == int(a) for b, a in zip(base, mirror_after))
    return {
        "states": len(candidates),
        "argmax_matches_recorded": rate(int((base == recorded).sum()), len(candidates)),
        "hp_swap_changes_any_target": rate(changed_target, len(candidates)),
        "hp_gap_50_targets_low_foe_before": rate(follows_hp["before_low"], follows_hp["n"]),
        "hp_gap_50_targets_low_foe_after_swap": rate(follows_hp["after_low"], follows_hp["n"]),
        "mirror_consistent_joint_action": rate(consistent, len(candidates)),
    }


def preview_probe(model_path: Path, run_dir: Path, decisions, seed=0):
    """Replace the opponent's previewed six with another battle's and see
    whether the chosen leads change at all."""
    import torch
    from sb3_contrib import MaskablePPO

    policy = MaskablePPO.load(model_path, device="cpu").policy
    data = np.load(run_dir / "observations.npz")
    index = {i: n for n, i in enumerate(data["ids"])}
    n_actions = policy.action_space.n
    first = [d for d in decisions if d["side"] == "policy" and d["kind"] == "preview1" and d["id"] in index]
    rows = [index[d["id"]] for d in first]
    obs = data["obs"][rows]
    masks = np.stack([np.unpackbits(data["masks"][i])[:n_actions].astype(bool) for i in rows])
    rng = np.random.default_rng(seed)
    donors = rng.permutation(len(rows))
    swapped = obs.copy()
    end = OPP_ROSTER + E.TEAM_SIZE * E._ROSTER_MON
    swapped[:, OPP_ROSTER:end] = obs[donors, OPP_ROSTER:end]
    with torch.no_grad():
        def argmax(o):
            t, _ = policy.obs_to_tensor(o)
            return policy.get_distribution(t, action_masks=masks).distribution.probs.argmax(1).cpu().numpy()
        before, after = argmax(obs), argmax(swapped)
    same_set = sum(set(divmod(int(a), 47)) == set(divmod(int(b), 47)) for a, b in zip(before, after))
    return {"previews": len(rows), "leads_unchanged_with_other_opponent": rate(same_set, len(rows))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    battles = load_jsonl(args.run_dir / "battles.jsonl")
    decisions = load_jsonl(args.run_dir / "decisions.jsonl")
    policy = [d for d in decisions if d["side"] == "policy"]
    opponent = [d for d in decisions if d["side"] == "opponent"]
    report = {
        "battles": len(battles),
        "win_rate": round(sum(b["won"] is True for b in battles) / max(len(battles), 1), 4),
        "mean_turns": round(float(np.mean([b["turns"] for b in battles])), 2),
        "preview": preview(battles, policy),
        "targeting": {"policy": targeting(policy), "opponent_reference": targeting(opponent)},
        "moves": {"policy": move_choices(policy), "opponent_reference": move_choices(opponent)},
        "mega": {"policy": mega_usage(battles, policy)},
        "outcomes": log_outcomes(args.run_dir / "logs"),
    }
    if args.model:
        report["probes"] = probes(args.model, args.run_dir, decisions)
        report["preview_probe"] = preview_probe(args.model, args.run_dir, decisions)
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
