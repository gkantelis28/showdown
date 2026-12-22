"""Explain recorded battles without treating requested actions as executed actions.

    python -m showdown_vgc_agent.loss_report models/audit/r1_damage --json reports/loss.json

HP is a fraction of maximum HP (opponent HP is rounded by Showdown). Direct
damage is credited to the opposing move user, excluding recoil, residuals and
friendly fire. Move order compares selected damaging moves actually attempted
by BOTH sides; it does not estimate speed. First faint is chronological, not a
claim of a direct KO; first-faint-turn trades are reported separately. Focus
fire is an intended target and its end-of-turn outcome, not causal attribution.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

SIDES = ("policy", "opponent")
PROTECTION = {"protect", "detect", "spikyshield", "kingsshield", "banefulbunker",
              "silktrap", "burningbulwark", "obstruct", "wideguard", "quickguard",
              "matblock", "craftyshield"}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rate(count, n):
    return {"count": count, "n": n, "rate": round(count / n, 4) if n else None}


def hp_fraction(text: str) -> float | None:
    if re.fullmatch(r"0(?: fnt)?", text.strip()):
        return 0.0
    # Public HP can carry a health-bar colour suffix, e.g. 20/100r.
    match = re.match(r"^(\d+)/(\d+)[gry]?(?:\s|$)", text)
    if not match or int(match[2]) == 0:
        return None
    return int(match[1]) / int(match[2])


def move_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def is_attack(order: dict) -> bool:
    # Fixed-damage moves can have zero base power.
    return order.get("kind") == "move" and (
        order.get("category") in ("PHYSICAL", "SPECIAL")
        or ("category" not in order and bool(order.get("bp"))))


def single_foe_attack(order: dict) -> bool:
    target_kind = order.get("target_kind", "").split(" ")[0].lower()
    return is_attack(order) and order.get("target") in (1, 2) and target_kind in {
        "normal", "any", "adjacentfoe", "adjacent_foe"}


def turns_of(lines: list[str]) -> dict[int, list[list[str]]]:
    segments, current = defaultdict(list), 0
    for line in lines:
        parts = line.split("|")
        if len(parts) > 2 and parts[1] == "turn":
            current = int(parts[2])
        elif len(parts) > 1:
            segments[current].append(parts)
    return segments


def analyse_battle(battle: dict, lines: list[str], decisions: dict) -> dict:
    players = {p[2]: p[3] for line in lines if len(p := line.split("|")) > 3 and p[1] == "player"}
    policy_role = battle.get("policy_role") or next(
        (r for r, name in players.items() if name.startswith("AuditPolicy")), None)
    if policy_role not in ("p1", "p2"):
        raise ValueError(f"Cannot identify policy side in {battle['battle']}")
    roles = {policy_role: "policy", "p2" if policy_role == "p1" else "p1": "opponent"}
    side_roles = {side: role for role, side in roles.items()}
    stats = {side: Counter() for side in SIDES}
    coverage = Counter()
    # Fresh identity per switch prevents replacements inheriting chosen moves.
    active, hp, identity = {}, {}, 0
    first_faint, first_faint_turn = None, None
    first_turn_victims = set()
    examples, damage_gaps = [], []
    for turn, events in sorted(turns_of(lines).items()):
        selected, focused = {}, {}
        turn_decisions = decisions.get(turn, {})
        if turn:
            coverage["turns"] += 1
            for side in SIDES:
                stats[side]["turns"] += 1
                if turn == 1:
                    stats[side]["turn1_battles"] += 1
                decision = turn_decisions.get(side)
                if decision is None:
                    coverage[f"missing_{side}_decisions"] += 1
                    continue
                targets = []
                for pos, order in enumerate(decision["orders"][:2]):
                    slot = side_roles[side] + "ab"[pos]
                    actor = active.get(slot)
                    if is_attack(order):
                        if actor is None:
                            coverage["unmatched_attack_orders"] += 1
                            continue
                        selected[actor] = (side, order, pos)
                        stats[side]["attack_orders"] += 1
                        if single_foe_attack(order):
                            target_slot = ("p2" if slot[:2] == "p1" else "p1") + "ab"[order["target"] - 1]
                            targets.append(active.get(target_slot))
                if len(targets) == 2 and None not in targets:
                    stats[side]["two_single_target_attacks"] += 1
                    if targets[0] == targets[1]:
                        stats[side]["focus_fire"] += 1
                        focused[side] = targets[0]
        attempted, fainted, attack_sequence, protected = set(), set(), [], set()
        current_move_side, current_attack_actor = None, None
        for parts in events:
            event = parts[1]
            if event in ("switch", "drag", "replace") and len(parts) > 4:
                slot = parts[2][:3]
                if event != "replace" or slot not in active:
                    identity += 1
                    active[slot] = identity
                hp[active[slot]] = hp_fraction(parts[4])
            elif event == "swap" and len(parts) > 3:
                slot = parts[2][:3]
                other = slot[:2] + "abc"[int(parts[3])]
                active[slot], active[other] = active.get(other), active.get(slot)
            elif event == "move" and len(parts) > 3:
                slot = parts[2][:3]
                actor = active.get(slot)
                current_move_side = roles.get(slot[:2])
                chosen = selected.get(actor)
                current_attack_actor = actor if chosen and move_id(parts[3]) == chosen[1].get("move") else None
                if chosen and actor not in attempted and move_id(parts[3]) == chosen[1].get("move"):
                    attempted.add(actor)
                    attack_sequence.append(chosen[0])
                    stats[chosen[0]]["attack_attempts"] += 1
            elif event == "-activate" and len(parts) > 3:
                if (current_attack_actor is not None
                        and roles.get(parts[2][:2]) != current_move_side
                        and move_id(parts[3].removeprefix("move: ")) in PROTECTION):
                    protected.add(current_attack_actor)
            elif event in ("-damage", "-heal", "-sethp") and len(parts) > 3:
                pairs = [(parts[2], parts[3])]
                if event == "-sethp" and len(parts) > 5 and parts[4].startswith(("p1", "p2")):
                    pairs.append((parts[4], parts[5]))
                for ident, condition in pairs:
                    actor = active.get(ident[:3])
                    after = hp_fraction(condition)
                    before = hp.get(actor)
                    if event == "-damage" and not any(p.startswith("[from]") for p in parts[4:]):
                        victim = roles.get(ident[:2])
                        if actor is None or before is None or after is None or current_move_side is None:
                            coverage["unattributed_damage_events"] += 1
                            damage_gaps.append({"turn": turn, "line": "|".join(parts),
                                                "previous_hp": before, "current_hp": after,
                                                "move_side": current_move_side})
                        elif current_move_side != victim:
                            amount = max(before - after, 0)
                            stats[current_move_side]["damage_dealt"] += amount
                            if turn == 1:
                                stats[current_move_side]["turn1_damage"] += amount
                        else:
                            stats[current_move_side]["friendly_fire_damage"] += max(before - after, 0)
                    if actor is not None and after is not None:
                        hp[actor] = after
            elif event == "faint" and len(parts) > 2:
                actor = active.get(parts[2][:3])
                victim = roles[parts[2][:2]]
                if first_faint is None:
                    first_faint, first_faint_turn = victim, turn
                if turn == first_faint_turn:
                    first_turn_victims.add(victim)
                fainted.add(actor)
                if actor in selected and actor not in attempted:
                    side, order, pos = selected[actor]
                    stats[side]["koed_before_attack"] += 1
                    own = turn_decisions[side].get("own", [])
                    species = (own[pos] or {}).get("species") if len(own) > pos else None
                    examples.append({"turn": turn, "side": side, "species": species,
                                     "move": order.get("move"), "actor": parts[2]})
                if actor is not None:
                    hp[actor] = 0.0
            elif event in ("upkeep", "-weather", "win", "tie"):
                current_move_side, current_attack_actor = None, None
        for actor in protected:
            stats[selected[actor][0]]["attack_attempts_with_protect_block"] += 1
        for side, target in focused.items():
            stats[side]["focus_target_fainted"] += target in fainted
        if set(attack_sequence) == set(SIDES):
            coverage["both_sides_attempted_attacks"] += 1
            stats[attack_sequence[0]]["attacked_first"] += 1
    return {"battle": battle["battle"], "won": battle.get("won"),
            "stats": stats, "coverage": coverage, "first_faint_side": first_faint,
            "first_faint_turn": first_faint_turn,
            "first_faint_turn_sides": sorted(first_turn_victims),
            "ko_before_attack_events": examples,
            "unattributed_damage_events": damage_gaps,
            "leads": battle.get("leads"), "opponent_leads": battle.get("opponent_leads")}


def summarize(rows: list[dict]) -> dict:
    stats = {side: Counter() for side in SIDES}
    coverage = Counter()
    for row in rows:
        coverage.update(row["coverage"])
        for side in SIDES:
            stats[side].update(row["stats"][side])
    out = {"battles": len(rows), "wins": sum(r["won"] is True for r in rows),
           "ties_or_unknown": sum(r["won"] is None for r in rows), "coverage": dict(coverage)}
    out["policy_win_rate"] = round(out["wins"] / len(rows), 4) if rows else None
    for side, s in stats.items():
        out[side] = {
            "damage_per_turn": round(s["damage_dealt"] / s["turns"], 3) if s["turns"] else None,
            "turn1_damage": round(s["turn1_damage"] / s["turn1_battles"], 3) if s["turn1_battles"] else None,
            "friendly_fire_damage": round(s["friendly_fire_damage"], 3),
            "koed_before_attack_per_attack_order": rate(s["koed_before_attack"], s["attack_orders"]),
            "attack_attempts_per_attack_order": rate(s["attack_attempts"], s["attack_orders"]),
            "attack_attempts_with_protect_block": rate(s["attack_attempts_with_protect_block"], s["attack_attempts"]),
            "focus_fire": rate(s["focus_fire"], s["two_single_target_attacks"]),
            "focus_target_fainted_by_turn_end": rate(s["focus_target_fainted"], s["focus_fire"]),
        }
    out["policy_attacked_first"] = rate(stats["policy"]["attacked_first"], coverage["both_sides_attempted_attacks"])
    out["first_faint"] = {}
    for victim in SIDES:
        subset = [r for r in rows if r["first_faint_side"] == victim]
        out["first_faint"][victim] = {"battles": len(subset),
            "policy_win_rate": rate(sum(r["won"] is True for r in subset), len(subset))}
    out["first_faint"]["both_sides_fainted_on_first_faint_turn"] = sum(
        len(r["first_faint_turn_sides"]) == 2 for r in rows)
    return out


def analyse(run: Path) -> dict:
    records = load_jsonl(run / "battles.jsonl")
    if not records:
        raise ValueError(f"No completed battles recorded in {run}")
    battles = {b["battle"]: b for b in records}
    if len(battles) != len(records):
        raise ValueError(f"Duplicate battle records in {run}")
    decisions = defaultdict(lambda: defaultdict(dict))
    duplicates = 0
    for decision in load_jsonl(run / "decisions.jsonl"):
        if decision.get("kind") != "move" or decision["battle"] not in battles:
            continue
        bucket = decisions[decision["battle"]][decision["turn"]]
        duplicates += decision["side"] in bucket
        bucket[decision["side"]] = decision
    rows = [analyse_battle(battle, (run / "logs" / f"{tag}.log").read_text(encoding="utf-8").splitlines(),
                           decisions[tag]) for tag, battle in battles.items()]
    return {"schema_version": 2, "summary": summarize(rows),
            "by_result": {label: summarize([r for r in rows if r["won"] is value])
                          for label, value in (("wins", True), ("losses", False), ("ties_or_unknown", None))},
            "duplicate_move_decisions": duplicates, "per_battle": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    try:
        report = {str(d): analyse(d) for d in args.run_dirs}
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {k: v for k, v in result.items() if k != "per_battle"}
                      for name, result in report.items()}, indent=2))


if __name__ == "__main__":
    main()
