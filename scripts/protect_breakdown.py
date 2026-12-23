"""Break down Protect exposure in an audit run. Usage: python scripts/protect_breakdown.py RUN_DIR"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from showdown_vgc_agent.loss_report import PROTECTION, is_attack, move_id, turns_of

run = Path(sys.argv[1])
battles = {b["battle"]: b for b in map(json.loads, open(run / "battles.jsonl", encoding="utf-8"))}
dec = defaultdict(dict)
for line in open(run / "decisions.jsonl", encoding="utf-8"):
    d = json.loads(line)
    if d["kind"] == "move":
        dec[(d["battle"], d["turn"])][d["side"]] = d

SPREAD = {"all_adjacent_foes", "all_adjacent", "alladjacentfoes", "alladjacent"}
use = defaultdict(Counter)      # per side: slot-turns, protect chosen, by turn bucket
shield = defaultdict(Counter)   # conditional on attacker facing a foe that Protected
blocked = Counter()

for tag, b in battles.items():
    lines = (run / "logs" / f"{tag}.log").read_text(encoding="utf-8").splitlines()
    me = b.get("policy_role") or next(
        p[2] for x in lines if len(p := x.split("|")) > 3 and p[1] == "player" and p[3].startswith("AuditPolicy"))
    role = {me: "policy", ("p2" if me == "p1" else "p1"): "opponent"}
    side_of = {v: k for k, v in role.items()}
    for turn, events in sorted(turns_of(lines).items()):
        if not turn:
            continue
        ds = dec.get((tag, turn), {})
        for side, d in ds.items():
            for pos, o in enumerate(d["orders"][:2]):
                own = d["own"][pos]
                if own is None or o.get("kind") != "move":
                    continue
                use[side]["moves"] += 1
                use[side]["protect"] += o["move"] in PROTECTION
                if turn == 1:
                    use[side]["t1_moves"] += 1
                    use[side]["t1_protect"] += o["move"] in PROTECTION
        # Which slots put up a protection move this turn (from the protocol).
        up = set()
        for p in events:
            if p[1] == "-singleturn" and len(p) > 3 and move_id(p[3].removeprefix("move: ")) in PROTECTION:
                up.add(p[2][:3])
        current = None
        hit = set()
        for p in events:
            if p[1] == "move" and len(p) > 3:
                current = p[2][:3]
            elif (p[1] == "-activate" and len(p) > 3 and current
                  and move_id(p[3].removeprefix("move: ")) in PROTECTION
                  and p[2][:2] != current[:2]):
                hit.add((current, p[2][:3]))
        for attacker, target in hit:
            side = role[attacker[:2]]
            d = ds.get(side)
            pos = "ab".index(attacker[2])
            if not d:
                continue
            o = d["orders"][pos]
            if not is_attack(o):
                continue
            kind = o.get("target_kind", "").split(" ")[0].lower()
            spread = kind in SPREAD
            blocked[side, "total"] += 1
            blocked[side, "spread" if spread else "single"] += 1
            own = d["own"][pos]
            foes = d["foe"]
            other = 1 - "ab".index(target[2])
            if not spread:
                if foes[other] is None or foes[other]["hp"] <= 0:
                    blocked[side, "single_no_other_foe"] += 1
                else:
                    blocked[side, "single_other_foe_present"] += 1
            prev = dec.get((tag, turn - 1), {})
            foe_side = "opponent" if side == "policy" else "policy"
            slot = "ab".index(target[2])
            t = foes[slot]
            if t is not None:
                blocked[side, "target_protect_counter>0"] += t["protect_counter"] > 0
                blocked[side, "target_first_turn"] += bool(t["first_turn"])
        # Given a foe Protected, how often did each attacking order run into it?
        for side in ("policy", "opponent"):
            d = ds.get(side)
            if not d:
                continue
            foe_prefix = side_of["opponent" if side == "policy" else "policy"]
            shielded = {s for s in up if s.startswith(foe_prefix)}
            if len(shielded) != 1:
                continue
            s = next(iter(shielded))
            for pos, o in enumerate(d["orders"][:2]):
                if d["own"][pos] is None or not is_attack(o) or o.get("target") not in (1, 2):
                    continue
                other = d["foe"][1 - "ab".index(s[2])]
                if other is None or other["hp"] <= 0:
                    continue
                shield[side]["single_attacks_one_foe_protecting"] += 1
                shield[side]["chose_protector"] += o["target"] - 1 == "ab".index(s[2])

for side in ("policy", "opponent"):
    u, s = use[side], shield[side]
    print(side)
    print(f"  Protect share of moves: {u['protect']}/{u['moves']} = {u['protect']/u['moves']:.1%}")
    print(f"  turn 1: {u['t1_protect']}/{u['t1_moves']} = {u['t1_protect']/u['t1_moves']:.1%}")
    print("  blocked:", {k[1]: v for k, v in blocked.items() if k[0] == side})
    n = s["single_attacks_one_foe_protecting"]
    print(f"  one foe shielding, single-target attacks aimed at the shield: {s['chose_protector']}/{n} = {s['chose_protector']/max(n,1):.1%}")
