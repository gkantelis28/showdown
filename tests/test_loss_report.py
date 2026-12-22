import json

import pytest

from showdown_vgc_agent.loss_report import analyse, analyse_battle, hp_fraction, summarize


START = """|player|p1|AuditPolicy test
|player|p2|Opponent test
|switch|p1a: A|A, L50|100/100
|switch|p1b: B|B, L50|100/100
|switch|p2a: C|C, L50|100/100
|switch|p2b: D|D, L50|100/100
"""


def attack(move="tackle", target=1, **kw):
    return {"kind": "move", "move": move, "category": "PHYSICAL", "bp": 40,
            "target": target, "target_kind": "NORMAL (target) object", **kw}


def status(move="protect"):
    return attack(move, category="STATUS", bp=0)


def record(policy, opponent):
    return {"policy": {"orders": policy}, "opponent": {"orders": opponent}}


def battle(events, decisions, start=START, **kw):
    return analyse_battle({"battle": "test", "won": False, **kw},
                          (start + events).splitlines(), decisions)


def test_damage_tracks_healing_sethp_switches_and_recoil_without_crediting_friendly_fire():
    row = battle("""|turn|1
|move|p1a: A|Tackle|p2a: C
|-damage|p2a: C|50/100
|-heal|p2a: C|80/100|[from] item: Sitrus Berry
|move|p1b: B|Tackle|p2a: C
|-damage|p2a: C|30/100
|-damage|p1b: B|90/100|[from] recoil
|-sethp|p1a: A|50/100|p2b: D|50/100|[from] move: Pain Split
|turn|2
|move|p2a: C|Tackle|p1a: A
|-damage|p1a: A|25/100
|switch|p2a: E|E, L50|70/100
|move|p1a: A|Earthquake|p2a: E
|-damage|p2a: E|20/100
|-damage|p1b: B|50/100
""", {1: record([attack(), attack()], [status(), status()]),
       2: record([attack("earthquake"), status()], [attack(), status()])})
    assert row["stats"]["policy"]["damage_dealt"] == pytest.approx(1.5)
    assert row["stats"]["opponent"]["damage_dealt"] == pytest.approx(.25)
    assert row["stats"]["policy"]["friendly_fire_damage"] == pytest.approx(.4)


def test_only_selected_attackers_can_be_koed_before_attacking_and_fixed_damage_counts():
    row = battle("""|turn|1
|move|p2a: C|Earthquake|p1a: A
|-damage|p1a: A|0 fnt
|-damage|p1b: B|0 fnt
|faint|p1a: A
|faint|p1b: B
|switch|p1b: E|E, L50|100/100
|-damage|p1b: E|0 fnt|[from] Spikes
|faint|p1b: E
""", {1: record([status(), attack("seismictoss", bp=0)], [attack("earthquake"), status()])})
    assert row["stats"]["policy"]["attack_orders"] == 1
    assert row["stats"]["policy"]["koed_before_attack"] == 1
    assert row["ko_before_attack_events"][0]["actor"] == "p1b: B"
    assert row["coverage"]["both_sides_attempted_attacks"] == 0


def test_first_attack_ignores_status_and_requires_both_sides_and_counts_failed_attempts():
    row = battle("""|turn|1
|move|p1b: B|Protect|p1b: B
|move|p2a: C|Tackle|p1a: A
|move|p1a: A|Tackle|p2a: C|[still]
|-fail|p1a: A
|turn|2
|move|p1a: A|Tackle|p2a: C
|cant|p2a: C|flinch
""", {1: record([attack(), status()], [attack(), status()]),
       2: record([attack(), status()], [attack(), status()])})
    report = summarize([row])
    assert report["policy_attacked_first"] == {"count": 0, "n": 1, "rate": 0.0}
    assert row["stats"]["policy"]["attack_attempts"] == 2


def test_focus_fire_excludes_spread_and_does_not_credit_replacement_faints():
    row = battle("""|turn|1
|switch|p2a: E|E, L50|100/100
|move|p1a: A|Tackle|p2a: E
|move|p1b: B|Tackle|p2a: E
|-damage|p2a: E|0 fnt
|faint|p2a: E
|turn|2
|move|p1a: A|Earthquake|p2b: D
|move|p1b: B|Tackle|p2b: D
""", {1: record([attack(), attack()], [status(), status()]),
       2: record([attack("earthquake", 2, target_kind="ALL_ADJACENT (target) object"), attack(target=2)],
                 [status(), status()])})
    s = row["stats"]["policy"]
    assert s["two_single_target_attacks"] == 1
    assert s["focus_fire"] == 1
    assert s["focus_target_fainted"] == 0


def test_swapped_slots_retain_selected_attacker_identity_and_p2_policy_is_supported():
    row = battle("""|turn|1
|swap|p2a: C|1|[from] move: Ally Switch
|move|p2b: C|Tackle|p1a: A
|-damage|p2b: C|0 fnt|[from] recoil
|faint|p2b: C
|-damage|p2a: D|0 fnt|[from] psn
|faint|p2a: D
""", {1: record([attack(), status()], [status(), status()])}, policy_role="p2")
    assert row["stats"]["policy"]["attack_attempts"] == 1
    assert row["stats"]["policy"]["koed_before_attack"] == 0
    assert row["first_faint_side"] == "policy"


def test_first_faint_turn_trade_is_reported_separately():
    row = battle("""|turn|1
|move|p1a: A|Tackle|p2a: C
|-damage|p2a: C|0 fnt
|faint|p2a: C
|-damage|p1a: A|0 fnt|[from] recoil
|faint|p1a: A
""", {1: record([attack(), status()], [attack(), status()])}, won=True)
    report = summarize([row])
    assert report["first_faint"]["opponent"]["policy_win_rate"]["rate"] == 1
    assert report["first_faint"]["both_sides_fainted_on_first_faint_turn"] == 1


def test_focus_target_ko_and_failed_attack_are_separate_from_move_order():
    row = battle("""|turn|1
|move|p1a: A|Tackle|p2a: C
|-damage|p2a: C|0 fnt
|faint|p2a: C
|move|p1b: B|Tackle|p2b: D
""", {1: record([attack(), attack()], [attack(), status()])})
    assert row["stats"]["policy"]["focus_target_fainted"] == 1
    assert row["stats"]["opponent"]["koed_before_attack"] == 1
    assert row["coverage"]["both_sides_attempted_attacks"] == 0


def test_protect_blocks_are_per_attempt_even_when_two_spread_targets_block():
    row = battle("""|turn|1
|move|p2a: C|Protect|p2a: C
|move|p2b: D|Protect|p2b: D
|move|p1a: A|Earthquake|p2a: C
|-activate|p2a: C|move: Protect
|-activate|p2b: D|move: Protect
|move|p1b: B|Tackle|p2b: D
|-damage|p2b: D|80/100
""", {1: record([attack("earthquake", target_kind="ALL_ADJACENT"), attack()], [status(), status()])})
    metric = summarize([row])["policy"]["attack_attempts_with_protect_block"]
    assert metric == {"count": 1, "n": 2, "rate": .5}


def test_missing_decisions_are_visible_and_zero_denominators_are_not_zero_rates():
    row = battle("|turn|1\n|move|p1a: A|Tackle|p2a: C\n", {})
    report = summarize([row])
    assert report["coverage"]["missing_policy_decisions"] == 1
    assert report["policy"]["focus_fire"]["rate"] is None
    assert summarize([])["policy_win_rate"] is None


@pytest.mark.parametrize("text,expected", [("0 fnt", 0), ("0/100", 0), ("25/100 brn", .25),
                                            ("20/100r", .2), ("50/100g", .5), ("30/100y par", .3),
                                            ("100/0", None), ("garbage", None)])
def test_hp(text, expected):
    assert hp_fraction(text) == expected


def test_empty_run_fails_clearly(tmp_path):
    (tmp_path / "battles.jsonl").write_text("")
    with pytest.raises(ValueError, match="No completed battles"):
        analyse(tmp_path)


def test_force_switch_does_not_replace_move_record_and_incomplete_battles_are_excluded(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/test.log").write_text(START + "|turn|1\n|faint|p1a: A\n")
    (tmp_path / "battles.jsonl").write_text(json.dumps({"battle": "test", "won": False}))
    decisions = [
        {"battle": "test", "side": "policy", "turn": 1, "kind": "move", "orders": [attack(), status()]},
        {"battle": "test", "side": "policy", "turn": 1, "kind": "force_switch", "orders": [{"kind": "switch"}]},
        {"battle": "unfinished", "side": "policy", "turn": 1, "kind": "move", "orders": [attack()]},
    ]
    (tmp_path / "decisions.jsonl").write_text("\n".join(map(json.dumps, decisions)))
    report = analyse(tmp_path)
    assert report["summary"]["battles"] == 1
    assert report["summary"]["policy"]["koed_before_attack_per_attack_order"]["count"] == 1
    assert report["duplicate_move_decisions"] == 0

    # A retried normal request supersedes the first choice; force-switch
    # requests still must not enter that selection.
    decisions.append({"battle": "test", "side": "policy", "turn": 1,
                      "kind": "move", "orders": [status(), status()]})
    (tmp_path / "decisions.jsonl").write_text("\n".join(map(json.dumps, decisions)))
    report = analyse(tmp_path)
    assert report["duplicate_move_decisions"] == 1
    assert report["summary"]["policy"]["koed_before_attack_per_attack_order"]["n"] == 0
