import logging
from unittest.mock import Mock

from poke_env.battle import DoubleBattle, Pokemon

from showdown_vgc_agent.audit import AuditPolicyPlayer, AuditSink


def test_random_preview_ablation_is_seeded_legal_and_does_not_call_policy():
    battle = DoubleBattle("battle-preview", "p1", logging.getLogger("test"), gen=9)
    battle.player_role = "p1"
    battle._teampreview = True
    for species in ["pikachu", "incineroar", "pelipper", "garchomp", "rillaboom", "kingambit"]:
        battle._team[f"p1: {species}"] = Pokemon(gen=9, species=species)
    policy = Mock()
    players = [AuditPolicyPlayer(sink=Mock(), policy=policy, preview_mode="random", preview_seed=42,
                                battle_format="gen9championsvgc2026regmc", start_listening=False)
               for _ in range(2)]
    first, second = [p.teampreview(battle) for p in players]
    assert first == second
    chosen = first.split()[1]
    assert len(chosen) == len(set(chosen)) == 4
    assert set(chosen) <= set("123456")
    assert not any(mon.selected_in_teampreview for mon in battle.team.values())
    assert not policy.mock_calls
    records = [c.args[0] for c in players[0]._sink.decision.call_args_list]
    assert [r["kind"] for r in records] == ["preview1", "preview2"]
    assert records[0]["action"] + records[1]["action"] == list(map(int, chosen))


def test_audit_sink_refuses_to_truncate_existing_recordings(tmp_path):
    import pytest

    original = tmp_path / "decisions.jsonl"
    original.write_text('{"existing": true}\n')
    with pytest.raises(FileExistsError, match="choose a fresh directory"):
        AuditSink(tmp_path)
    assert original.read_text() == '{"existing": true}\n'
