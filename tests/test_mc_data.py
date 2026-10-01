from poke_env.battle import Move, Pokemon
from poke_env.data import to_id_str
from poke_env.teambuilder import Teambuilder

from showdown_vgc_agent.team_pool import load_pool_records, roster_key
from showdown_vgc_agent.vocab import ITEM_TO_IDX, ABILITY_TO_IDX, MOVE_TO_IDX, move_properties


def test_champions_move_data_is_used():
    assert Move("appleacid", gen=9).base_power == 90
    assert Move("banefulbunker", gen=9).max_pp == 8  # base PP 5, with PP Ups
    assert max(move_properties(Move("explosion", gen=9))) <= 1
    mon = Pokemon(gen=9, species="beedrill")
    mon._add_move("uturn")
    assert "uturn" in mon.moves  # false isZ fields must not erase ordinary moves


def test_z_mega_stones_use_the_correct_form():
    from showdown_vgc_agent.patches import apply_poke_env_patches
    from poke_env.data import GenData
    apply_poke_env_patches()
    for species, stone in [("garchomp", "Garchompite Z"), ("lucario", "Lucarionite Z"), ("absol", "Absolite Z")]:
        mon = Pokemon(gen=9, species=species)
        mon.mega_evolve(stone)
        assert mon.base_stats == GenData.from_gen(9).pokedex[species + "megaz"]["baseStats"]


def test_pool_vocab_and_roster_holdout():
    train = load_pool_records("train")
    evaluation = load_pool_records("eval")
    assert {roster_key(t) for t, _ in train}.isdisjoint(roster_key(t) for t, _ in evaluation)
    assert train and evaluation
    for text, _ in train + evaluation:
        for mon in Teambuilder.parse_showdown_team(text):
            assert not mon.item or to_id_str(mon.item) in ITEM_TO_IDX
            assert not mon.ability or to_id_str(mon.ability) in ABILITY_TO_IDX
            assert all(to_id_str(m) in MOVE_TO_IDX for m in mon.moves)
