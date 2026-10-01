from types import SimpleNamespace
from poke_env.battle import Pokemon
from poke_env.player.battle_order import SingleBattleOrder, DoubleBattleOrder, PassBattleOrder
from showdown_vgc_agent.orders import numeric_switch_orders, canonical_orders


def test_digit_nickname_switch_uses_request_index_not_roster_index():
    target = Pokemon(gen=9, species="kommoo", name="5 BIG BOOMS")
    active = Pokemon(gen=9, species="metagross")
    # Request order changes as Pokémon switch; original roster order does not.
    battle = SimpleNamespace(teampreview=False,
        team={"p1: 5 BIG BOOMS": target, "p1: Metagross": active},
        last_request={"side": {"pokemon": [
            {"ident": "p1: Metagross"}, {"ident": "p1: 5 BIG BOOMS"}]}})
    original = DoubleBattleOrder(SingleBattleOrder(target), PassBattleOrder())
    sent = numeric_switch_orders(original, battle)
    assert sent.message == "/choose switch 2, pass"
    assert canonical_orders(sent) == original
