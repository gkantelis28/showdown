import logging
import pytest
from poke_env.battle import DoubleBattle, Move
from poke_env.player.battle_order import DoubleBattleOrder, SingleBattleOrder
from showdown_vgc_agent.players import StochasticMegaMixin


@pytest.mark.parametrize("existing", [(False, True), (True, False), (True, True), (False, False)])
@pytest.mark.parametrize("draw,expected", [(0.0, 1), (0.9, 0)])
def test_mega_wrapper_never_adds_a_second_mega(monkeypatch, existing, draw, expected):
    order = DoubleBattleOrder(
        SingleBattleOrder(Move("powergem", gen=9), mega=existing[0]),
        SingleBattleOrder(Move("closecombat", gen=9), mega=existing[1]))

    class Upstream:
        def choose_move(self, battle):
            return order

    class Opponent(StochasticMegaMixin, Upstream):
        pass

    battle = DoubleBattle("battle-test", "p1", logging.getLogger("test"), gen=9)
    battle._can_mega_evolve = [True, True]
    monkeypatch.setattr("showdown_vgc_agent.players.random.random", lambda: draw)
    selected = Opponent().choose_move(battle)
    assert sum(o.mega for o in (selected.first_order, selected.second_order)) == expected
    assert DoubleBattleOrder.join_orders([selected.first_order], [selected.second_order])
