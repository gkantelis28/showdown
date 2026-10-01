"""Serialize switches by server request position, never ambiguous nicknames."""
from poke_env.battle import Pokemon
from poke_env.player.battle_order import DoubleBattleOrder, SingleBattleOrder


class RequestSwitchOrder(SingleBattleOrder):
    def __init__(self, pokemon, slot):
        super().__init__(pokemon)
        self.slot = slot

    @property
    def message(self):
        return f"/choose switch {self.slot}"


def numeric_switch_orders(order, battle):
    if battle.teampreview or not isinstance(order, DoubleBattleOrder):
        return order

    def convert(sub):
        if not isinstance(sub.order, Pokemon):
            return sub
        for slot, entry in enumerate(battle.last_request["side"]["pokemon"], 1):
            if battle.team.get(entry["ident"]) is sub.order:
                return RequestSwitchOrder(sub.order, slot)
        raise ValueError("Switch target absent from the current server request")

    return DoubleBattleOrder(convert(order.first_order), convert(order.second_order))


def canonical_orders(order):
    """poke-env's validator compares names; retain its internal object API."""
    if not isinstance(order, DoubleBattleOrder):
        return order
    def convert(sub):
        return SingleBattleOrder(sub.order) if isinstance(sub, RequestSwitchOrder) else sub
    return DoubleBattleOrder(convert(order.first_order), convert(order.second_order))
