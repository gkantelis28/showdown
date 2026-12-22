from poke_env.battle import Pokemon, Target

from showdown_vgc_agent.patches import apply_poke_env_patches


def test_locked_move_without_a_target_is_given_one():
    apply_poke_env_patches()
    mon = Pokemon(gen=9, species="dragonite")
    mon._add_move("outrage")

    def target(entry):
        [move] = mon.available_moves_from_request({"moves": [entry]})
        return move.request_target

    assert target({"move": "Outrage", "id": "outrage"}) == Target.NORMAL
    # Unlocked again, the request's own target wins.
    assert target({"move": "Outrage", "id": "outrage", "target": "randomNormal"}) == Target.RANDOM_NORMAL
