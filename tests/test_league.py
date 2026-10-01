from showdown_vgc_agent.league import decide, one_sided_worse


def scores(heuristic, max_damage, n=1000):
    return {"heuristic": {"wins": heuristic, "finished": n}, "max_damage": {"wins": max_damage, "finished": n}}


def test_promotion_needs_a_clear_head_to_head_win_and_no_scripted_regression():
    champion = scores(470, 670)
    assert decide(560, 1000, scores(475, 665), champion) == "promote"
    assert decide(520, 1000, scores(475, 665), champion) == "keep_training"  # lower bound below 50%
    assert decide(560, 1000, scores(420, 665), champion) == "keep_training"  # heuristic regressed
    assert decide(440, 1000, scores(480, 680), champion) == "rollback"


def test_one_sided_regression_test():
    assert one_sided_worse(420, 1000, 470, 1000)
    assert not one_sided_worse(460, 1000, 470, 1000)
    assert not one_sided_worse(500, 1000, 470, 1000)
