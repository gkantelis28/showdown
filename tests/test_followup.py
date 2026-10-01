from showdown_vgc_agent.followup import aggregate, select_checkpoint


def test_aggregation_weights_games_and_ranking_ignores_sampled_scores():
    combined = aggregate([dict(wins=1, finished=2), dict(wins=2, finished=8)])
    assert combined["win_rate"] == 0.3
    assert combined["wilson_95"][0] < 0.3 < combined["wilson_95"][1]
    def result(heuristic, damage, sampled):
        return {"heuristic/deterministic": {"win_rate": heuristic},
                "max_damage/deterministic": {"win_rate": damage},
                "heuristic/sampled": {"win_rate": sampled}}
    candidates = {"a": result(.4, .5, 1), "b": result(.4, .6, 0), "c": result(.3, .9, 1)}
    assert select_checkpoint(candidates) == "b"
