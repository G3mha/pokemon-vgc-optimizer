import numpy as np
import pandas as pd
import pytest

from vgc import data, pipeline


def test_recommender_rejects_bad_requests(synthetic):
    df, names, _ = synthetic(1500)
    vocab, model = pipeline.fit(df, "bradley_terry")
    rec = pipeline.Recommender(df, vocab, model, min_games=1, min_support=0)
    with pytest.raises(ValueError, match="Did you mean P1"):
        rec.recommend(lock=["P1x"])
    with pytest.raises(ValueError, match="both locked and excluded"):
        rec.recommend(lock=["P1"], exclude=["P1"])
    team = rec.recommend(lock=["P3"], exclude=["P0"], n=1)[0]
    assert "P3" in team["team"] and "P0" not in team["team"] and len(set(team["team"])) == 6
    assert 0 < team["win_rate_vs_field"] < 1


def test_recommendations_rest_on_similar_teams(synthetic):
    df, names, _ = synthetic(1500)
    core = df.iloc[:40].copy()  # a team many players brought
    core[data.P1] = ["P1", "P2", "P3", "P4", "P5", "P6"]
    core["p1_player"] = [f"fan{i}" for i in range(40)]
    df = pd.concat([df, core], ignore_index=True)
    vocab, model = pipeline.fit(df, "bradley_terry")
    rec = pipeline.Recommender(df, vocab, model, min_games=1, min_support=25)
    for team in rec.recommend(n=3):
        assert team["similar_players"] >= 25
    with pytest.raises(ValueError, match="lower --min-support"):
        pipeline.Recommender(df, vocab, model, min_games=1, min_support=10_000).recommend()


def test_one_player_replaying_a_team_counts_once(synthetic):
    df, names, _ = synthetic(1500)
    core = df.iloc[:40].copy()
    core[data.P1] = ["P1", "P2", "P3", "P4", "P5", "P6"]
    core["p1_player"] = "grinder"
    df = pd.concat([df, core], ignore_index=True)
    vocab, model = pipeline.fit(df, "bradley_terry")
    rec = pipeline.Recommender(df, vocab, model, min_games=1)
    six = ["P1", "P2", "P3", "P4", "P5", "P6"]
    support = rec.support(vocab.encode(np.array([six])))[0]
    names_, _, who = pipeline.appearances(df)
    similar = np.isin(names_, six).sum(1) >= pipeline.SIMILAR
    assert support == len(set(who[similar]))
    assert similar.sum() - support >= 39  # the grinder's 40 copies count as one player


def test_evaluate_reports_when_no_team_meets_the_rules(synthetic):
    df, _, _ = synthetic(200)  # too few games for six species to reach MIN_GAMES
    info, scores, picks = pipeline.evaluate(df, "matchup")
    assert len(scores) == 6 and scores.log_loss.notna().all()
    assert picks.team.str.startswith("none:").all()


def test_seed_check_pairs_each_player_split_with_a_same_size_control(synthetic):
    df, _, _ = synthetic(1500)
    check = pipeline.seed_check(df, range(2))
    assert len(check) == 2 * 2 * 3  # seeds x (player, control) x non-baseline models
    sizes = check.groupby(["seed", "split"]).train_matches.first().unstack()
    assert (sizes.player == sizes.control).all()
    assert check.gain.notna().all() and set(check.model) == {"bradley_terry", "synergy", "siamese"}
