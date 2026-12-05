import numpy as np
import pandas as pd
import pytest

from vgc import data


def test_species_keeps_hyphenated_names_and_forms():
    assert data.species("Chi-Yu, L50") == "Chi-Yu"
    assert data.species("Ogerpon-Hearthflame, L50, F") == "Ogerpon-Hearthflame"
    assert data.species("Urshifu-*, L50, M") == "Urshifu"  # form hidden at team preview
    assert data.species("Tatsugiri-Droopy, L50") == "Tatsugiri"  # cosmetic
    assert data.species("Vivillon-Fancy, L50, M") == "Vivillon"
    assert data.species("Rotom-Wash, L50") == "Rotom-Wash"


def test_base_species_for_species_clause():
    known = data.load_species_list()
    assert data.base_species("Ogerpon-Hearthflame", known) == "Ogerpon"
    assert data.base_species("Chi-Yu", known) == "Chi-Yu"
    assert data.base_species("Kommo-o", known) == "Kommo-o"
    assert data.base_species("Tauros-Paldea-Aqua", known) == "Tauros"
    assert data.base_species("Perrserker", known) == "Perrserker"  # Showdown-legal, missing from the 2023 list


def _record(rid, t, winner, p1, p2):
    return {"id": rid, "uploadtime": t, "played_at": t, "rating": None, "elo": [None, None], "winner": winner,
            "poke": [f"p1|{n}, L50" for n in p1] + [f"p2|{n}, L50" for n in p2]}


def test_build_matches_dedupes_and_drops_unfinished():
    a, b = list("ABCDEF"), list("GHIJKL")
    recs = [
        _record("gen9vgc2023regulatione-100", 1, 1, a, b),
        _record("gen9vgc2023regulatione-100-abcdefpw", 1, 1, a, b),  # same battle, private copy
        _record("gen9vgc2023regulatione-101", 1, 1, a[::-1], b),  # same start and teams, new id
        _record("gen9vgc2023regulatione-102", 2, None, a, b),  # no result
        _record("smogtours-gen9vgc2023regulatione-100", 3, 2, a, b),  # other server, same number
    ]
    df, dropped = data.build_matches(recs)
    assert list(df.match_id) == ["gen9vgc2023regulatione-100", "smogtours-gen9vgc2023regulatione-100"]
    assert dropped["no winner (tie or unfinished)"] == 1
    assert dropped["same battle under another replay id"] == 1
    assert dropped["identical start time and teams"] == 1


@pytest.mark.parametrize("how", ["matchup", "time", "player"])
def test_split_never_shares_a_matchup(how, synthetic):
    df, _, _ = synthetic(400)
    mirrored = df.iloc[:50].copy()
    mirrored[data.P1], mirrored[data.P2] = df.iloc[:50][data.P2].to_numpy(), df.iloc[:50][data.P1].to_numpy()
    df = pd.concat([df, mirrored], ignore_index=True)
    train, test = data.split(df, how)
    assert len(train) and len(test)
    assert not set(data.matchup_key(train)) & set(data.matchup_key(test))


def test_player_split_never_shares_a_player(synthetic):
    df, _, _ = synthetic(2000)
    df.loc[:9, "p1_player"] = None  # unknown players stay apart from everyone
    train, test = data.split(df, "player")
    assert len(train) > 500 and len(test) > 100
    seen = set(np.concatenate(data.players(train)))
    assert not seen & set(np.concatenate(data.players(test)))


def test_build_matches_keeps_players_and_flags_unusual_games():
    rec = _record("gen9vgc2023regulatione-7", 1, 2, list("ABCDEF"), list("GHIJKL"))
    rec.update(players=["aaa", "bbb"], turns=0, lost_by=["forfeit", None],
               rules=[*data.STANDARD_RULES, "Protean Palace Mod: Every Pokémon innately has Protean."])
    df, _ = data.build_matches([rec])
    assert (df.p1_player[0], df.p2_player[0], df.winner[0]) == ("aaa", "bbb", 2)
    assert (df.turns[0], df.ended_by[0]) == (0, "forfeit")
    assert df.custom_rules[0] == "Protean Palace Mod: Every Pokémon innately has Protean."


def test_min_elo_keeps_only_games_where_both_players_qualify():
    a, b = list("ABCDEF"), list("GHIJKL")
    recs = [_record(f"gen9vgc2023regulatione-{i}", i, 1, a, b) for i in range(4)]
    for r, elo in zip(recs, [[1400, 1350], [1400, 1250], [None, None], [1300, 1300]], strict=True):
        r["elo"] = elo
    df, dropped = data.build_matches(recs, min_elo=1300)
    assert list(df.match_id) == ["gen9vgc2023regulatione-0", "gen9vgc2023regulatione-3"]
    assert dropped["a player rated below 1300"] == 1 and dropped["unrated, so no rating to check"] == 1
    assert len(data.build_matches(recs)[0]) == 4  # no filter by default
