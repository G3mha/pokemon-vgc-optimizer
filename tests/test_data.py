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


def test_build_matches_keeps_players_and_drops_unusual_games():
    a, b = list("ABCDEF"), list("GHIJKL")
    kept, custom, preview = (_record(f"gen9vgc2023regulatione-{i}", i, 2, a, b) for i in range(3))
    for r in (kept, custom, preview):
        r.update(players=["aaa", "bbb"], turns=5, lost_by=["forfeit", None], rules=sorted(data.STANDARD_RULES))
    custom["rules"].append("Protean Palace Mod: Every Pokémon innately has Protean.")
    preview["turns"] = 0
    df, dropped = data.build_matches([kept, custom, preview])
    assert list(df.match_id) == ["gen9vgc2023regulatione-0"] and "custom_rules" not in df
    assert (df.p1_player[0], df.p2_player[0], df.winner[0]) == ("aaa", "bbb", 2)
    assert (df.turns[0], df.ended_by[0]) == (5, "forfeit")
    assert dropped["played with custom rules (Protean Palace, Scalemons and others)"] == 1
    assert dropped["forfeited at team preview, before any Pokémon was sent out"] == 1


def test_min_elo_keeps_only_games_where_both_players_qualify():
    a, b = list("ABCDEF"), list("GHIJKL")
    recs = [_record(f"gen9vgc2023regulatione-{i}", i, 1, a, b) for i in range(4)]
    for r, elo in zip(recs, [[1400, 1350], [1400, 1250], [None, None], [1300, 1300]], strict=True):
        r["elo"] = elo
    df, dropped = data.build_matches(recs, min_elo=1300)
    assert list(df.match_id) == ["gen9vgc2023regulatione-0", "gen9vgc2023regulatione-3"]
    assert dropped["a player rated below 1300"] == 1 and dropped["unrated, so no rating to check"] == 1
    assert len(data.build_matches(recs)[0]) == 4  # no filter by default


BATTLE_LOG = """|player|p1|Alice|1|
|player|p2|Bob|2|
|poke|p1|Urshifu-*, L50, M|
|poke|p1|Amoonguss, L50|
|poke|p1|Tornadus, L50, M|
|poke|p1|Rillaboom, L50, M|
|poke|p1|Iron Hands, L50|
|poke|p1|Chi-Yu, L50|
|poke|p2|Grimmsnarl, L50, M|
|poke|p2|Gardevoir, L50, F|
|poke|p2|Flutter Mane, L50|
|poke|p2|Landorus-Therian, L50, M|
|poke|p2|Heatran, L50, M|
|poke|p2|Kingambit, L50, M|
|t:|100
|switch|p1a: Fishy|Urshifu-Rapid-Strike, L50, M|100/100
|switch|p1b: Shroomy|Amoonguss, L50|100/100
|switch|p2a: Grim|Grimmsnarl, L50, M|100/100
|switch|p2b: Gardy|Gardevoir, L50, F|100/100
|-ability|p2b: Gardy|Intimidate|[from] ability: Trace|[of] p1a: Fishy
|turn|1
|c|☆Alice|my item: secret
|move|p2a: Grim|Fake Out|p1b: Shroomy
|-damage|p2a: Grim|84/100|[from] item: Rocky Helmet|[of] p1b: Shroomy
|move|p1a: Fishy|Surging Strikes|p2a: Grim
|-damage|p1a: Fishy|90/100|[from] item: Life Orb
|-weather|Sandstorm|[from] ability: Sand Stream|[of] p2a: Grim
|-item|p2b: Gardy|Choice Scarf|[from] move: Trick
|-terastallize|p1a: Fishy|Water
|move|p2b: Gardy|Struggle|p1a: Fishy
|move|p2b: Gardy|Moonblast|p1a: Fishy|[from] move: Copycat
|move|p1a: Fishy|Outrage|p2a: Grim|[from]lockedmove
|-enditem|p2a: Grim|Sitrus Berry|[eat]
|win|Alice"""


def test_battle_lines_drop_nicknames_and_chat():
    from vgc.collect import compact

    record = compact({"id": "gen9vgc2023regulatione-9", "uploadtime": 100, "log": BATTLE_LOG})
    stored = "\n".join(record["battle"])
    assert record["winner"] == 1
    assert not any(word in stored for word in ("Fishy", "Shroomy", "Grim|", "Gardy", "Alice", "secret"))
    assert "[from] item: Rocky Helmet|[of] p1b: Amoonguss" in stored


def test_reveals_assign_items_and_abilities_to_their_owners():
    from vgc.collect import compact

    record = compact({"id": "gen9vgc2023regulatione-9", "uploadtime": 100, "log": BATTLE_LOG})
    found = data.reveals(record["battle"])
    urshifu, amoonguss = found[("1", "Urshifu-Rapid-Strike")], found[("1", "Amoonguss")]
    grimmsnarl, gardevoir = found[("2", "Grimmsnarl")], found[("2", "Gardevoir")]
    assert urshifu == {"moves": {"Surging Strikes", "Outrage"}, "item": "Life Orb", "ability": None, "tera": "Water"}
    assert amoonguss["item"] == "Rocky Helmet"  # the [of] Pokémon, not the one it damaged
    assert grimmsnarl == {"moves": {"Fake Out"}, "item": "Sitrus Berry", "ability": "Sand Stream", "tera": None}
    assert gardevoir == {"moves": set(), "item": None, "ability": "Trace", "tera": None}  # Trick, Struggle, Copycat skipped

    matches, _ = data.build_matches([record])
    sets = data.build_sets([record], matches)
    assert len(sets) == 4
    row = sets[sets.revealed_as == "Urshifu-Rapid-Strike"].iloc[0]
    assert (row.pokemon, row.side, row.moves) == ("Urshifu", 1, "Outrage/Surging Strikes")


def test_reveals_follow_the_exceptions_found_in_the_survey():
    found = data.reveals([
        "switch|p1: Vaporeon", "switch|p1: Sinistcha", "switch|p2: Delphox", "switch|p2: Ambipom",
        "-heal|p1: Vaporeon|100/100|[from] ability: Water Absorb|[of] p2: Delphox",  # [of] is the attacker
        "-heal|p1: Vaporeon|100/100|[from] ability: Hospitality|[of] p1: Sinistcha",  # [of] is the healer
        "-heal|p2: Delphox|90/100|[from] item: Shell Bell|[of] p1: Vaporeon",
        "-ability|p2: Ambipom|Competitive|[from] move: Doodle",  # copied, not Ambipom's own
        "-item|p2: Delphox|Life Orb|[from] ability: Magician|[of] p1: Vaporeon",  # Delphox stole Vaporeon's orb
        "switch|p1: Ogerpon-Wellspring", "switch|p1: Florges",
        "-block|p1: Ogerpon-Wellspring|ability: Flower Veil|[of] p1: Florges",  # Florges's veil
        "switch|p2: Bellibolt", "-ability|p2: Bellibolt|Insomnia|[from] move: Worry Seed",
        "-immune|p2: Bellibolt|[from] ability: Insomnia",  # still the seed's ability
    ])
    assert (found[("1", "Ogerpon-Wellspring")]["ability"], found[("1", "Florges")]["ability"]) == (None, "Flower Veil")
    assert found[("2", "Bellibolt")]["ability"] is None
    assert (found[("1", "Vaporeon")]["ability"], found[("1", "Vaporeon")]["item"]) == ("Water Absorb", "Life Orb")
    assert found[("1", "Sinistcha")]["ability"] == "Hospitality"
    assert (found[("2", "Delphox")]["item"], found[("2", "Delphox")]["ability"]) == ("Shell Bell", "Magician")
    assert found[("2", "Ambipom")]["ability"] is None


def test_reveals_undo_borrowed_abilities_and_illusion():
    found = data.reveals([
        "switch|p1a: Amoonguss", "switch|p2a: Wyrdeer",
        "-activate|p2a: Wyrdeer|move: Skill Swap|Regenerator|Intimidate|[of] p1a: Amoonguss",
        "-ability|p1a: Amoonguss|Intimidate|boost",  # Wyrdeer's ability, on loan
        "switch|p2b: Ditto", "-transform|p2b: Ditto|p1a: Amoonguss|[from] ability: Imposter",
        "move|p2b: Ditto|Spore|p1a: Amoonguss",  # Amoonguss's move, copied
        "switch|p1b: Incineroar", "move|p1b: Incineroar|Shadow Ball|p2a: Wyrdeer",  # Zoroark in disguise
        "replace|p1b: Zoroark-Hisui", "move|p1b: Zoroark-Hisui|Bitter Malice|p2a: Wyrdeer",
        "-activate|p2a: Wyrdeer|ability: Mummy|Illusion|[of] p1b: Zoroark-Hisui",
        "-ability|p1b: Zoroark-Hisui|Mummy",
    ])
    assert found[("1", "Amoonguss")]["ability"] == "Regenerator"
    assert found[("2", "Wyrdeer")]["ability"] == "Intimidate"
    assert found[("2", "Ditto")] == {"moves": set(), "item": None, "ability": "Imposter", "tera": None}
    assert ("1", "Incineroar") not in found
    assert found[("1", "Zoroark-Hisui")] == {"moves": {"Shadow Ball", "Bitter Malice"}, "item": None, "ability": "Illusion", "tera": None}


def test_a_pokemon_back_in_another_form_is_one_row():
    rec = _record("gen9vgc2023regulatione-5", 1, 1, ["Palafin", *"BCDEF"], list("GHIJKL"))
    rec["battle"] = ["switch|p1a: Palafin", "switch|p1a: B", "switch|p1a: Palafin-Hero", "move|p1a: Palafin-Hero|Jet Punch|p2a: G"]
    sets = data.build_sets([rec], data.build_matches([rec])[0])
    palafin = sets[sets.pokemon == "Palafin"]
    assert len(palafin) == 1 and (palafin.revealed_as.iloc[0], palafin.moves.iloc[0]) == ("Palafin", "Jet Punch")


def test_collect_starts_fresh_after_a_finished_download(tmp_path, monkeypatch):
    from vgc import collect

    monkeypatch.setattr(collect, "SNAPSHOT", tmp_path / "snapshot.jsonl.gz")
    monkeypatch.setattr(collect, "PARTIAL", tmp_path / "tmp" / "partial.jsonl")
    for version in (1, 2):
        monkeypatch.setattr(collect, "_fetch", lambda rid, v=version: {"id": rid, "version": v})
        collect.collect(ids=["a", "b"])
        assert not collect.PARTIAL.exists()
        assert [r["version"] for r in data.load_snapshot(collect.SNAPSHOT)] == [version, version]
