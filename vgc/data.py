"""Turn the replay snapshot into a clean match table, and split it without leakage."""
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SNAPSHOT = Path("data/raw/regE_replays.jsonl.gz")
MATCHES = Path("data/processed/matches.csv")
# Serebii's Paldea + Kitakami + HOME-transfer lists, scraped by 01_web_scraper.ipynb in late 2023.
# It predates Indigo Disk, so a few Pokémon Showdown allowed in December 2023 are missing from it.
SPECIES_LIST = Path("data/output/pokemon_regE.txt")

STANDARD_RULES = {"Species Clause: Limit one of each Pokémon", "Item Clause: Limit one of each item"}
P1 = [f"p1_{i}" for i in range(1, 7)]
P2 = [f"p2_{i}" for i in range(1, 7)]

# Regulation E bans restricted legendaries and mythicals. These are the ones on the serebii list.
BANNED = {"Koraidon", "Miraidon", "Mewtwo", "Mew", "Jirachi", "Zacian", "Zamazenta", "Calyrex"}

# Forms that only change looks; merged so their games pool together.
COSMETIC = {
    "Tatsugiri-Droopy": "Tatsugiri",
    "Tatsugiri-Stretchy": "Tatsugiri",
    "Maushold-Four": "Maushold",
    "Dudunsparce-Three-Segment": "Dudunsparce",
    "Sinistcha-Masterpiece": "Sinistcha",
    "Poltchageist-Artisan": "Poltchageist",
    "Polteageist-Antique": "Polteageist",
    "Sawsbuck-Summer": "Sawsbuck",
    "Sawsbuck-Autumn": "Sawsbuck",
    "Sawsbuck-Winter": "Sawsbuck",
    "Gimmighoul-Roaming": "Gimmighoul",
    "Gastrodon-East": "Gastrodon",
    "Shellos-East": "Shellos",
}
COLOUR_PATTERNS = ("Vivillon-", "Flabébé-", "Floette-", "Florges-", "Alcremie-", "Squawkabilly-")


def species(preview_text):
    """'Ogerpon-Hearthflame, L50, F' -> 'Ogerpon-Hearthflame'; 'Urshifu-*, L50' -> 'Urshifu'.

    Team preview hides some forms behind '-*'; those fall back to the base species.
    """
    name = preview_text.split(", ")[0]
    name = name[:-2] if name.endswith("-*") else name
    if name.startswith(COLOUR_PATTERNS):
        name = name.split("-")[0]
    return COSMETIC.get(name, name)


def load_species_list():
    return set(SPECIES_LIST.read_text(encoding="utf-8").splitlines())


def base_species(name, known):
    """Species Clause counts forms as one Pokémon. 'Ogerpon-Hearthflame' -> 'Ogerpon', 'Chi-Yu' -> 'Chi-Yu'.

    Every hyphenated species name (Chi-Yu, Kommo-o...) is on the list, so off-list names split safely.
    """
    if name in known:
        return name
    prefixes = [k for k in known if name.startswith(k + "-")]
    return max(prefixes, key=len) if prefixes else name.split("-")[0]


def load_snapshot(path=SNAPSHOT):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def battle_key(replay_id):
    """Server + battle number, so the same battle saved under two replay ids collapses to one."""
    m = re.match(r"(?:([a-z0-9]+)-)?gen9vgc2023regulatione-(\d+)", replay_id)
    return f"{m[1] or 'main'}-{m[2]}"


def build_matches(records, min_elo=None):
    """Snapshot records -> one row per distinct battle. Returns (table, counts of what was dropped).

    min_elo: keep only rated games where both players' ladder ratings at the start were at least this.
    Unrated games are dropped too, since there's no rating to check.
    """
    rows, dropped, known = [], Counter(), load_species_list()
    for r in records:
        teams = {"p1": [], "p2": []}
        for line in r["poke"]:
            side, text = line.split("|", 1)
            teams[side].append(species(text))
        if r["winner"] not in (1, 2):
            dropped["no winner (tie or unfinished)"] += 1
            continue
        if len(teams["p1"]) != 6 or len(teams["p2"]) != 6:
            dropped["a team without exactly six Pokémon"] += 1
            continue
        if any(len({base_species(n, known) for n in t}) != 6 for t in teams.values()):
            dropped["a team breaking the Species Clause (custom challenge rules)"] += 1
            continue
        played = r["played_at"] or r["uploadtime"]
        rows.append({
            "match_id": r["id"],
            "battle": battle_key(r["id"]),
            "played_at": pd.Timestamp(played, unit="s", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "p1_player": (r.get("players") or [None, None])[0],
            "p2_player": (r.get("players") or [None, None])[1],
            "p1_elo": r["elo"][0],
            "p2_elo": r["elo"][1],
            "winner": r["winner"],
            "turns": r.get("turns"),
            "ended_by": (r.get("lost_by") or [None, None])[2 - r["winner"]],  # how the loser's side ended it
            "custom_rules": "; ".join(x for x in r.get("rules", []) if x not in STANDARD_RULES),
            **dict(zip(P1, sorted(teams["p1"]), strict=True)),
            **dict(zip(P2, sorted(teams["p2"]), strict=True)),
        })
    df = pd.DataFrame(rows).sort_values(["played_at", "match_id"], ignore_index=True)
    before = len(df)
    df = df.drop_duplicates("battle")
    dropped["same battle under another replay id"] += before - len(df)
    before = len(df)
    df = df.drop_duplicates(["played_at", *P1, *P2])
    dropped["identical start time and teams"] += before - len(df)
    df[["p1_elo", "p2_elo", "turns"]] = df[["p1_elo", "p2_elo", "turns"]].astype("Int64")
    df["ended_by"] = df["ended_by"].fillna("")
    if min_elo is not None:
        unrated = (df.p1_elo.isna() | df.p2_elo.isna()).to_numpy()
        low = ~unrated & (df[["p1_elo", "p2_elo"]].fillna(0) < min_elo).any(axis=1).to_numpy()
        dropped["unrated, so no rating to check"] += int(unrated.sum())
        dropped[f"a player rated below {min_elo}"] += int(low.sum())
        df = df[~unrated & ~low]
    return df.drop(columns="battle").reset_index(drop=True), dropped


def load_matches(path=MATCHES):
    df = pd.read_csv(path, parse_dates=["played_at"])
    df[["p1_elo", "p2_elo", "turns"]] = df[["p1_elo", "p2_elo", "turns"]].astype("Int64")
    df[["ended_by", "custom_rules"]] = df[["ended_by", "custom_rules"]].fillna("")
    return df


def teams(df):
    return df[P1].to_numpy(), df[P2].to_numpy()


def players(df):
    """Each side's player hash. A missing one becomes a placeholder unique to that match and side."""
    return tuple(
        df[f"{side}_player"].fillna("?" + df["match_id"] + "-" + side).to_numpy() for side in ("p1", "p2")
    )


def matchup_key(df):
    """Same two teams = same matchup, whichever side each was on."""
    a = df[P1].agg(",".join, axis=1)
    b = df[P2].agg(",".join, axis=1)
    return pd.Series(np.where(a < b, a + "|" + b, b + "|" + a), index=df.index)


def split(df, how="matchup", test_size=0.2, seed=0):
    """Hold out whole matchups, so no matchup is in both train and test.

    how="matchup": random matchups go to test.
    how="time": the most recent matchups (by their first game) go to test.
    how="player": a random sqrt(test_size) of players are held out. Test = matches between two held-out
        players, train = matches with neither; matches between the groups are dropped, and so are test
        matches whose matchup also appears in train. No player and no matchup is on both sides.
    """
    key = matchup_key(df)
    if how == "player":
        p1, p2 = players(df)
        everyone = np.unique(np.concatenate([p1, p2]))
        held = np.random.default_rng(seed).permutation(everyone)[: round(len(everyone) * test_size**0.5)]
        a, b = np.isin(p1, held), np.isin(p2, held)
        test = a & b & ~key.isin(set(key[~a & ~b])).to_numpy()
        return df[~a & ~b].reset_index(drop=True), df[test].reset_index(drop=True)
    if how == "time":
        first = df.groupby(key)["played_at"].transform("min")
        test = first > first.quantile(1 - test_size)
    elif how == "matchup":
        groups = key.unique()
        rng = np.random.default_rng(seed)
        test = key.isin(set(rng.permutation(groups)[: round(len(groups) * test_size)]))
    else:
        raise ValueError(f"unknown split {how!r}")
    return df[~test].reset_index(drop=True), df[test].reset_index(drop=True)


def prepare(min_elo=None):
    df, dropped = build_matches(load_snapshot(), min_elo)
    known = load_species_list()
    names = sorted(set(df[P1 + P2].to_numpy().ravel()))
    banned = [n for n in names if base_species(n, known) in BANNED]
    if banned:
        raise SystemExit(f"banned Pokémon in Regulation E data, check the parser: {banned}")
    MATCHES.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MATCHES, index=False)
    off_list = sorted({base_species(n, known) for n in names} - known)
    return df, dropped, off_list
