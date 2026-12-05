"""Turn the replay snapshot into a clean match table and a table of revealed sets, and split without leakage."""
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SNAPSHOT = Path("data/raw/regE_replays.jsonl.gz")
MATCHES = Path("data/processed/matches.csv")
SETS = Path("data/processed/sets.csv.gz")
# Serebii's Paldea + Kitakami + HOME-transfer lists, scraped by legacy/01_web_scraper.ipynb in late 2023.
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
    custom = (df.custom_rules != "").to_numpy()
    preview = ~custom & (df.turns == 0).to_numpy()
    dropped["played with custom rules (Protean Palace, Scalemons and others)"] += int(custom.sum())
    dropped["forfeited at team preview, before any Pokémon was sent out"] += int(preview.sum())
    df = df[~custom & ~preview]
    df[["p1_elo", "p2_elo", "turns"]] = df[["p1_elo", "p2_elo", "turns"]].astype("Int64")
    df["ended_by"] = df["ended_by"].fillna("")
    if min_elo is not None:
        unrated = (df.p1_elo.isna() | df.p2_elo.isna()).to_numpy()
        low = ~unrated & (df[["p1_elo", "p2_elo"]].fillna(0) < min_elo).any(axis=1).to_numpy()
        dropped["unrated, so no rating to check"] += int(unrated.sum())
        dropped[f"a player rated below {min_elo}"] += int(low.sum())
        df = df[~unrated & ~low]
    return df.drop(columns=["battle", "custom_rules"]).reset_index(drop=True), dropped


def load_matches(path=MATCHES):
    df = pd.read_csv(path, parse_dates=["played_at"])
    df[["p1_elo", "p2_elo", "turns"]] = df[["p1_elo", "p2_elo", "turns"]].astype("Int64")
    df["ended_by"] = df["ended_by"].fillna("")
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


WHO = re.compile(r"p([12])([a-d]?): ([^|]+)")
OF = re.compile(r"\[of\] p([12])[a-d]?: ([^|]+)")
FROM_ITEM = re.compile(r"\[from\] item: ([^|]+)")
FROM_ABILITY = re.compile(r"\[from\] ability: ([^|]+)")
NOT_CHOSEN = {"Struggle", "Recharge"}
HEALS_FROM_OF = {"Hospitality"}  # on -heal lines [of] is usually the attacker (Water Absorb, Shell Bell)
STEALS = {"Magician", "Pickpocket"}  # the -item Pokémon took the [of] Pokémon's item
PASSES_ON = {"Mummy", "Lingering Aroma", "Wandering Spirit"}  # contact changes the [of] Pokémon's ability


def _blank():
    return {"moves": set(), "item": None, "ability": None, "tera": None}


def _merge(into, other):
    into["moves"] |= other["moves"]
    for key in ("item", "ability", "tera"):
        into[key] = into[key] or other[key]


def reveals(lines):
    """Battle lines -> {(side, species): set} for every Pokémon that was sent out.

    A set holds the moves it used and the first item, ability and Tera type it showed. On most lines
    the [of] Pokémon owns the effect: '-damage|p2a: Grimmsnarl|...|[from] item: Rocky Helmet|[of] p1b:
    Amoonguss' is Amoonguss's helmet. The exceptions come from a survey of all 10,278 replays: heals
    belong to the healed Pokémon (except Hospitality), item thieves own the ability and their victim
    owns the item, a veil that blocks something (-block) belongs to the [of] ally, and after Skill Swap,
    Mummy, Transform or a move like Worry Seed a Pokémon's abilities and moves are borrowed until it
    switches out.
    Zoroark's Illusion is undone when it's revealed: what its disguise did moves to Zoroark.
    """
    sets, slots, fresh, borrowed = {}, {}, {}, set()

    def note(who, key, value):
        if who is None or not value or (key in ("ability", "moves") and who in borrowed):
            return
        entry = sets.setdefault(who, _blank())
        if key == "moves":
            entry["moves"].add(value)
        elif entry[key] is None:
            entry[key] = value

    for line in lines:
        parts = line.split("|")
        tag, m, o = parts[0], WHO.match(parts[1]) if len(parts) > 1 else None, OF.search(line)
        subject, of = (m[1], m[3]) if m else None, (o[1], o[2]) if o else None
        item, ability = FROM_ITEM.search(line), FROM_ABILITY.search(line)
        item, ability = item and item[1], ability and ability[1]
        if tag in ("switch", "drag", "replace"):
            slot = (m[1], m[2])
            if tag == "replace" and fresh.get(slot) and slots.get(slot) in sets:
                _merge(sets.setdefault(subject, _blank()), sets.pop(slots[slot]))  # the disguise was Zoroark
            fresh[slot] = subject not in sets
            sets.setdefault(subject, _blank())
            slots[slot] = subject
            borrowed.discard(subject)
        elif tag == "move":
            # moves called by another move ([from] move: Copycat...) weren't chosen; locked-in repeats were
            if parts[2] not in NOT_CHOSEN and not any(x.startswith("[from]") and x != "[from]lockedmove" for x in parts[3:]):
                note(subject, "moves", parts[2])
        elif tag == "-terastallize":
            note(subject, "tera", parts[2])
        elif tag == "-transform":  # a Ditto now uses its target's moves
            note(subject, "ability", ability)
            borrowed.add(subject)
        elif tag == "-activate" and parts[2] == "move: Skill Swap":  # fields: target's then user's own ability
            note(of, "ability", parts[3])
            note(subject, "ability", parts[4] if len(parts) > 4 else None)
            borrowed.update(k for k in (subject, of) if k)
        elif tag == "-ability":
            if "[from] move:" in line:  # Doodle, Worry Seed, Simple Beam: given by a move, not its own
                borrowed.add(subject)
            else:  # Trace, Power of Alchemy: the subject's own ability is the [from] one
                note(subject, "ability", ability or parts[2])
        elif ability in STEALS:
            if tag == "-item":
                note(subject, "ability", ability)
                note(of, "item", parts[2])
            elif tag == "-enditem":
                note(subject, "item", parts[2])
        elif tag in ("-item", "-enditem"):
            if not (tag == "-item" and "[from] move:" in line):  # Trick and Thief hand over someone else's item
                note(subject, "item", parts[2])
            if ability:  # Frisk, Harvest
                note(of or subject, "ability", ability)
        else:
            owner = of if of and not (tag == "-heal" and ability not in HEALS_FROM_OF) else subject
            note(owner, "item", item)
            note(owner, "ability", ability)
            for k, field in enumerate(parts[2:], 2):
                if subject and field.startswith("item: "):
                    note(subject, "item", field[6:])
                elif subject and field.startswith("ability: "):
                    note(of if tag == "-block" and of else subject, "ability", field[9:])  # Flower Veil guards allies
                    if field[9:] in PASSES_ON and of:  # the next field is the [of] Pokémon's own ability
                        own = parts[k + 1] if k + 1 < len(parts) else ""
                        note(of, "ability", None if own.startswith("[") else own)
                        borrowed.add(of)
    return sets


def build_sets(records, matches):
    """One row per Pokémon each side sent out in the matches kept, with what it revealed.

    `pokemon` is the team-preview name (as in matches.csv); `revealed_as` is the form it first entered
    battle as, which settles forms team preview hides (Urshifu-* -> Urshifu-Rapid-Strike). A Pokémon
    that comes back in another form (Palafin-Hero, a Terastallized Ogerpon) stays one row.
    """
    known, keep, rows = load_species_list(), matches.set_index("match_id"), []
    for r in records:
        if r["id"] not in keep.index:
            continue
        match, merged = keep.loc[r["id"]], {}
        for (side, revealed), found in reveals(r.get("battle", [])).items():
            preview = match[[f"p{side}_{i}" for i in range(1, 7)]]
            same = [n for n in preview if base_species(n, known) == base_species(species(revealed), known)]
            row = merged.setdefault((int(side), same[0] if same else None), {"revealed_as": revealed, **_blank()})
            _merge(row, found)
        rows += [
            {"match_id": r["id"], "side": side, "pokemon": name, "revealed_as": v["revealed_as"],
             "item": v["item"], "ability": v["ability"], "tera": v["tera"], "moves": "/".join(sorted(v["moves"]))}
            for (side, name), v in merged.items()
        ]
    columns = ["match_id", "side", "pokemon", "revealed_as", "item", "ability", "tera", "moves"]
    return pd.DataFrame(rows, columns=columns)


def prepare(min_elo=None):
    records = load_snapshot()
    df, dropped = build_matches(records, min_elo)
    known = load_species_list()
    names = sorted(set(df[P1 + P2].to_numpy().ravel()))
    banned = [n for n in names if base_species(n, known) in BANNED]
    if banned:
        raise SystemExit(f"banned Pokémon in Regulation E data, check the parser: {banned}")
    MATCHES.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MATCHES, index=False)
    sets = build_sets(records, df)
    sets.to_csv(SETS, index=False, compression={"method": "gzip", "mtime": 0})  # mtime 0: same bytes every run
    off_list = sorted({base_species(n, known) for n in names} - known)
    return df, sets, dropped, off_list
