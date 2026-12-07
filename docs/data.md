# Data

This page covers what the replay snapshot holds, what `python -m vgc prepare` does to it, and the two tables it writes. The [README](../README.md#data) has the short version.

## The replay snapshot

`data/raw/regE_replays.jsonl.gz` (3.5 MB) holds all 10,278 public `gen9vgc2023regulatione` replays that Showdown's replay search returned on 2026-12-04. Each line keeps:

- the replay id, the start and upload times, and both players' ladder ratings when the game was rated
- the team-preview lines and the result, including whether the loser forfeited or ran out the timer, and the number of turns
- the game's rules, and whether it was a ladder, tournament or unrated game
- a 12-character SHA-256 hash of each player's Showdown id
- the battle lines that show what each side sent out, used and held: switch-ins, moves, and item, ability and Tera reveals

Usernames, chat and nicknames aren't kept. Each nickname in a battle line is replaced by the species it belongs to. The hash only groups matches by player. It doesn't make anyone anonymous, since the replay id opens the public replay, usernames included. The hashes and battle lines were added in a second download on 2026-12-05, and every replay's contents matched the first.

`python -m vgc collect --force` downloads the replays again and replaces the snapshot. Showdown deletes replays over time, so a new download won't match this one exactly.

## matches.csv

`prepare` turns the snapshot into `data/processed/matches.csv`, one row per battle:

| Column | Meaning |
| --- | --- |
| `match_id` | Showdown replay id. `https://replay.pokemonshowdown.com/<match_id>` opens the replay. |
| `played_at` | When the battle started (UTC). |
| `p1_player`, `p2_player` | Hash of each player's Showdown id. |
| `p1_elo`, `p2_elo` | Ladder ratings at the start, empty for unrated games (31%). |
| `winner` | `1` or `2`. |
| `turns` | How many turns the game lasted. |
| `ended_by` | `forfeit` or `timer` when the losing side ended the game that way, otherwise empty. |
| `p1_1` ... `p2_6` | Each side's six Pokémon, sorted by name. |

What `prepare` does on the way:

- Takes names from team preview and keeps their forms, so `Ogerpon-Hearthflame`, `Chi-Yu`, `Landorus-Therian` and `Tauros-Paldea-Aqua` each stay distinct.
- Uses the base species where team preview hides the form (`Urshifu-*`, `Greninja-*`). Purely cosmetic forms merge too: Tatsugiri's shapes, Vivillon patterns, East Sea Gastrodon, Maushold's family of four, and the others listed in `vgc/data.py`. Squawkabilly colours merge as well, though they differ in one possible ability.
- Drops 168 replays where a team didn't have exactly six Pokémon (VGC allows four to six) and 1 whose custom rules let a team bring four Crawdaunt, which breaks the Species Clause.
- Removes duplicates: the same battle saved under two replay ids, or the same start time with the same teams. This snapshot has none.
- Stops if a team contains a Pokémon banned in Regulation E (restricted legendaries and mythicals).
- Drops 21 games played with custom rules (Tera Type Preview, Protean Palace, which gives every Pokémon Protean, Scalemons, and a few more), since they aren't Regulation E as the ladder played it. It also drops 62 that ended in a forfeit at team preview, before any Pokémon was sent out, since the teams never played.

That leaves 10,026 matches with 516 distinct Pokémon and forms, played from 2023-09-23 to 2024-01-07 by 7,037 accounts. Half the accounts played once, and the busiest 10% brought 40% of all teams.

`data/output/pokemon_regE.txt` is the species list the 2023 notebook scraped from Serebii in November 2023. It's used to group forms for the Species Clause. Eleven species in the replays aren't on it: Comfey, Kingdra, Perrserker, Walking Wake, and seven from the Sinnoh starter lines (Grotle, Torterra, Monferno, Infernape, Piplup, Prinplup and Empoleon). `prepare` lists them.

## sets.csv.gz: what each Pokémon revealed in battle

`prepare` also writes `data/processed/sets.csv.gz` (pandas reads it directly), one row per Pokémon a side actually sent out:

| Column | Meaning |
| --- | --- |
| `match_id`, `side` | The match and the side (`1` or `2`). |
| `pokemon` | Its team-preview name, as in `matches.csv`. |
| `revealed_as` | The form it entered battle as. That settles forms team preview hides: of 3,683 Urshifu sent out, 2,921 were Rapid Strike. |
| `item`, `ability`, `tera` | The first item, ability and Tera type it showed, if any. |
| `moves` | Every move it chose, `/`-separated. |

It covers 75,124 Pokémon from all 10,026 matches. Every side brings four, and all four were seen for 81% of sides. On the rest, a Pokémon that was brought but never switched in left no trace. At least one move is known for 90% of Pokémon, an ability for 41%, an item for 33% and a Tera type for 21%. Everything here is what the battle happened to show. Flutter Mane showed an item in 1,783 of the 3,942 times it was sent out, and 1,438 of those were Booster Energy.

The Pokémon named on a battle line doesn't always own the item or ability the line reveals. `-damage|p2a: Grimmsnarl|…|[from] item: Rocky Helmet|[of] p1b: Amoonguss` is Amoonguss's helmet. The rules in `vgc/data.py` come from going through every line shape in the 10,278 replays:

- A heal belongs to the healed Pokémon, except Hospitality, which belongs to the healer.
- When an ability steals an item, the thief owns the ability and its victim owns the item.
- A veil belongs to the ally that blocks.
- After Skill Swap, Mummy, Transform or Worry Seed, a Pokémon's abilities and moves are borrowed until it switches out.
- Zoroark's Illusion is undone when it's revealed.

The models don't use this table yet. It's recorded during the battle, so a Pokémon that fainted early shows less, and using it to predict the winner would leak the outcome.

## Stronger players only

`python -m vgc prepare --min-elo 1300` keeps rated games where both players started at 1,300 or higher. Unrated games are dropped too, since there's no rating to check. It rewrites `data/processed/matches.csv`, so `evaluate`, `train` and `recommend` all use the filtered set until you run plain `prepare` again.

At 1,300 it keeps 1,927 matches, dropping 3,076 unrated games and 5,023 with a player below 1,300. On those, `synergy`'s [gain](../README.md#results) over the better baseline is clear of zero only on the time split (0.021, 95% interval 0.005 to 0.037). On the matchup split and the control it isn't, and on the player split it's clearly below zero (-0.031, -0.049 to -0.015). At 1,600 only 89 matches remain, too few for any team to meet the recommendation rules, and `evaluate` says so in place of a team.
