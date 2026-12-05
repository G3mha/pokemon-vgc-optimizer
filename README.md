# Pokémon VGC Optimizer

![Hero](./img/hero.jpg)

This project recommends six-Pokémon teams for VGC Regulation E, the doubles format Pokémon Showdown ran as `gen9vgc2023regulatione`. It learns from 10,109 matches in public Showdown replays, played from September 2023 to January 2024, which teams tend to beat which. Then it searches for teams its model rates highly.

It only sees team preview: the six Pokémon each player brought and who won. It doesn't see moves, items, abilities, Tera types, natures or EVs, so read every number below as "what team preview alone can tell you."

New to VGC? Start with the [basics guide](./docs/vgc-basics.md).

## Quick start

You need Python 3.12 or newer.

```bash
git clone https://github.com/G3mha/pokemon-vgc-optimizer.git
cd pokemon-vgc-optimizer
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m vgc prepare     # replay snapshot -> data/processed/matches.csv
python -m vgc evaluate    # train every model on held-out splits -> results/evaluation.md
python -m vgc train       # fit the default model on every match -> models/
python -m vgc recommend   # search for teams
python -m pytest          # 26 tests
```

None of these touch the network. The replays are already in the repo, and every step is seeded, so a fresh checkout gives the same matches, metrics and teams that are written below.

Lock in Pokémon you want, rule out ones you don't, or pick another model:

```bash
python -m vgc recommend --lock Dondozo --lock Tatsugiri --exclude "Flutter Mane"
python -m vgc train --model synergy && python -m vgc recommend --model synergy
```

`python -m vgc collect --force` downloads the replays again and replaces the snapshot. You don't need it, and Showdown deletes replays over time, so a new download won't match this one exactly.

## Data

`data/raw/regE_replays.jsonl.gz` (3.5 MB) holds all 10,278 public `gen9vgc2023regulatione` replays that Showdown's replay search returned on 2026-12-04. Each line keeps:

- the replay id, the start and upload times, and both players' ladder ratings when the game was rated
- the team-preview lines and the result, including whether the loser forfeited or ran out the timer, and the number of turns
- the game's rules, and whether it was a ladder, tournament or unrated game
- a 12-character SHA-256 hash of each player's Showdown id
- the battle lines that show what each side sent out, used and held: switch-ins, moves, and item, ability and Tera reveals

Usernames, chat and nicknames aren't kept. Each nickname in a battle line is replaced by the species it belongs to. The hash only groups matches by player; it isn't anonymity, since the replay id opens the public replay, usernames included. The replays were fetched again on 2026-12-05 to add the hashes and battle lines, and every one came back with the same contents.

`python -m vgc prepare` turns that into `data/processed/matches.csv`, one row per battle:

| Column | Meaning |
| --- | --- |
| `match_id` | Showdown replay id. `https://replay.pokemonshowdown.com/<match_id>` opens the replay. |
| `played_at` | When the battle started (UTC). |
| `p1_player`, `p2_player` | Hash of each player's Showdown id. |
| `p1_elo`, `p2_elo` | Ladder ratings at the start, empty for unrated games (31%). |
| `winner` | `1` or `2`. |
| `turns` | How many turns the game lasted. `0` means it ended at team preview. |
| `ended_by` | `forfeit` or `timer` when the losing side ended the game that way, otherwise empty. |
| `custom_rules` | Any rule beyond the standard Species and Item Clauses, otherwise empty. |
| `p1_1` ... `p2_6` | Each side's six Pokémon, sorted by name. |

What `prepare` does on the way:

- Takes names from team preview and keeps their forms, so `Ogerpon-Hearthflame`, `Chi-Yu`, `Landorus-Therian` and `Tauros-Paldea-Aqua` each stay distinct.
- Uses the base species where team preview hides the form (`Urshifu-*`, `Greninja-*`). Purely cosmetic forms merge too: Tatsugiri's shapes, Vivillon patterns, East Sea Gastrodon, Maushold's family of four, and the others listed in `vgc/data.py`. Squawkabilly colours merge as well, though they differ in one possible ability.
- Drops 168 replays where a team didn't have exactly six Pokémon (VGC allows four to six) and 1 played with custom rules that broke the Species Clause (four Crawdaunt).
- Removes duplicates: the same battle saved under two replay ids, or the same start time with the same teams. This snapshot had none. The 560 duplicates in the 2023 CSV came from re-running the old scraper into the same file.
- Stops if a team contains a Pokémon banned in Regulation E (restricted legendaries and mythicals).
- Flags, but keeps, 21 games played with custom rules (Tera Type Preview, Protean Palace, which gives every Pokémon Protean, Scalemons, and a few more) and 62 that ended in a forfeit at team preview, before any Pokémon was sent out. Keeping them leaves the results below unchanged. Removing them is one filter on `custom_rules` and `turns`.

That leaves 10,109 matches with 517 distinct Pokémon and forms, played from 2023-09-23 to 2024-01-07. 9,935 of them (98%) are from December 2023, because Showdown's search now returns few older replays. So this is the end of Regulation E's run, after Indigo Disk came out, and not the whole format. The matches come from 7,073 accounts. Half played once, and the busiest 10% brought 40% of all teams.

To study stronger players only, `python -m vgc prepare --min-elo 1300` keeps rated games where both players started at 1,300 or higher. Unrated games are dropped too, since there's no rating to check. It rewrites `data/processed/matches.csv`, so `evaluate`, `train` and `recommend` all use the filtered set until you run plain `prepare` again. At 1,300 it keeps 1,929 matches, dropping 3,107 unrated games and 5,073 with a player below 1,300. On those, `synergy`'s gain over the best baseline is clear of zero only on the time split (0.021, 95% interval 0.005 to 0.037), and on the matchup, player and size-matched splits it isn't. At 1,600 only 89 matches remain, too few for any team to meet the recommendation rules, and `evaluate` reports that in place of a team.

### What each Pokémon revealed in battle

`prepare` also writes `data/processed/sets.csv.gz` (pandas reads it directly), one row per Pokémon a side actually sent out:

| Column | Meaning |
| --- | --- |
| `match_id`, `side` | The match and the side (`1` or `2`). |
| `pokemon` | Its team-preview name, as in `matches.csv`. |
| `revealed_as` | The form it entered battle as. That settles forms team preview hides: of 3,683 Urshifu sent out, 2,921 were Rapid Strike. |
| `item`, `ability`, `tera` | The first item, ability and Tera type it showed, if any. |
| `moves` | Every move it chose, `/`-separated. |

It covers 75,124 Pokémon from the 10,026 matches that reached the battle under standard rules. Every side brings four, and all four were seen for 81% of sides. On the rest, a Pokémon that was brought but never switched in left no trace. At least one move is known for 90% of Pokémon, an ability for 41%, an item for 33% and a Tera type for 21%. Everything here is what the battle happened to show. Flutter Mane showed an item in 1,783 of the 3,942 times it was sent out, and 1,438 of those were Booster Energy.

Who owns a revealed item or ability isn't always the Pokémon on the line. `-damage|p2a: Grimmsnarl|…|[from] item: Rocky Helmet|[of] p1b: Amoonguss` is Amoonguss's helmet. The rules in `vgc/data.py` come from surveying every line shape in the 10,278 replays: heals belong to the healed Pokémon except Hospitality, item thieves own the ability and their victim owns the item, veils belong to the ally that blocks, and after Skill Swap, Mummy, Transform or Worry Seed a Pokémon's abilities and moves are borrowed until it switches out. Zoroark's Illusion is undone when it's revealed. After these rules no side has more than four Pokémon sent out, and the rarest abilities left on common Pokémon are all ones they can legally have.

The models don't use this table yet. It's recorded during the battle, so a Pokémon that fainted early shows less, and using it to predict the winner would leak the outcome.

`data/output/pokemon_regE.txt` is the species list the 2023 notebook scraped from Serebii. It's used to group forms for the Species Clause. It predates Indigo Disk, so 12 species Showdown allowed by December (Incineroar, Walking Wake, Comfey, Kingdra, the Sinnoh starters and Perrserker) aren't on it. `prepare` lists them.

## What changed from the 2023 notebooks

The notebooks reported 56% and 60% test accuracy and produced teams like Typhlosion, Morpeko, Ambipom, Toxicroak, Pichu and Quagsire. Four problems were behind that:

1. **Names were cut at the first hyphen.** The scraper's regex stopped at `-`, so Chi-Yu, Chien-Pao, Ting-Lu and Wo-Chien became "Chi", "Chien", "Ting" and "Wo". Every form merged into its base too: the four Ogerpon masks, Landorus-Therian and Landorus, all the Rotom forms. Replay ids and dates weren't saved, and re-running the scraper appended to the same CSV, which left 560 exact duplicate rows.
2. **The search maximized the losing score.** The label was `winner - 1`, which is 1 when player 2 won, and the model's output was `judge(p1) - judge(p2)`. Training made a high judge score mean "this team loses," and the genetic search maximized it. The search also used float genes, so it could produce ids outside the vocabulary and the same Pokémon twice (the 2023 output has two Morpeko).
3. **The two compared models were one model.** `model` and `model_stratified` wrapped the same `judge`, so training the second continued from the first's weights.
4. **The test set leaked.** The split was by row, so a matchup played more than once could land on both sides. Re-running the notebook's own split on its CSV, 287 of the 2,877 test rows (10.0%) had the same matchup in training, and 182 of those were identical rows.

Here's what replaced each:

1. Team-preview names keep their forms (`Ogerpon-Hearthflame`, `Chi-Yu`, `Tauros-Paldea-Aqua`). Every match keeps its replay id and start time, and duplicates are removed.
2. Every model is trained on "did player 1 win," so a higher strength always means more likely to win. A test checks this for each model. The search works on integer ids and only builds teams of six distinct, legal species.
3. Each model is a fresh object with its own parameters. A test trains several in a row and checks the first one's weights don't change.
4. Splits hold out whole matchups, and the code checks no matchup is on both sides. Results also come from a split that tests on the most recent games and one that tests on players never seen in training.

## Models

Every model gives a team a strength `f`, and the chance team A beats team B is `sigmoid(f(A) - f(B))`. So one search and one explanation method work for all of them.

| Model | How it scores a team |
| --- | --- |
| `popularity` | Baseline. The average log usage of the six in the training games. |
| `winrate` | Baseline. The average win rate of the six, pulled toward 50% by 20 pseudo-games. Its scale is fit on out-of-fold rates, because a Pokémon's in-sample rate already contains the result it's predicting. |
| `bradley_terry` | Logistic regression on which Pokémon each side brought. Strength is the sum of six learned weights. L2 strength is picked by 5-fold cross-validation over matchup groups. |
| `synergy` | `bradley_terry` plus one weight for each pair of teammates seen together at least 30 times, so cores like Dondozo + Tatsugiri can be worth more than their parts. |
| `siamese` | The 2023 neural judge with the label fixed: embed each Pokémon, average the six, a 16-unit ReLU layer, one output. It's rebuilt in NumPy, with 32-dimensional embeddings instead of 256, no dropout, and early stopping on held-out matchups instead of 100 fixed epochs. A finite-difference test checks its gradients. |

`recommend` runs a genetic search (200 teams, 80 generations, crossover from two parents' Pokémon, random mutation, top 10% kept) that maximizes the chosen model's strength. Every team it returns has six distinct species (Species Clause, so no two Ogerpon masks), only Pokémon that appear in the replays and aren't banned in Regulation E, every `--lock`, and no `--exclude`. Each returned team is checked against those rules before it's printed.

## Results

Full tables are in [`results/evaluation.md`](./results/evaluation.md). Every split holds out about 20% of matches, and no matchup is on both sides:

- **matchup**: random matchups go to test (8,074 train, 2,035 test).
- **time**: the most recent matchups go to test (8,087 train, 2,022 test, from 2023-12-15 to 2024-01-07).
- **player**: 3,163 of the 7,073 accounts (45%) are held out. Test is matches between two held-out accounts, training is matches with neither. The 4,909 matches between the groups are dropped, and so are 9 test matches whose matchup also appears in training (3,103 train, 2,088 test). No account is on both sides.
- **matchup, training cut to 3,103**: the matchup split with training shrunk to the player split's size, so the two can be compared fairly.

Predicting the winner from team preview, with all the training data:

| Model | Accuracy (matchup) | Log loss (matchup) | AUC (matchup) | Accuracy (time) | Log loss (time) | AUC (time) |
| --- | --- | --- | --- | --- | --- | --- |
| coin flip | 50.0% | 0.693 | 0.500 | 50.0% | 0.693 | 0.500 |
| popularity | 52.3% | 0.692 | 0.530 | 52.9% | 0.690 | 0.548 |
| winrate | 56.2% | 0.682 | 0.593 | 52.6% | 0.693 | 0.543 |
| bradley_terry | 57.7% | 0.679 | 0.599 | 53.7% | 0.693 | 0.552 |
| **synergy** | **58.5%** | **0.666** | **0.627** | **56.7%** | **0.683** | **0.588** |
| siamese | 57.7% | 0.680 | 0.601 | 55.0% | 0.701 | 0.552 |

Accuracy has a 95% interval of about ±2.2 points at this test size. To compare models fairly, `evaluate` also takes each model's per-match log loss minus the better baseline's and bootstraps whole matchups:

- On the matchup split, `synergy` is the only model whose gain over the `winrate` baseline is clear of zero: 0.016, 95% interval 0.007 to 0.024. `bradley_terry` (0.003, -0.000 to 0.006) and `siamese` (0.002, -0.005 to 0.008) aren't.
- On the time split nothing clearly beats the `popularity` baseline. `synergy` gains 0.008 (-0.003 to 0.019), and `siamese` does worse (-0.010, -0.022 to 0.000).

Holding out accounts, at equal training size:

| Model | Accuracy (player) | Log loss (player) | AUC (player) | Accuracy (control) | Log loss (control) | AUC (control) |
| --- | --- | --- | --- | --- | --- | --- |
| popularity | 50.5% | 0.694 | 0.513 | 52.2% | 0.692 | 0.531 |
| winrate | 54.9% | 0.688 | 0.557 | 54.4% | 0.689 | 0.549 |
| bradley_terry | 55.0% | 0.688 | 0.561 | 53.3% | 0.691 | 0.547 |
| synergy | 55.1% | 0.688 | 0.569 | 54.7% | 0.687 | 0.571 |
| siamese | 53.3% | 0.693 | 0.546 | 53.5% | 0.692 | 0.541 |

Unseen accounts are about as predictable as unseen matchups when both get 3,103 training matches. So the matchup results above aren't inflated by the same accounts appearing in training and test. The drop from 58.5% to about 55% comes from training on 2.6 times fewer matches, and at this size no model's gain over `winrate` is clear of zero (`synergy`: 0.000, -0.007 to 0.007 on the player split).

So team preview carries a small, real signal about who wins, mostly through pairs of teammates. It needs thousands of matches to show up, and it weakens when you predict later games. The 2023 neural judge, once its label is fixed, does no better than adding up per-Pokémon weights.

The recommendations are harder to check. In each split, every model trained on the training games picked its best team, and `evaluate` looked at how test-set teams sharing 4+ of those Pokémon did:

| Split | Model's pick | Model's estimate | Similar test teams (accounts) | They won |
| --- | --- | --- | --- | --- |
| matchup | popularity: Arcanine-Hisui, Flutter Mane, Iron Hands, Rillaboom, Tornadus, Urshifu | 53.9% | 485 (295) | 57.1% ± 4.4 |
| matchup | synergy: Flutter Mane, Garganacl, Kingambit, Ogerpon-Cornerstone, Rillaboom, Tornadus | 85.9% | 24 (15) | 24 of 24 |
| time | popularity: same team | 53.1% | 312 (166) | 55.8% ± 5.5 |
| time | synergy: Chi-Yu, Flutter Mane, Iron Hands, Landorus, Ogerpon-Cornerstone, Urshifu | 86.9% | 49 (18) | 63.3% ± 13.5 |
| player | popularity: same team | 54.8% | 457 (236) | 53.6% ± 4.6 |
| player | synergy: Chi-Yu, Cresselia, Farigiraf, Iron Hands, Ursaluna, Urshifu | 81.9% | 15 (12) | 46.7% ± 25.2 |

The matchup split's 24 wins out of 24 aren't evidence. 14 of those 15 accounts belong to the fresh-account run described under Limitations, and 12 of them also played in the training games. On the player split, where every test account is new, `synergy`'s pick did no better than the most popular team. The model's estimates run far above anything measured, and there are too few similar held-out teams to show its picks beat the most popular team. Treat recommendations as teams worth testing, not as proven better teams.

## Example recommendations

`python -m vgc recommend` with the default `synergy` model trained on every match (first and third of three teams shown):

```
Team 1: estimated win rate vs the field 87.1% (synergy)
  Pokémon                contribution   teams  their win rate
  Chi-Yu                      +8.5 pts    2053           54.0%
  Farigiraf                   +6.2 pts    1372           53.9%
  Landorus                   +12.0 pts     896           56.9%
  Ogerpon-Cornerstone        +12.6 pts     359           60.4%
  Tornadus                    +5.5 pts    5425           51.8%
  Urshifu                     +8.2 pts    5995           51.6%
  66 teams from 21 players in the data share 4+ of these Pokémon; they won 75.8%.

Team 3: estimated win rate vs the field 86.8% (synergy)
  Pokémon                contribution   teams  their win rate
  Brambleghast                +5.9 pts     362           59.1%
  Chi-Yu                      +8.5 pts    2053           54.0%
  Landorus                   +11.4 pts     896           56.9%
  Ogerpon-Cornerstone        +12.6 pts     359           60.4%
  Tornadus                    +5.7 pts    5425           51.8%
  Urshifu                     +8.6 pts    5995           51.6%
  124 teams from 40 players in the data share 4+ of these Pokémon; they won 69.4%.
```

With `--lock Dondozo --lock Tatsugiri --exclude "Flutter Mane"`:

```
Team 1: estimated win rate vs the field 82.1% (synergy)
  Pokémon                contribution   teams  their win rate
  Chi-Yu                      +8.0 pts    2053           54.0%
  Cresselia                   +9.5 pts    1036           47.6%
  Dondozo                     +7.1 pts     778           50.9%
  Farigiraf                  +11.3 pts    1372           53.9%
  Gholdengo                  +11.5 pts    3233           50.6%
  Tatsugiri                   +7.3 pts     708           52.4%
  17 teams from 10 players in the data share 4+ of these Pokémon; they won 64.7%.
```

How to read each number:

- **Estimated win rate vs the field**: the model's average predicted chance of beating each of the 20,218 teams brought in the dataset, from team preview alone. It's a ranking score, and it's optimistic: the search picks the teams the model rates highest, which includes the ones it overrates.
- **Contribution**: how many points the estimate drops if that slot is left blank (the value the model gives a Pokémon it never saw). It includes that Pokémon's pair weights with the other five.
- **Teams / their win rate**: how many teams in the data included that Pokémon and how often they won. This is a plain count with no model involved.
- **Similar teams**: how many teams in the data share at least 4 of the six, how many players (accounts) brought them, and how often they won. Every recommendation needs similar teams from at least 10 players (`--min-support`), so one player repeating a team can't vouch for it alone. It's a closer look at reality than the estimate, though it's in-sample, and one person on several accounts still counts several times (see Limitations). For the Dondozo team, the model says 82.1% and the 17 similar teams won 64.7%.

Every Pokémon the search may pick on its own appeared in at least 100 teams (`--min-games`), and locked Pokémon are allowed below that.

## Limitations

- **No moves, items, abilities, Tera types, natures or stat spreads.** Two players with the same six can run completely different sets, and the model sees them as one team. This is the biggest gap, and it's why accuracy tops out near 58%.
- **Team preview, not the four brought.** Each side picks four of its six after seeing the other team, and the models never see which four. `sets.csv.gz` records the four that were sent out, but no model uses it yet.
- **Hidden forms.** Team preview shows `Urshifu-*` for both Single Strike and Rapid Strike, so the models treat them as one Pokémon, and the same goes for the Greninja forms. `sets.csv.gz` has the real form whenever it was sent out.
- **Unusual games are still in.** The 21 custom-rule games and 62 team-preview forfeits are flagged in `matches.csv` but still used for training and evaluation.
- **Player skill counts as team strength, and accounts aren't people.** A strong player makes their team look strong. The player split and the player-based evidence rule handle what account ids can show. For example, all 22 games of one exact six (Annihilape, Maushold, Regieleki, Rillaboom, Tornadus, Urshifu) came from one account, and now count once. They can't handle one person on several accounts. The 94 teams sharing 4+ Pokémon with Flutter Mane, Garganacl, Maushold, Ogerpon-Cornerstone, Rillaboom and Tornadus won 93 times between December 7 and 23, across 27 accounts. 18 of those accounts started at 1000, the rating every new account gets, most played 1 to 4 games, and on December 22 four of them played back to back between 20:12 and 21:21 without overlapping. That fits one person cycling fresh accounts and beating beginners, and each account gets its own hash. Half of rated games include a player below 1,172, and 6.8% include an account at exactly 1000.
- **Optimistic scores.** Searching for the highest-rated team rewards the model's overestimates. In the examples above, Team 1's estimate is 87.1% and its similar teams won 75.8%, Team 3's is 86.8% against 69.4%, and the Dondozo team's is 82.1% against 64.7%. On held-out data (Results), no estimate has been confirmed.
- **A narrow window.** 98% of matches are from December 2023, the end of Regulation E. They're public replays only, and 31% are unrated games whose players' strength is unknown.
- **No battle simulation.** Nothing here plays a battle out, so a recommendation is a team-preview pattern, not a tested game plan.
- **Regulation E only.** Other formats need their own replays and a new species list.

## Project layout

```
vgc/collect.py      download replays from Showdown (one-time; already done)
vgc/data.py         parse team preview and battle reveals, dedupe, legal-species checks, leak-free splits
vgc/models.py       baselines, Bradley-Terry, synergy and siamese models
vgc/search.py       genetic search over legal teams
vgc/pipeline.py     fitting, recommending, explaining and evaluating
vgc/__main__.py     the command line
tests/              parsing, splitting, model direction, gradient check, search
data/raw/           the replay snapshot
data/processed/     the clean match table and the revealed sets
results/            evaluation output
```

The two notebooks are the original 2023 coursework (Insper, Machine Learning, Prof. Fabio Ayres). They're kept as they were for reference, with their saved outputs. `vgc/` replaces them, `data/output/matches.csv` is their lossy match table, and the TensorFlow and Jupyter setup they needed is no longer part of `requirements.txt`.

## Contributors

- [@G3mha](https://github.com/G3mha)
- [@AntonioAEMartins](https://github.com/AntonioAEMartins)
- [@rafakatri](https://github.com/rafakatri)

## License

The code and docs are under the [MIT License](./LICENSE). The replay data in `data/raw/` comes from public Pokémon Showdown replays.
