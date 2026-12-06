# Pokémon VGC Optimizer

![Two players at the 2022 Pokémon World Championships in London](./img/hero.jpg)

This project recommends six-Pokémon teams for VGC Regulation E, the doubles format Pokémon Showdown ran as `gen9vgc2023regulatione`. It learns which teams tend to beat which from 10,026 matches in public Showdown replays, played from September 2023 to January 2024. Then it searches for teams its model rates highly.

For each match it only knows the two teams at team preview and who won. Team preview is the screen where both players see each other's six Pokémon, before each picks four to use. The models don't see moves, items, abilities, Tera types, natures or EVs, so read every number below as "what team preview alone can tell you."

It started in 2023 as a course project in Jupyter notebooks. The `vgc` package rebuilds it and fixes the bugs listed in [What changed from the 2023 notebooks](#what-changed-from-the-2023-notebooks).

New to VGC? The [basics guide](./docs/vgc-basics.md) explains team preview, sets, Showdown and the other terms used here.

## What it found

- Team preview carries a small signal about who wins. The best model, `synergy`, picks the winner of 58.2% of matches between pairs of teams it never saw, against 54.6% for a baseline that averages each Pokémon's win rate. A model that scores single Pokémon isn't clearly better than that baseline, so the edge comes from scoring pairs of teammates.
- The signal weakens on later games, and with the 3,166 training matches that split leaves, it doesn't show up on games between players the model never saw. So part of the edge comes from players who also played in the training games.
- The 2023 neural network, once its bugs are fixed, does no better than adding up one weight per Pokémon.
- The model's favorite teams get estimates of 82 to 87%, and similar teams in the data won 65 to 79%. On held-out games there were too few similar teams to confirm any pick, so treat a recommendation as a team worth testing.

[Results](#results) has the numbers behind each of these.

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
python -m pytest          # 28 tests
```

None of these touch the network. The replays are already in the repo, and every step is seeded, so a fresh checkout gives the same matches, metrics and teams that are written below. A GitHub Actions job ([`reproduce.yml`](./.github/workflows/reproduce.yml)) checks the data and `results/` on every push: it rebuilds them on Linux and fails if any committed file changes.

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

Usernames, chat and nicknames aren't kept. Each nickname in a battle line is replaced by the species it belongs to. The hash only groups matches by player. It doesn't make anyone anonymous, since the replay id opens the public replay, usernames included. The replays were fetched again on 2026-12-05 to add the hashes and battle lines, and every one came back with the same contents.

`python -m vgc prepare` turns that into `data/processed/matches.csv`, one row per battle:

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
- Removes duplicates: the same battle saved under two replay ids, or the same start time with the same teams. This snapshot had none.
- Stops if a team contains a Pokémon banned in Regulation E (restricted legendaries and mythicals).
- Drops 21 games played with custom rules (Tera Type Preview, Protean Palace, which gives every Pokémon Protean, Scalemons, and a few more), since they aren't Regulation E as the ladder played it. It also drops 62 that ended in a forfeit at team preview, before any Pokémon was sent out, since the teams never played.

That leaves 10,026 matches with 516 distinct Pokémon and forms, played from 2023-09-23 to 2024-01-07. 9,854 of them (98%) are from December 2023, because Showdown's search now returns few older replays. So the data shows the last few weeks of Regulation E on Showdown. October and November are barely in it. The matches come from 7,037 accounts. Half played once, and the busiest 10% brought 40% of all teams.

To study stronger players only, `python -m vgc prepare --min-elo 1300` keeps rated games where both players started at 1,300 or higher. Unrated games are dropped too, since there's no rating to check. It rewrites `data/processed/matches.csv`, so `evaluate`, `train` and `recommend` all use the filtered set until you run plain `prepare` again. [Stronger players only](#stronger-players-only) shows what it does to the results.

`data/output/pokemon_regE.txt` is the species list the 2023 notebook scraped from Serebii in November 2023. It's used to group forms for the Species Clause. Eleven species in the replays aren't on it: Comfey, Kingdra, Perrserker, Walking Wake, and seven from the Sinnoh starter lines (Grotle, Torterra, Monferno, Infernape, Piplup, Prinplup and Empoleon). `prepare` lists them.

### What each Pokémon revealed in battle

`prepare` also writes `data/processed/sets.csv.gz` (pandas reads it directly), one row per Pokémon a side actually sent out:

| Column | Meaning |
| --- | --- |
| `match_id`, `side` | The match and the side (`1` or `2`). |
| `pokemon` | Its team-preview name, as in `matches.csv`. |
| `revealed_as` | The form it entered battle as. That settles forms team preview hides: of 3,683 Urshifu sent out, 2,921 were Rapid Strike. |
| `item`, `ability`, `tera` | The first item, ability and Tera type it showed, if any. |
| `moves` | Every move it chose, `/`-separated. |

It covers 75,124 Pokémon from all 10,026 matches. Every side brings four, and all four were seen for 81% of sides. On the rest, a Pokémon that was brought but never switched in left no trace. At least one move is known for 90% of Pokémon, an ability for 41%, an item for 33% and a Tera type for 21%. Everything here is what the battle happened to show. Flutter Mane showed an item in 1,783 of the 3,942 times it was sent out, and 1,438 of those were Booster Energy.

Who owns a revealed item or ability isn't always the Pokémon on the line. `-damage|p2a: Grimmsnarl|…|[from] item: Rocky Helmet|[of] p1b: Amoonguss` is Amoonguss's helmet. The rules in `vgc/data.py` come from surveying every line shape in the 10,278 replays:

- A heal belongs to the healed Pokémon, except Hospitality, which belongs to the healer.
- When an ability steals an item, the thief owns the ability and its victim owns the item.
- A veil belongs to the ally that blocks.
- After Skill Swap, Mummy, Transform or Worry Seed, a Pokémon's abilities and moves are borrowed until it switches out.
- Zoroark's Illusion is undone when it's revealed.

After these rules no side has more than four Pokémon sent out, and the rarest abilities left on common Pokémon are all ones they can legally have.

The models don't use this table yet. It's recorded during the battle, so a Pokémon that fainted early shows less, and using it to predict the winner would leak the outcome.

## What changed from the 2023 notebooks

The notebooks reported 56% and 60% test accuracy and produced teams like Typhlosion, Morpeko, Ambipom, Toxicroak, Pichu and Quagsire. Four problems were behind that:

1. **Names were cut at the first hyphen.** The scraper's regex stopped at `-`, so Chi-Yu, Chien-Pao, Ting-Lu and Wo-Chien became "Chi", "Chien", "Ting" and "Wo". Every form merged into its base too: the four Ogerpon masks, Landorus-Therian and Landorus, all the Rotom forms. Replay ids and dates weren't saved, and re-running the scraper appended to the same CSV, which left 560 exact duplicate rows.
2. **The search maximized the losing score.** The label was `winner - 1`, which is 1 when player 2 won. A network called `judge` scored each team, and the model's output was `judge(p1) - judge(p2)`. Training made a high judge score mean "this team loses," and the genetic search maximized it. The search also stored teams as floats, so it could produce Pokémon ids that don't exist and the same Pokémon twice (the 2023 output has two Morpeko).
3. **The two compared models were one model.** The notebook's `model` and `model_stratified` wrapped the same `judge`, so training the second continued from the first's weights.
4. **The test set leaked.** The split was by row, so a matchup (the same two teams, whichever side each was on) played more than once could land on both sides. Re-running the notebook's own split on its CSV, 287 of the 2,877 test rows (10.0%) had the same matchup in training, and 182 of those were identical rows. So the 56% and 60% were partly measured on games the model had trained on.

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

- **matchup**: random matchups go to test (8,021 train, 2,005 test).
- **time**: the most recent matchups go to test (8,021 train, 2,005 test, from 2023-12-15 to 2024-01-07).
- **player**: 3,147 of the 7,037 accounts (45%) are held out. Test is matches between two held-out accounts, training is matches with neither. The 4,923 matches between the groups are dropped, and so are 9 test matches whose matchup also appears in training (3,166 train, 1,928 test). No account is on both sides.
- **control**: the matchup split with training cut to 3,166 matches, the player split's size, so the two can be compared fairly. `evaluation.md` calls it "matchup (training cut to 3166)".

Predicting the winner from team preview, with all the training data:

| Model | Accuracy (matchup) | Log loss (matchup) | AUC (matchup) | Accuracy (time) | Log loss (time) | AUC (time) |
| --- | --- | --- | --- | --- | --- | --- |
| coin flip | 50.0% | 0.693 | 0.500 | 50.0% | 0.693 | 0.500 |
| popularity | 51.0% | 0.693 | 0.517 | 52.8% | 0.690 | 0.547 |
| winrate | 54.6% | 0.685 | 0.572 | 52.4% | 0.693 | 0.542 |
| bradley_terry | 55.8% | 0.684 | 0.578 | 53.4% | 0.693 | 0.551 |
| **synergy** | **58.2%** | **0.665** | **0.623** | **56.6%** | **0.683** | **0.587** |
| siamese | 54.7% | 0.690 | 0.567 | 53.2% | 0.693 | 0.541 |

Lower log loss is better. It averages -ln of the chance the model gave the actual winner, so a confident wrong guess costs the most, and always saying 50% scores 0.693. AUC is the chance that a match player 1 won got a higher predicted chance than a match player 1 lost, so 0.5 is a coin flip.

Accuracy has a 95% interval of about ±2.2 points at this test size. To compare models more finely, `evaluate` computes each model's **gain**: the better baseline's log loss on each test match minus the model's, averaged over the test set. A positive gain means the model predicted better than the baseline. Bootstrapping whole matchups gives the gain a 95% interval, and a gain is **clear of zero** when that whole interval is on one side of zero.

- On the matchup split, `synergy` is the only model whose gain over the `winrate` baseline is clear of zero: 0.020, 95% interval 0.012 to 0.029. Over five random matchup splits (the last table in `results/evaluation.md`), its gain ranged from 0.012 to 0.024 and was clear of zero every time. `bradley_terry` (0.001, -0.002 to 0.005) isn't, and `siamese` does slightly worse (-0.005, -0.010 to -0.000).
- On the time split nothing clearly beats the `popularity` baseline. `synergy` gains 0.008 (-0.003 to 0.019), and every other model's interval includes zero.

Holding out accounts, at equal training size:

| Model | Accuracy (player) | Log loss (player) | AUC (player) | Accuracy (control) | Log loss (control) | AUC (control) |
| --- | --- | --- | --- | --- | --- | --- |
| popularity | 50.6% | 0.692 | 0.517 | 51.2% | 0.693 | 0.516 |
| winrate | 51.9% | 0.691 | 0.534 | 53.9% | 0.689 | 0.559 |
| bradley_terry | 52.7% | 0.693 | 0.539 | 53.8% | 0.689 | 0.554 |
| synergy | 52.6% | 0.694 | 0.544 | 53.8% | 0.683 | 0.573 |
| siamese | 52.0% | 0.692 | 0.527 | 53.5% | 0.689 | 0.547 |

With 3,166 training matches, accounts the models never saw are harder to predict than matchups they never saw. On the control, `synergy`'s gain over `winrate` is clear of zero (0.006, 0.002 to 0.010). On held-out accounts it isn't (-0.002, -0.009 to 0.004), and no model gets past 52.7% accuracy. One random split could be luck, so `evaluate` repeats both with four more seeds. Across the five, `synergy`'s gain on the control was positive every time and clear of zero twice. On held-out accounts it ranged from -0.012 to 0.000, and once it was clearly below zero. So some of `synergy`'s edge on the matchup split comes from accounts that also played in training, and the matchup numbers above overstate how well it predicts games between new players.

The recommendations are harder to check. In each split, every model trained on the training games picked its best team, and `evaluate` looked at how test-set teams sharing 4+ of those Pokémon did:

| Split | Model's pick | Model's estimate | Similar test teams (accounts) | They won |
| --- | --- | --- | --- | --- |
| matchup | popularity: Arcanine-Hisui, Flutter Mane, Iron Hands, Rillaboom, Tornadus, Urshifu | 54.1% | 431 (273) | 55.7% ± 4.7 |
| matchup | synergy: Clefairy, Maushold, Ogerpon-Cornerstone, Rillaboom, Tornadus, Urshifu | 86.5% | 15 (7) | 13 of 15 |
| time | popularity: same team | 53.0% | 310 (165) | 55.5% ± 5.5 |
| time | synergy: Chi-Yu, Flutter Mane, Iron Hands, Landorus, Ogerpon-Cornerstone, Urshifu | 87.5% | 48 (18) | 62.5% ± 13.7 |
| player | popularity: same team | 53.0% | 444 (243) | 54.1% ± 4.6 |
| player | synergy: Chi-Yu, Gholdengo, Heatran, Iron Bundle, Landorus-Therian, Urshifu | 83.7% | 2 (2) | 0 of 2 |

The matchup split's 13 wins out of 15 come from 7 accounts, and 6 of them also played in the training games, so they aren't new evidence. On the player split, where every test account is new, only 2 held-out teams resembled `synergy`'s pick, and both lost. The model's estimates run far above anything measured, and there are too few similar held-out teams to show its picks beat the most popular team.

### Stronger players only

`prepare --min-elo 1300` keeps 1,927 matches, dropping 3,076 unrated games and 5,023 with a player below 1,300. On those, `synergy`'s gain is clear of zero only on the time split (0.021, 95% interval 0.005 to 0.037). On the matchup split and the control it isn't, and on the player split it's clearly below zero (-0.031, -0.049 to -0.015). At 1,600 only 89 matches remain, too few for any team to meet the recommendation rules, and `evaluate` says so in place of a team.

## Example recommendations

`python -m vgc recommend` with the default `synergy` model trained on every match prints three teams. Here are Teams 1 and 3, since Team 2 differs from Team 1 by one Pokémon:

```
Team 1: estimated win rate vs the field 87.0% (synergy)
  Pokémon                contribution   teams  their win rate
  Brambleghast                +7.5 pts     362           59.1%
  Flutter Mane                +4.7 pts    6610           49.9%
  Iron Hands                 +12.7 pts    6193           49.9%
  Landorus                   +10.4 pts     889           56.9%
  Ogerpon-Cornerstone        +10.5 pts     358           60.3%
  Urshifu                     +9.0 pts    5947           51.5%
  53 teams from 21 players in the data share 4+ of these Pokémon; they won 79.2%.

Team 3: estimated win rate vs the field 86.7% (synergy)
  Pokémon                contribution   teams  their win rate
  Brambleghast                +5.8 pts     362           59.1%
  Chi-Yu                      +8.6 pts    2036           54.1%
  Landorus                   +11.6 pts     889           56.9%
  Ogerpon-Cornerstone        +12.5 pts     358           60.3%
  Tornadus                    +5.5 pts    5387           51.8%
  Urshifu                     +8.8 pts    5947           51.5%
  124 teams from 40 players in the data share 4+ of these Pokémon; they won 69.4%.
```

With `--lock Dondozo --lock Tatsugiri --exclude "Flutter Mane"`:

```
Team 1: estimated win rate vs the field 82.0% (synergy)
  Pokémon                contribution   teams  their win rate
  Chi-Yu                      +8.0 pts    2036           54.1%
  Cresselia                   +9.1 pts    1025           47.4%
  Dondozo                     +7.2 pts     772           51.0%
  Farigiraf                  +11.5 pts    1362           53.7%
  Gholdengo                  +11.5 pts    3210           50.6%
  Tatsugiri                   +7.2 pts     703           52.5%
  17 teams from 10 players in the data share 4+ of these Pokémon; they won 64.7%.
```

How to read each number:

- **Estimated win rate vs the field**: the model's average predicted chance of beating each of the 20,052 teams brought in the dataset, from team preview alone. It's a ranking score, and it runs high (see Optimistic scores under Limitations).
- **Contribution**: how many points the estimate drops if that slot is left blank (the value the model gives a Pokémon it never saw). It includes that Pokémon's pair weights with the other five. The contributions don't add up to the estimate, because each pair weight counts toward both Pokémon and the estimate isn't a sum.
- **Teams / their win rate**: how many teams in the data included that Pokémon and how often they won. This is a plain count with no model involved.
- **Similar teams**: how many teams in the data share at least 4 of the six, how many players (accounts) brought them, and how often they won. Every recommendation needs similar teams from at least 10 players (`--min-support`), so one player repeating a team can't vouch for it alone. It's a closer look at reality than the estimate, though it's in-sample, and one person on several accounts still counts several times (see Limitations).

Every Pokémon the search may pick on its own appeared in at least 100 teams (`--min-games`), and locked Pokémon are allowed below that.

## Limitations

- **No moves, items, abilities, Tera types, natures or stat spreads.** Two players with the same six can run completely different sets, and the model sees them as one team. This is probably the biggest gap, though nothing here measures it.
- **The models don't know which four were used.** Each side picks four of its six after seeing the other team. `sets.csv.gz` records the four that were sent out, but no model uses it yet.
- **Hidden forms.** Team preview shows `Urshifu-*` for both Single Strike and Rapid Strike, so the models treat them as one Pokémon, and the same goes for the Greninja forms. `sets.csv.gz` has the real form whenever it was sent out.
- **Player skill counts as team strength.** A strong player makes their team look strong, and on accounts it never saw, `synergy` does no better than the win-rate baseline (see Results). The similar-teams rule counts players, so all 22 games of one exact six (Annihilape, Maushold, Regieleki, Rillaboom, Tornadus, Urshifu), which came from one account, count once.
- **Accounts aren't people.** Nothing here can tell when one person plays on several accounts. The 93 teams sharing 4+ Pokémon with Flutter Mane, Garganacl, Maushold, Ogerpon-Cornerstone, Rillaboom and Tornadus won 92 times between December 7 and 23, across 27 accounts. 17 of those accounts started at 1000, the rating every new account gets, and most played 1 to 4 games. On December 22, four of them played back to back between 20:12 and 21:21 without overlapping. That fits one person cycling through fresh accounts and beating beginners. Half of rated games include a player below 1,172, and 6.6% include an account at exactly 1000.
- **Optimistic scores.** Searching for the highest-rated team rewards the model's overestimates. In the examples above, Team 1's estimate is 87.0% and its similar teams won 79.2%, Team 3's is 86.7% against 69.4%, and the Dondozo team's is 82.0% against 64.7%. On held-out data (Results), no estimate has been confirmed.
- **A narrow window.** 98% of matches are from December 2023, the end of Regulation E. They're public replays only, and 31% are unrated games whose players' strength is unknown.
- **No battle simulation.** Nothing here plays a battle out. A recommendation is six Pokémon that did well together in the data, with no moves or game plan attached.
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
data/output/        the 2023 species list, used for the Species Clause
results/            evaluation output, as Markdown and JSON
models/             trained models, written by `train` (not committed)
docs/               VGC basics
legacy/             the 2023 notebooks and the files they read and wrote
```

The two notebooks in `legacy/` are the original 2023 coursework (Insper, Machine Learning, Prof. Fabio Ayres). They're kept as they were for reference, with their saved outputs. Their input and output files sit next to them in `legacy/data/`, so the notebooks' relative paths still work, and `legacy/data/output/matches.csv` is their lossy match table. The species list is the exception: `vgc` reads it, so it stays at `data/output/pokemon_regE.txt`, and the scraper notebook writes a fresh copy to `legacy/data/output/` when run. `legacy/project_summary.pdf` is the hand-drawn design sketch for the 2023 judge and genetic search. `vgc/` replaces all of it, and the TensorFlow and Jupyter setup the notebooks needed is no longer part of `requirements.txt`.

## Contributors

- [@G3mha](https://github.com/G3mha)
- [@AntonioAEMartins](https://github.com/AntonioAEMartins)
- [@rafakatri](https://github.com/rafakatri)

## License

The code, the docs and the 2023 notebooks in `legacy/` are under the [MIT License](./LICENSE). All three authors agreed to it. The replay data in `data/raw/` comes from public Pokémon Showdown replays.
