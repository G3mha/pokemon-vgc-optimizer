# Pokémon VGC Team Builder

![Hero](./img/hero.jpg)

This project recommends six-Pokémon teams for VGC Regulation E, the doubles format Pokémon Showdown ran as `gen9vgc2023regulatione`. It learns from 10,109 matches in public Showdown replays, played from September 2023 to January 2024, which teams tend to beat which. Then it searches for teams its model rates highly.

It only sees team preview: the six Pokémon each player brought and who won. It doesn't see moves, items, abilities, Tera types, natures or EVs, so read every number below as "what team preview alone can tell you."

New to VGC? Start with the [basics guide](./docs/vgc-basics.md).

## Quick start

You need Python 3.12 or newer.

```bash
git clone https://github.com/G3mha/Pokemon-VGC-Team-Builder.git
cd Pokemon-VGC-Team-Builder
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m vgc prepare     # replay snapshot -> data/processed/matches.csv
python -m vgc evaluate    # train every model on held-out splits -> results/evaluation.md
python -m vgc train       # fit the default model on every match -> models/
python -m vgc recommend   # search for teams
python -m pytest          # 15 tests
```

None of these touch the network. The replays are already in the repo, and every step is seeded, so a fresh checkout gives the same matches, metrics and teams that are written below.

Lock in Pokémon you want, rule out ones you don't, or pick another model:

```bash
python -m vgc recommend --lock Dondozo --lock Tatsugiri --exclude "Flutter Mane"
python -m vgc train --model synergy && python -m vgc recommend --model synergy
```

`python -m vgc collect --force` downloads the replays again and replaces the snapshot. You don't need it, and Showdown deletes replays over time, so a new download won't match this one exactly.

## Data

`data/raw/regE_replays.jsonl.gz` (487 KB) holds all 10,278 public `gen9vgc2023regulatione` replays that Showdown's replay search returned on 2026-12-04. Each line keeps the replay id, the start and upload times, both players' ladder ratings when the game was rated, the team-preview lines and the result. Usernames and the turn-by-turn log aren't kept.

`python -m vgc prepare` turns that into `data/processed/matches.csv`, one row per battle:

| Column | Meaning |
| --- | --- |
| `match_id` | Showdown replay id. `https://replay.pokemonshowdown.com/<match_id>` opens the replay. |
| `played_at` | When the battle started (UTC). |
| `p1_elo`, `p2_elo` | Ladder ratings at the start, empty for unrated games (31%). |
| `winner` | `1` or `2`. |
| `p1_1` ... `p2_6` | Each side's six Pokémon, sorted by name. |

What `prepare` does on the way:

- Takes names from team preview and keeps their forms, so `Ogerpon-Hearthflame`, `Chi-Yu`, `Landorus-Therian` and `Tauros-Paldea-Aqua` each stay distinct.
- Uses the base species where team preview hides the form (`Urshifu-*`, `Greninja-*`). Purely cosmetic forms merge too: Tatsugiri's shapes, Vivillon patterns, East Sea Gastrodon, Maushold's family of four, and the others listed in `vgc/data.py`. Squawkabilly colours merge as well, though they differ in one possible ability.
- Drops 168 replays where a team didn't have exactly six Pokémon (VGC allows four to six) and 1 played with custom rules that broke the Species Clause (four Crawdaunt).
- Removes duplicates: the same battle saved under two replay ids, or the same start time with the same teams. This snapshot had none. The 560 duplicates in the 2023 CSV came from re-running the old scraper into the same file.
- Stops if a team contains a Pokémon banned in Regulation E (restricted legendaries and mythicals).

That leaves 10,109 matches with 517 distinct Pokémon and forms, played from 2023-09-23 to 2024-01-07. 9,935 of them (98%) are from December 2023, because Showdown's search now returns few older replays. So this is the end of Regulation E's run, after Indigo Disk came out, and not the whole format.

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
4. Splits hold out whole matchups, and the code checks no matchup is on both sides. Results also come from a second split that tests on the most recent games.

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

Full tables are in [`results/evaluation.md`](./results/evaluation.md). Two splits, each holding out 20% of matches with no matchup on both sides:

- **matchup**: random matchups go to test (8,074 train, 2,035 test).
- **time**: the most recent matchups go to test (8,087 train, 2,022 test, from 2023-12-15 to 2024-01-07).

Predicting the winner from team preview:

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

So team preview carries a small, real signal about who wins, mostly through pairs of teammates, and it weakens when you predict later games. The 2023 neural judge, once its label is fixed, does no better than adding up per-Pokémon weights.

The recommendations are harder to check. In each split, every model trained on the training games picked its best team, and `evaluate` looked at how test-set teams sharing 4+ of those Pokémon did:

| Model's pick | Split | Model's estimate | Similar test teams | They won |
| --- | --- | --- | --- | --- |
| popularity: Arcanine-Hisui, Flutter Mane, Iron Hands, Rillaboom, Tornadus, Urshifu | matchup | 53.9% | 485 | 57.1% ± 4.4 |
| synergy: Kingambit, Maushold, Ogerpon-Cornerstone, Rillaboom, Tornadus, Urshifu | matchup | 86.7% | 14 | 78.6% ± 21.5 |
| popularity: same team | time | 53.1% | 312 | 55.8% ± 5.5 |
| synergy: Chi-Yu, Farigiraf, Iron Hands, Landorus, Ursaluna, Urshifu | time | 88.1% | 0 | n/a |

The model's estimates run far above anything measured, and there are too few similar held-out teams to show its picks beat the most popular team. Treat recommendations as teams worth testing, not as proven better teams.

## Example recommendations

`python -m vgc recommend` with the default `synergy` model trained on every match (first and third of three teams shown):

```
Team 1: estimated win rate vs the field 88.5% (synergy)
  Pokémon                contribution   teams  their win rate
  Garganacl                   +6.8 pts     400           48.8%
  Maushold                    +8.2 pts     542           51.1%
  Ogerpon-Cornerstone        +10.5 pts     359           60.4%
  Rillaboom                  +13.1 pts    4061           52.5%
  Tornadus                   +14.0 pts    5425           51.8%
  Urshifu                     +6.8 pts    5995           51.6%
  55 teams in the data share 4+ of these Pokémon; they won 90.9%.

Team 3: estimated win rate vs the field 87.2% (synergy)
  Pokémon                contribution   teams  their win rate
  Landorus                    +5.5 pts     896           56.9%
  Maushold                    +8.9 pts     542           51.1%
  Ogerpon-Cornerstone        +14.2 pts     359           60.4%
  Rillaboom                   +6.9 pts    4061           52.5%
  Tornadus                    +8.4 pts    5425           51.8%
  Urshifu                    +11.6 pts    5995           51.6%
  311 teams in the data share 4+ of these Pokémon; they won 56.6%.
```

With `--lock Dondozo --lock Tatsugiri --exclude "Flutter Mane"`:

```
Team 1: estimated win rate vs the field 78.0% (synergy)
  Pokémon                contribution   teams  their win rate
  Chi-Yu                      +9.1 pts    2053           54.0%
  Chien-Pao                   +6.3 pts    2880           49.9%
  Dondozo                     +5.1 pts     778           50.9%
  Landorus                    +9.2 pts     896           56.9%
  Sinistcha                  +10.8 pts    2023           49.9%
  Tatsugiri                   +6.6 pts     708           52.4%
  33 teams in the data share 4+ of these Pokémon; they won 42.4%.
```

How to read each number:

- **Estimated win rate vs the field**: the model's average predicted chance of beating each of the 20,218 teams brought in the dataset, from team preview alone. It's a ranking score, and it's optimistic: the search picks the teams the model rates highest, which includes the ones it overrates.
- **Contribution**: how many points the estimate drops if that slot is left blank (the value the model gives a Pokémon it never saw). It includes that Pokémon's pair weights with the other five.
- **Teams / their win rate**: how many teams in the data included that Pokémon and how often they won. This is a plain count with no model involved.
- **Similar teams**: how many teams in the data share at least 4 of the six, and how often they won. Every recommendation needs at least 30 of these (`--min-support`), so its score rests on real games. It's a closer look at reality than the estimate, though it's in-sample, and a few players repeating one team can dominate it (see Limitations). For the Dondozo team, the model says 78% and the 33 similar teams won 42.4%.

Every Pokémon the search may pick on its own appeared in at least 100 teams (`--min-games`), and locked Pokémon are allowed below that.

## Limitations

- **No moves, items, abilities, Tera types, natures or stat spreads.** Two players with the same six can run completely different sets, and the model sees them as one team. This is the biggest gap, and it's why accuracy tops out near 58%.
- **Team preview, not the four brought.** Each side picks four of its six after seeing the other team, and the model never sees which four.
- **Hidden forms.** Team preview shows `Urshifu-*` for both Single Strike and Rapid Strike, so they're one Pokémon here, and so are the Greninja forms.
- **Player skill counts as team strength.** A strong player makes their team look strong, and a few players repeating one team can fill the "similar teams" count. Two cases from this data:
  - The 94 teams sharing 4+ Pokémon with Flutter Mane, Garganacl, Maushold, Ogerpon-Cornerstone, Rillaboom and Tornadus (the default run's second team) won 93 times between December 7 and 23. Their ladder ratings keep resetting to 1000, the starting rating, and climbing to about 1,130. That pattern fits one player on fresh accounts beating beginners.
  - 22 of Team 1's 55 similar teams are one exact six (Annihilape, Maushold, Regieleki, Rillaboom, Tornadus, Urshifu), played between December 12 and 23 at ratings 1,163 to 1,381 and winning 21 times.

  Usernames aren't stored, so neither case can be traced to a player, and the splits hold out matchups, not players. Games from one player's run can sit on both sides. Half of rated games include a player below 1,172, and 6.8% include a brand-new account at exactly 1000.
- **Optimistic scores.** Searching for the highest-rated team rewards the model's overestimates. Team 3's estimate is 87.2% and its 311 similar teams won 56.6%. The Dondozo team's is 78.0% against 42.4%. On held-out data (Results) no estimate has been confirmed.
- **A narrow window.** 98% of matches are from December 2023, the end of Regulation E. They're public replays only, and 31% are unrated games whose players' strength is unknown.
- **No battle simulation.** Nothing here plays a battle out, so a recommendation is a team-preview pattern, not a tested game plan.
- **Regulation E only.** Other formats need their own replays and a new species list.

## Project layout

```
vgc/collect.py      download replays from Showdown (one-time; already done)
vgc/data.py         parse team preview, dedupe, legal-species checks, leak-free splits
vgc/models.py       baselines, Bradley-Terry, synergy and siamese models
vgc/search.py       genetic search over legal teams
vgc/pipeline.py     fitting, recommending, explaining and evaluating
vgc/__main__.py     the command line
tests/              parsing, splitting, model direction, gradient check, search
data/raw/           the replay snapshot
data/processed/     the clean match table
results/            evaluation output
```

The two notebooks are the original 2023 coursework (Insper, Machine Learning, Prof. Fabio Ayres). They're kept as they were for reference, with their saved outputs. `vgc/` replaces them, `data/output/matches.csv` is their lossy match table, and the TensorFlow and Jupyter setup they needed is no longer part of `requirements.txt`.

## Contributors

- [@G3mha](https://github.com/G3mha)
- [@AntonioAEMartins](https://github.com/AntonioAEMartins)
- [@rafakatri](https://github.com/rafakatri)
