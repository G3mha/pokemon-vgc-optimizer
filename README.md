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

`data/raw/regE_replays.jsonl.gz` (3.5 MB) holds all 10,278 public `gen9vgc2023regulatione` replays that Showdown's replay search returned on 2026-12-04. `python -m vgc prepare` drops the 252 that weren't standard Regulation E games, such as teams of fewer than six, custom rules and forfeits at team preview. It writes the rest to `data/processed/matches.csv`, one row per battle with the replay id, start time, both players' ratings, both teams and the winner.

That leaves 10,026 matches played from 2023-09-23 to 2024-01-07. 98% are from December 2023, because Showdown's search now returns few older replays. So the data mostly shows the last few weeks of Regulation E on Showdown. The matches come from 7,037 accounts. Half played once, and the busiest 10% brought 40% of all teams.

Usernames, chat and nicknames aren't kept. Each player's Showdown id is stored as a 12-character SHA-256 hash, which only groups matches by player. It doesn't make anyone anonymous, since the replay id opens the public replay, usernames included.

[`docs/data.md`](./docs/data.md) has the column list, every filter with its count, the moves, items and abilities each Pokémon showed in battle (`data/processed/sets.csv.gz`), and a `--min-elo` option for studying stronger players only.

## What changed from the 2023 notebooks

The notebooks reported 56% and 60% test accuracy and produced teams like Typhlosion, Morpeko, Ambipom, Toxicroak, Pichu and Quagsire. Four bugs were behind that:

1. **Names were cut at the first hyphen.** The scraper's regex stopped at `-`, so Chi-Yu, Chien-Pao, Ting-Lu and Wo-Chien became "Chi", "Chien", "Ting" and "Wo", and every form merged into its base: the four Ogerpon masks, Landorus-Therian and Landorus, all the Rotom forms. Replay ids and dates weren't saved, and re-running the scraper appended to the same CSV, which left 560 exact duplicate rows. Now names keep their forms, every match keeps its replay id and start time, and duplicates are removed.
2. **The search maximized the losing score.** The label was `winner - 1`, which is 1 when player 2 won. A network called `judge` scored each team, and the model's output was `judge(p1) - judge(p2)`. So training made a high judge score mean "this team loses," and the genetic search maximized it. The search also stored teams as floats, so it could produce Pokémon ids that don't exist and the same Pokémon twice (the 2023 output has two Morpeko). Now every model predicts "did player 1 win," a test checks that a higher strength means more likely to win, and the search only builds teams of six distinct, legal species.
3. **The two compared models were one model.** The notebook's `model` and `model_stratified` wrapped the same `judge`, so training the second continued from the first's weights. Now each model is a fresh object with its own parameters.
4. **The test set leaked.** The split was by row, so a matchup (the same two teams, whichever side each was on) played more than once could land on both sides. Re-running the notebook's own split on its CSV, 287 of the 2,877 test rows (10.0%) had the same matchup in training. So the 56% and 60% were partly measured on games the model had trained on. Now splits hold out whole matchups, and two more splits test on the latest games and on players never seen in training.

## Models

Every model gives a team a strength `f`, and the chance team A beats team B is `sigmoid(f(A) - f(B))`. So one search and one explanation method work for all of them.

| Model | How it scores a team |
| --- | --- |
| `popularity` | Baseline. The average log usage of the six in the training games. |
| `winrate` | Baseline. The average win rate of the six, pulled toward 50% by 20 pseudo-games. Its scale is fit on out-of-fold rates, because a Pokémon's in-sample rate already contains the result it's predicting. |
| `bradley_terry` | Logistic regression on which Pokémon each side brought. Strength is the sum of six learned weights. L2 strength is picked by 5-fold cross-validation over matchup groups. |
| `synergy` | `bradley_terry` plus one weight for each pair of teammates seen together at least 30 times, so cores like Dondozo + Tatsugiri can be worth more than their parts. |
| `siamese` | The 2023 neural judge with the label fixed, rebuilt in NumPy: embed each Pokémon, average the six, one 16-unit ReLU layer, one output. |

`recommend` runs a genetic search that maximizes the chosen model's strength. Every team it returns has six distinct species (the Species Clause, so no two Ogerpon masks), only Pokémon that appear in the replays and aren't banned in Regulation E, every `--lock` and no `--exclude`.

## Results

[`results/evaluation.md`](./results/evaluation.md) has the full tables, including log loss and AUC for every model. Each split keeps every matchup on one side only:

- **matchup**: random matchups go to test (8,021 train, 2,005 test).
- **time**: the latest matchups go to test, from 2023-12-15 on (8,021 train, 2,005 test).
- **player**: 45% of accounts are held out. Test is games between two of them, and training is games with neither (3,166 train, 1,928 test).
- **control**: the matchup split with training cut to 3,166 matches, so it can be compared with the player split at equal size.

Accuracy has a 95% interval of about ±2.2 points, too wide to tell most of these models apart. So `evaluate` also scores each prediction with log loss: -ln of the chance the model gave the actual winner, so a confident wrong guess costs the most. A model's **gain** is the better baseline's log loss (`popularity` on the time split, `winrate` on the rest) minus its own, averaged over the test matches, so a positive gain means it predicted better than the baseline. The 95% interval comes from bootstrapping whole matchups, and bold marks a gain that's clear of zero, meaning its whole interval is above zero.

| Model | Accuracy (matchup) | Gain (matchup) | Gain (time) | Gain (player) | Gain (control) |
| --- | --- | --- | --- | --- | --- |
| popularity (baseline) | 51.0% | | | | |
| winrate (baseline) | 54.6% | | | | |
| bradley_terry | 55.8% | 0.001 (-0.002 to 0.005) | -0.003 (-0.011 to 0.005) | -0.001 (-0.004 to 0.002) | 0.001 (-0.002 to 0.003) |
| synergy | 58.2% | **0.020 (0.012 to 0.029)** | 0.008 (-0.003 to 0.019) | -0.002 (-0.009 to 0.004) | **0.006 (0.002 to 0.010)** |
| siamese | 54.7% | -0.005 (-0.010 to -0.000) | -0.002 (-0.009 to 0.004) | 0.000 (-0.003 to 0.003) | 0.000 (-0.003 to 0.003) |

`synergy` is the only model clearly ahead on random matchups, and over five random matchup splits its gain stayed clear of zero every time (0.012 to 0.024). On the latest games nothing clearly beats `popularity`. With 3,166 training matches, `synergy` is clearly ahead on the control but not on games between accounts it never saw. Over five seeds its gain there ranged from -0.012 to 0.000, once clearly below zero. So part of its edge on the matchup split comes from accounts that also played in training.

To check the recommendations, each model trained on the training games picked its best team, and `evaluate` looked at how held-out teams sharing 4+ of those Pokémon did:

| Split | `synergy`'s pick | Estimate | Similar test teams (accounts) | They won |
| --- | --- | --- | --- | --- |
| matchup | Clefairy, Maushold, Ogerpon-Cornerstone, Rillaboom, Tornadus, Urshifu | 86.5% | 15 (7) | 13 of 15 |
| time | Chi-Yu, Flutter Mane, Iron Hands, Landorus, Ogerpon-Cornerstone, Urshifu | 87.5% | 48 (18) | 62.5% ± 13.7 |
| player | Chi-Yu, Gholdengo, Heatran, Iron Bundle, Landorus-Therian, Urshifu | 83.7% | 2 (2) | 0 of 2 |

The `popularity` baseline picks the most popular team on every split (Arcanine-Hisui, Flutter Mane, Iron Hands, Rillaboom, Tornadus, Urshifu), and its similar test teams, 310 to 444 per split, won 54 to 56%. The matchup split's 13 wins out of 15 come from 7 accounts, and 6 of them also played in the training games, so they aren't new evidence. On the player split only 2 held-out teams resembled `synergy`'s pick, and both lost. So there are too few similar held-out teams to show its picks beat the most popular team.

## Example recommendations

`python -m vgc recommend` with the default `synergy` model trained on every match prints three teams. Here's the first:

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

After the teams, the command prints what each column means. A few things it doesn't say:

- The contributions don't add up to the estimate. Each pair weight counts toward both Pokémon, and the estimate isn't a sum.
- Every team needs similar teams from at least 10 players (`--min-support`), so one player repeating a team can't vouch for it alone.
- Pokémon the search adds on its own appeared in at least 100 teams (`--min-games`). Locked ones can be rarer.

## Limitations

- **No sets, and no idea which four played.** The models don't see moves, items, abilities, Tera types, natures or stat spreads, so two players with the same six but different sets look like one team. This is probably the biggest gap, though nothing here measures it. The models also don't know which four each side brought. `sets.csv.gz` records what each Pokémon showed in battle, but no model uses it yet.
- **Player skill counts as team strength.** A strong player makes their team look strong, and the models can't tell the two apart. The similar-teams rule counts players, so 22 games of one exact six from one account count once.
- **Accounts aren't people.** Nothing here can tell when one person plays on several accounts. The 93 teams sharing 4+ Pokémon with Flutter Mane, Garganacl, Maushold, Ogerpon-Cornerstone, Rillaboom and Tornadus won 92 times between December 7 and 23, across 27 accounts. 17 of those accounts started at 1000, the rating every new account gets, and four of them played back to back one evening without overlapping. That fits one person cycling through fresh accounts and beating beginners.
- **Optimistic scores.** Searching for the highest-rated team rewards the model's overestimates. Both examples above are rated well above what their similar teams won, and on held-out games no estimate has been confirmed.
- **A narrow window.** The data is a few weeks of public replays from one regulation, and 31% are unrated games whose players' strength is unknown. Other formats need their own replays and a new species list.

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
docs/               VGC basics and the data details
legacy/             the 2023 notebooks and the files they read and wrote
```

[`legacy/README.md`](./legacy/README.md) explains the 2023 notebooks and the files next to them.

## Contributors

- [@G3mha](https://github.com/G3mha)
- [@AntonioAEMartins](https://github.com/AntonioAEMartins)
- [@rafakatri](https://github.com/rafakatri)

## License

The code, the docs and the 2023 notebooks in `legacy/` are under the [MIT License](./LICENSE). All three authors agreed to it. The replay data in `data/raw/` comes from public Pokémon Showdown replays.
