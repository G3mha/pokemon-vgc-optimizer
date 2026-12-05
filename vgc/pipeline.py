"""What the CLI commands run: fit a model, recommend and explain teams, evaluate models."""
import difflib
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from . import data
from .models import MODELS, fit, labels, onehot
from .search import TEAM_SIZE, search

MIN_GAMES = 100  # team appearances a Pokémon needs before the search may pick it unprompted
MIN_SUPPORT = 10  # distinct players whose similar teams a recommendation needs, so its score rests on real games
SIMILAR = 4  # "similar team" = shares at least this many of the six
BASELINES = ("popularity", "winrate")


def appearances(df):
    """Every team brought to a match (two per match), whether it won, and who brought it."""
    A, B = data.teams(df)
    won = df["winner"].to_numpy() == 1
    return np.concatenate([A, B]), np.concatenate([won, ~won]), np.concatenate(data.players(df))


def similar_players(similar, players):
    """Distinct players among the appearances flagged in `similar` (a boolean array or sparse columns)."""
    codes, uniq = pd.factorize(players)
    by_player = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(uniq), len(codes)))
    return np.asarray(((by_player @ sparse.csr_matrix(similar, dtype=float)) > 0).sum(0)).ravel()


class Recommender:
    def __init__(self, df, vocab, model, min_games=MIN_GAMES, min_support=MIN_SUPPORT):
        self.vocab, self.model, self.min_support = vocab, model, min_support
        names, self.won, self.players = appearances(df)
        self.field = vocab.encode(names)
        self.field_strength = model.strength(self.field)
        V = len(vocab.names)
        self.field_onehot = onehot(self.field, V)
        self.games = np.bincount(self.field.ravel(), minlength=V)
        self.wins = np.bincount(self.field.ravel(), np.repeat(self.won, TEAM_SIZE), V)
        known = data.load_species_list()
        self.base = {i: data.base_species(n, known) for i, n in enumerate(vocab.names)}
        self.pool = [i for i in range(1, V) if self.games[i] >= min_games and self.base[i] not in data.BANNED]

    def _ids(self, names, what):
        ids = []
        for n in names:
            if n not in self.vocab.index or n == self.vocab.names[0]:
                close = difflib.get_close_matches(n, self.vocab.names[1:], 3)
                hint = f" Did you mean {', '.join(close)}?" if close else ""
                raise ValueError(f"{what} Pokémon {n!r} never appears in the training data.{hint}")
            ids.append(self.vocab.index[n])
        return ids

    def recommend(self, lock=(), exclude=(), n=3, seed=0):
        locked, excluded = self._ids(lock, "Locked"), set(self._ids(exclude, "Excluded"))
        if len(locked) > TEAM_SIZE:
            raise ValueError(f"Can't lock more than {TEAM_SIZE} Pokémon.")
        if len({self.base[i] for i in locked}) < len(locked):
            raise ValueError("Locked Pokémon break the Species Clause (two of the same species).")
        if set(locked) & excluded:
            raise ValueError("A Pokémon can't be both locked and excluded.")
        pool = [i for i in self.pool if i not in excluded and i not in locked] + locked
        if len({self.base[i] for i in pool}) < TEAM_SIZE:
            raise ValueError("Fewer than six species left to choose from.")
        # Teams without enough similar teams in the data score -inf: the model can't vouch for them.
        objective = SimpleNamespace(
            strength=lambda T: np.where(self.support(T) >= self.min_support, self.model.strength(T), -np.inf)
        )
        scores = search(objective, pool, self.base, locked, seeds=self.field, seed=seed)
        teams = [t for t in sorted(scores, key=scores.get, reverse=True)[:n] if np.isfinite(scores[t])]
        if not teams:
            raise ValueError(
                f"No team found with similar teams from {self.min_support}+ players in the data under these "
                "constraints; lower --min-support to search further from what people played."
            )
        for t in teams:
            self.check(t, set(pool), set(locked), excluded)
        return [self.explain(t) for t in teams]

    def check(self, team, pool, locked, excluded):
        """The rules every recommendation must meet; raises if the search ever breaks one."""
        assert len(team) == TEAM_SIZE and all(isinstance(i, int) for i in team), team
        assert set(team) <= pool and locked <= set(team) and not set(team) & excluded, team
        assert len({self.base[i] for i in team}) == TEAM_SIZE, team
        assert not {self.base[i] for i in team} & data.BANNED, team

    def support(self, T):
        """How many distinct players brought a team sharing at least SIMILAR Pokémon with each team in T.

        Counting players, not appearances, stops one player replaying one team from vouching for it alone.
        """
        overlap = self.field_onehot @ onehot(np.asarray(T), len(self.vocab.names)).T
        return similar_players(overlap >= SIMILAR, self.players)

    def win_rate(self, T):
        """Estimated win rate vs the field: mean predicted chance of beating every team appearance."""
        return expit(self.model.strength(T)[:, None] - self.field_strength[None, :]).mean(1)

    def explain(self, team):
        T = np.array([team])
        blanks = np.repeat(T, TEAM_SIZE, 0)
        blanks[np.arange(TEAM_SIZE), np.arange(TEAM_SIZE)] = 0  # slot k left blank (the unseen id)
        rates = self.win_rate(np.vstack([T, blanks]))
        similar = np.isin(self.field, team).sum(1) >= SIMILAR
        return {
            "team": [self.vocab.names[i] for i in team],
            "win_rate_vs_field": float(rates[0]),
            "members": [
                {
                    "pokemon": self.vocab.names[i],
                    "contribution": float(rates[0] - rates[k + 1]),
                    "teams": int(self.games[i]),
                    "win_rate": float(self.wins[i] / self.games[i]),
                }
                for k, i in enumerate(team)
            ],
            "similar_teams": int(similar.sum()),
            "similar_players": int(similar_players(similar[:, None], self.players)[0]),
            "similar_win_rate": float(self.won[similar].mean()) if similar.any() else None,
        }


def grouped_bootstrap(values, groups, n=2000, seed=0):
    """95% interval for the mean of `values`, resampling whole matchups (rows in one matchup move together)."""
    codes, uniq = pd.factorize(groups)
    sums, counts = np.bincount(codes, values), np.bincount(codes)
    picks = np.random.default_rng(seed).integers(len(uniq), size=(n, len(uniq)))
    return np.percentile(sums[picks].sum(1) / counts[picks].sum(1), [2.5, 97.5])


def evaluate(df, how, seed=0, max_train=None, recommend=True):
    """Train every model on the same matchup-disjoint split and score it on the held-out matches.

    max_train: keep only this many random training matches, to compare splits at equal training size.
    recommend: also have each model pick its best team and check it against the held-out matches.
    """
    train, test = data.split(df, how, seed=seed)
    if max_train:
        train = train.sample(n=max_train, random_state=seed).reset_index(drop=True)
    groups = data.matchup_key(test).to_numpy()
    assert not set(data.matchup_key(train)) & set(groups), "matchup leaked across split"
    if how == "player":
        assert not set(np.concatenate(data.players(train))) & set(np.concatenate(data.players(test))), "player leaked"
    y = labels(test)
    test_teams, test_won, test_players = appearances(test)
    probs, picks = {"coin flip": np.full(len(y), 0.5)}, []
    for name in MODELS:
        vocab, model = fit(train, name)
        A, B = (vocab.encode(t) for t in data.teams(test))
        probs[name] = model.prob(A, B)
        if not recommend:
            continue
        try:
            best = Recommender(train, vocab, model).recommend(n=1, seed=seed)[0]
        except ValueError as e:  # a small dataset (say, prepare --min-elo) can leave no team that meets the rules
            picks.append({"model": name, "team": f"none: {e}"})
            continue
        similar = np.isin(test_teams, best["team"]).sum(1) >= SIMILAR
        rate = test_won[similar].mean() if similar.any() else np.nan
        picks.append({
            "model": name,
            "team": ", ".join(best["team"]),
            "predicted_win_rate": best["win_rate_vs_field"],
            "similar_in_training": best["similar_teams"],
            "training_players": best["similar_players"],
            "held_out_similar_teams": int(similar.sum()),
            "held_out_players": int(similar_players(similar[:, None], test_players)[0]),
            "held_out_win_rate": rate,
            "held_out_95ci": 1.96 * np.sqrt(rate * (1 - rate) / similar.sum()) if similar.any() else np.nan,
        })
    loss = {k: -(y * np.log(p) + (1 - y) * np.log(1 - p)) for k, p in probs.items()}
    baseline = min(BASELINES, key=lambda k: loss[k].mean())
    rows = []
    for k, p in probs.items():
        gain = loss[baseline] - loss[k]
        lo, hi = grouped_bootstrap(gain, groups, seed=seed)
        acc = np.mean((p > 0.5) == y) if k != "coin flip" else 0.5
        rows.append({
            "model": k,
            "accuracy": acc,
            "accuracy_95ci": 1.96 * np.sqrt(acc * (1 - acc) / len(y)),
            "auc": roc_auc_score(y, p),
            "log_loss": loss[k].mean(),
            f"log_loss_gain_vs_{baseline}": gain.mean(),
            "gain_95ci_low": lo,
            "gain_95ci_high": hi,
        })
    info = {
        "split": how + (f" (training cut to {max_train})" if max_train else ""),
        "train_matches": len(train),
        "test_matches": len(test),
        "test_from": str(test.played_at.min().date()),
        "test_to": str(test.played_at.max().date()),
        "test_p1_win_rate": float(y.mean()),
        "best_baseline": baseline,
    }
    return info, pd.DataFrame(rows), pd.DataFrame(picks)


def seed_check(df, seeds):
    """Each model's gain over the best baseline on fresh matchup and player splits, per seed.

    Each split is one random draw of matchups or accounts, so one result can be luck. "control" is the
    matchup split with training cut to the player split's size, so the two compare at equal size.
    """
    rows = []
    for seed in seeds:
        full = evaluate(df, "matchup", seed, recommend=False)
        held = evaluate(df, "player", seed, recommend=False)
        control = evaluate(df, "matchup", seed, max_train=held[0]["train_matches"], recommend=False)
        for split, (info, scores, _) in (("matchup", full), ("player", held), ("control", control)):
            gain = scores[f"log_loss_gain_vs_{info['best_baseline']}"]
            rows += [
                {"seed": seed, "split": split, "train_matches": info["train_matches"],
                 "test_matches": info["test_matches"], "baseline": info["best_baseline"], "model": m,
                 "gain": g, "gain_95ci_low": lo, "gain_95ci_high": hi, "accuracy": acc}
                for m, g, lo, hi, acc in zip(scores.model, gain, scores.gain_95ci_low, scores.gain_95ci_high,
                                             scores.accuracy, strict=True)
                if m not in (*BASELINES, "coin flip")
            ]
    return pd.DataFrame(rows)
