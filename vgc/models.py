"""Team-strength models.

Every model gives a team a strength f(team), and P(team A beats team B) = sigmoid(f(A) - f(B)).
Each instance owns its parameters, so models compared side by side never share weights
(the 2023 notebook's two "independent" models wrapped the same judge).
"""
import copy

import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import GroupKFold

from . import data


class Vocab:
    """Pokémon name <-> integer id. Id 0 stands for a Pokémon the model never saw."""

    def __init__(self, names):
        self.names = ["<unseen>", *sorted(set(names))]
        self.index = {n: i for i, n in enumerate(self.names)}

    def encode(self, teams):
        return np.vectorize(lambda n: self.index.get(n, 0), otypes=[np.int64])(teams)


def onehot(T, V):
    """Rows of ids -> sparse 0/1 matrix with one column per Pokémon."""
    return sparse.csr_matrix((np.ones(T.size), (np.repeat(np.arange(len(T)), T.shape[1]), T.ravel())), shape=(len(T), V))


class Model:
    def prob(self, A, B):
        return expit(self.strength(A) - self.strength(B))


def _slope(diff, y):
    """One-feature logistic fit with no intercept: turns a score gap into a win probability."""
    return LogisticRegression(fit_intercept=False, C=1e6).fit(diff[:, None], y).coef_[0, 0]


class Popularity(Model):
    """Baseline: the side whose Pokémon appear more often in training wins."""

    def fit(self, A, B, y, groups, V):
        self.score = np.log1p(np.bincount(np.concatenate([A.ravel(), B.ravel()]), minlength=V))
        self.a = _slope(self._raw(A) - self._raw(B), y)
        return self

    def _raw(self, T):
        return self.score[T].mean(1)

    def strength(self, T):
        return self.a * self._raw(T)


class WinRate(Model):
    """Baseline: each Pokémon's training win rate, shrunk toward 50% by 20 pseudo-games."""

    def fit(self, A, B, y, groups, V, prior=20):
        # The slope is fit on out-of-fold rates: an in-sample rate already contains that match's result.
        gap = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(A, y, groups):
            rate = self._rates(A[tr], B[tr], y[tr], V, prior)
            gap[te] = rate[A[te]].mean(1) - rate[B[te]].mean(1)
        self.rate = self._rates(A, B, y, V, prior)
        self.a = _slope(gap, y)
        return self

    @staticmethod
    def _rates(A, B, y, V, prior):
        wins = np.bincount(A.ravel(), np.repeat(y, A.shape[1]), V) + np.bincount(
            B.ravel(), np.repeat(1 - y, B.shape[1]), V
        )
        games = np.bincount(np.concatenate([A.ravel(), B.ravel()]), minlength=V)
        return (wins + prior / 2) / (games + prior)

    def _raw(self, T):
        return self.rate[T].mean(1)

    def strength(self, T):
        return self.a * self._raw(T)


class BradleyTerry(Model):
    """Logistic regression on which Pokémon each side brought: strength = sum of per-Pokémon weights.

    L2 strength is picked by 5-fold cross-validation over matchup groups.
    """

    def _X(self, T):
        return onehot(T, self.V)

    def fit(self, A, B, y, groups, V):
        self.V = V
        X = self._X(A) - self._X(B)
        cv = list(GroupKFold(5).split(X, y, groups))
        lr = LogisticRegressionCV(
            Cs=np.logspace(-2, 1, 7), cv=cv, scoring="neg_log_loss", fit_intercept=False, max_iter=5000,
            l1_ratios=(0,), use_legacy_attributes=False,
        ).fit(X, y)
        self.C, self.coef = float(lr.C_), lr.coef_[0]
        return self

    def strength(self, T):
        return self._X(T) @ self.coef


class Synergy(BradleyTerry):
    """Bradley-Terry plus a weight for each pair of teammates seen together at least `min_pair` times."""

    def __init__(self, min_pair=30):
        self.min_pair = min_pair

    def _pair_codes(self, T):
        i, j = np.triu_indices(T.shape[1], 1)
        return np.minimum(T[:, i], T[:, j]) * self.V + np.maximum(T[:, i], T[:, j])

    def _X(self, T):
        codes = self._pair_codes(T)
        pos = np.clip(np.searchsorted(self.pairs, codes), 0, max(len(self.pairs) - 1, 0))
        hit = (self.pairs[pos] == codes) if len(self.pairs) else np.zeros(codes.shape, bool)
        rows = np.repeat(np.arange(len(T)), codes.shape[1])[hit.ravel()]
        pairs = sparse.csr_matrix((np.ones(len(rows)), (rows, pos[hit])), shape=(len(T), len(self.pairs)))
        return sparse.hstack([super()._X(T), pairs]).tocsr()

    def fit(self, A, B, y, groups, V):
        self.V = V
        codes, counts = np.unique(np.concatenate([self._pair_codes(A), self._pair_codes(B)]), return_counts=True)
        self.pairs = codes[counts >= self.min_pair]
        return super().fit(A, B, y, groups, V)


class Siamese(Model):
    """The 2023 notebook's judge, rebuilt in NumPy with the label fixed.

    Embed each Pokémon, average the six, Dense(16, relu), Dense(1). The notebook trained
    sigmoid(f(p1) - f(p2)) against "did p2 win", so a high f marked a losing team and the
    genetic search maximised it. Here the target is "did p1 win". Changes from the notebook:
    32-dim embeddings instead of 256, no dropout, early stopping instead of 100 fixed epochs.
    """

    def __init__(self, dim=32, hidden=16, l2=1e-3, lr=3e-3, batch=64, max_epochs=80, patience=6, seed=0):
        self.dim, self.hidden, self.l2, self.lr = dim, hidden, l2, lr
        self.batch, self.max_epochs, self.patience, self.seed = batch, max_epochs, patience, seed

    def _init(self, V):
        rng = np.random.default_rng(self.seed)
        self.p = {
            "E": rng.normal(0, 0.1, (V, self.dim)),
            "W1": rng.normal(0, np.sqrt(2 / self.dim), (self.dim, self.hidden)),
            "b1": np.zeros(self.hidden),
            "w2": rng.normal(0, np.sqrt(1 / self.hidden), self.hidden),
        }
        self.p["E"][0] = 0  # unseen Pokémon; never appears in training, so it stays at zero
        return rng

    def _forward(self, T):
        h = self.p["E"][T].mean(1)
        a = h @ self.p["W1"] + self.p["b1"]
        z = np.maximum(a, 0)
        return z @ self.p["w2"], (T, h, a, z)

    def strength(self, T):
        return self._forward(T)[0]

    def loss_and_grads(self, A, B, y):
        """Mean log loss of sigmoid(f(A) - f(B)) against y, plus L2 on the dense kernel."""
        sa, ca = self._forward(A)
        sb, cb = self._forward(B)
        m = sa - sb
        loss = np.mean(np.logaddexp(0, m) - y * m) + self.l2 * np.sum(self.p["W1"] ** 2)
        d = (expit(m) - y) / len(y)
        g = {k: np.zeros_like(v) for k, v in self.p.items()}
        for ds, (T, h, a, z) in ((d, ca), (-d, cb)):
            g["w2"] += z.T @ ds
            da = np.outer(ds, self.p["w2"]) * (a > 0)
            g["W1"] += h.T @ da
            g["b1"] += da.sum(0)
            np.add.at(g["E"], T, (da @ self.p["W1"].T / T.shape[1])[:, None, :])
        g["W1"] += 2 * self.l2 * self.p["W1"]
        return loss, g

    def fit(self, A, B, y, groups, V):
        rng = self._init(V)
        # Early-stop on 15% of the training matchups, held out by group like the test set.
        uniq = np.unique(groups)
        val = np.isin(groups, rng.permutation(uniq)[: len(uniq) * 15 // 100])
        tr = np.flatnonzero(~val)
        m1 = {k: np.zeros_like(v) for k, v in self.p.items()}
        m2 = copy.deepcopy(m1)
        best, bad, t = (np.inf, None, 0), 0, 0
        for epoch in range(self.max_epochs):
            order = rng.permutation(tr)
            for s in range(0, len(order), self.batch):
                idx = order[s : s + self.batch]
                _, g = self.loss_and_grads(A[idx], B[idx], y[idx])
                t += 1
                for k in self.p:  # Adam
                    m1[k] = 0.9 * m1[k] + 0.1 * g[k]
                    m2[k] = 0.999 * m2[k] + 0.001 * g[k] ** 2
                    self.p[k] -= self.lr * (m1[k] / (1 - 0.9**t)) / (np.sqrt(m2[k] / (1 - 0.999**t)) + 1e-8)
            val_loss = self.loss_and_grads(A[val], B[val], y[val])[0]
            if val_loss < best[0] - 1e-4:
                best, bad = (val_loss, copy.deepcopy(self.p), epoch + 1), 0
            elif (bad := bad + 1) >= self.patience:
                break
        self.p, self.epochs = best[1], best[2]
        return self


MODELS = {
    "popularity": Popularity,
    "winrate": WinRate,
    "bradley_terry": BradleyTerry,
    "synergy": Synergy,
    "siamese": Siamese,
}


def labels(df):
    """1 when player 1 won. Every model is trained on this, so higher strength means more wins."""
    return (df["winner"] == 1).to_numpy().astype(int)


def fit(df, name):
    """Fit a fresh `name` model on every match in df. Returns (vocab, model)."""
    vocab = Vocab(df[data.P1 + data.P2].to_numpy().ravel())
    A, B = (vocab.encode(t) for t in data.teams(df))
    model = MODELS[name]().fit(A, B, labels(df), data.matchup_key(df).to_numpy(), len(vocab.names))
    return vocab, model
