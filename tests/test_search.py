import numpy as np

from vgc.search import search


class Additive:
    def __init__(self, w):
        self.w = w

    def strength(self, T):
        return self.w[T].sum(1)


def test_search_finds_the_best_legal_team_under_constraints():
    rng = np.random.default_rng(2)
    V = 60
    w = rng.normal(0, 1, V)
    base = {i: f"S{i // 2}" for i in range(V)}  # pairs of ids are two forms of one species
    pool = list(range(1, V))
    locked = [7]
    excluded = {max((i for i in pool if base[i] != base[7]), key=lambda i: w[i])}  # the best other Pokémon
    pool = [i for i in pool if i not in excluded]
    # With an additive score the optimum is greedy: best form of each species, top species first.
    best_form = {}
    for i in pool:
        if base[i] != base[7] and (base[i] not in best_form or w[i] > w[best_form[base[i]]]):
            best_form[base[i]] = i
    expected = tuple(sorted(locked + sorted(best_form.values(), key=lambda i: -w[i])[:5]))
    seeds = np.array([[*excluded, 0, 1, 2, 3, 4]])  # seeds may hold ids the pool rules out
    scores = search(Additive(w), pool, base, locked, seeds=seeds, seed=0)
    team = max(scores, key=scores.get)
    assert team == expected
    assert len({base[i] for i in team}) == 6 and 7 in team and not set(team) & excluded
    assert all(isinstance(i, int) for i in team)
