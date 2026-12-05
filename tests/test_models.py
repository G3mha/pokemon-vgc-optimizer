import copy

import numpy as np
import pytest

from vgc.models import MODELS, Siamese, fit


@pytest.mark.parametrize("name", MODELS)
def test_higher_strength_means_more_wins(name, synthetic):
    """The 2023 notebook scored losing teams higher. Every model must rank the winning Pokémon first."""
    df, names, _ = synthetic()
    vocab, model = fit(df, name)
    with_p0 = vocab.encode(np.array([["P0", "P1", "P2", "P3", "P4", "P5"]]))
    without = vocab.encode(np.array([["P6", "P1", "P2", "P3", "P4", "P5"]]))
    assert model.strength(with_p0)[0] > model.strength(without)[0]
    assert model.prob(with_p0, without)[0] > 0.5


def test_models_train_independently(synthetic):
    df, _, _ = synthetic(800)
    _, first = fit(df, "siamese")
    fit(df, "siamese")  # a second model must not touch the first
    snapshot = copy.deepcopy(first.p)
    fit(df, "siamese")
    _, again = fit(df, "siamese")
    for k in snapshot:
        np.testing.assert_array_equal(first.p[k], snapshot[k])
        np.testing.assert_array_equal(first.p[k], again.p[k])  # and same seed -> same weights


def test_siamese_gradients_match_finite_differences():
    rng = np.random.default_rng(1)
    m = Siamese(dim=4, hidden=3)
    m._init(8)
    A, B = rng.integers(1, 8, (5, 6)), rng.integers(1, 8, (5, 6))
    y = np.array([1, 0, 1, 1, 0])
    _, g = m.loss_and_grads(A, B, y)
    for k, w in m.p.items():
        for idx in list(np.ndindex(w.shape))[:12]:
            old = w[idx]
            w[idx] = old + 1e-6
            up = m.loss_and_grads(A, B, y)[0]
            w[idx] = old - 1e-6
            down = m.loss_and_grads(A, B, y)[0]
            w[idx] = old
            assert abs((up - down) / 2e-6 - g[k][idx]) < 1e-6, (k, idx)
