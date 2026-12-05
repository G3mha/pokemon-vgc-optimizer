import numpy as np
import pandas as pd
import pytest

from vgc import data


def make_synthetic(n=3000, V=40, seed=0):
    """Random matches decided by hidden per-Pokémon strengths. P0 is by far the strongest and,
    as in a real meta, stronger Pokémon get picked more often."""
    rng = np.random.default_rng(seed)
    names = [f"P{i}" for i in range(V)]
    power = rng.normal(0, 0.3, V)
    power[0] = 3
    usage = np.exp(power / 2) / np.exp(power / 2).sum()
    rows = []
    for k in range(n):
        a, b = (sorted(rng.choice(V, 6, replace=False, p=usage)) for _ in range(2))
        win = 1 if rng.random() < 1 / (1 + np.exp(power[b].sum() - power[a].sum())) else 2
        rows.append({"match_id": f"m{k}", "played_at": pd.Timestamp("2023-10-01") + pd.Timedelta(hours=k), "winner": win,
                     **dict(zip(data.P1, [names[i] for i in a], strict=True)), **dict(zip(data.P2, [names[i] for i in b], strict=True))})
    df = pd.DataFrame(rows)
    # 150 players, two different ones per match (separate stream, so the teams above don't change)
    who = np.random.default_rng(seed + 1)
    p1 = who.integers(0, 150, n)
    df.insert(2, "p1_player", [f"u{i}" for i in p1])
    df.insert(3, "p2_player", [f"u{i}" for i in (p1 + 1 + who.integers(0, 149, n)) % 150])
    return df, names, power


@pytest.fixture
def synthetic():
    return make_synthetic
