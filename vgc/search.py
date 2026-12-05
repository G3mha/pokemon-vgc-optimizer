"""Genetic search for six-Pokémon teams that follow the format's rules."""
import numpy as np

TEAM_SIZE = 6


def search(model, pool, base, locked=(), seeds=(), population=200, generations=80, seed=0):
    """Maximise model strength over teams of six distinct species from `pool`.

    pool:   candidate Pokémon ids (already legal and not excluded).
    base:   dict id -> species, so two forms of one species never share a team (Species Clause).
    locked: ids every team must contain.
    seeds:  real teams (rows of ids) that start half the population; ids outside the pool are skipped.
    Returns {team (sorted tuple of ids): strength} for every team it evaluated.
    """
    rng = np.random.default_rng(seed)
    locked = list(locked)
    if len(locked) == TEAM_SIZE:
        team = tuple(sorted(locked))
        return {team: model.strength(np.array([team]))[0]}
    free = np.array([i for i in pool if i not in locked], dtype=np.int64)
    allowed = set(free.tolist())

    def repair(genes):
        """Locked members first, then genes in order, then random fill; one Pokémon per species."""
        team, used = list(locked), {base[i] for i in locked}
        for i in [*genes, *rng.permutation(free)]:
            if len(team) == TEAM_SIZE:
                break
            i = int(i)
            if i in allowed and base[i] not in used:
                team.append(i)
                used.add(base[i])
        return tuple(sorted(team))

    seen = {}

    def fitness(teams):
        new = list({t for t in teams if t not in seen})
        if new:
            seen.update(zip(new, model.strength(np.array(new)), strict=True))
        return np.array([seen[t] for t in teams])

    starts = [seeds[k] for k in rng.integers(len(seeds), size=population // 2)] if len(seeds) else []
    pop = [repair(rng.permutation(s)) for s in starts]
    pop += [repair(rng.permutation(free)) for _ in range(population - len(pop))]
    for _ in range(generations):
        fit = fitness(pop)
        elite = [pop[i] for i in np.argsort(-fit)[: population // 10]]
        children = []
        while len(children) < population - len(elite):
            a, b = (pop[max(rng.choice(len(pop), 3), key=lambda i: fit[i])] for _ in range(2))  # tournaments
            genes = rng.permutation(list((set(a) | set(b)) - set(locked)))  # crossover
            if rng.random() < 0.5:  # mutation: a random newcomer takes the first slot
                genes = np.concatenate([[rng.choice(free)], genes])
            children.append(repair(genes))
        pop = elite + children
    fitness(pop)
    return seen
