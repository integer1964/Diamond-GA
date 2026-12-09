"""Radix4/8 query optimizer, with exact radix4 compatibility contracts."""
import math
import random
from domain import QUERY_BUDGET, digits, index


def initial(seed, radix):
    if radix not in (4, 8):
        raise ValueError('Unsupported domain')
    rng = random.Random(seed)
    return [rng.randrange(radix**4) for _ in range(16)]


def search(oracle, population, rng_seed, arm, radix, audit=None):
    if arm not in ('g', 'r', 'm', 'c') or len(population) != 16 or radix not in (4, 8):
        raise ValueError('Bad search contract')
    rng, queries, best = random.Random(rng_seed), [], None

    def evaluate(cell):
        nonlocal best
        if len(queries) >= QUERY_BUDGET or type(cell) is not int or not 0 <= cell < radix**4:
            raise ValueError('Query budget/domain violation')
        score = float(oracle(cell))
        if not math.isfinite(score):
            raise ValueError('Nonfinite oracle score')
        queries.append(cell)
        candidate = (cell, score)
        if best is None or score > best[1]:
            best = candidate
        return candidate

    pop = sorted((evaluate(c) for c in population), key=lambda p: -p[1])

    def parent():
        return max([pop[rng.randrange(16)] for _ in range(3)], key=lambda p: p[1])

    for generation in range(4):
        children = []
        for slot in range(11):
            if arm == 'r':
                child = rng.randrange(radix**4)
            else:
                a, b = digits(parent()[0], radix), digits(parent()[0], radix)
                if rng.random() < .8:
                    crossed = [b[j] if rng.random() < .5 else a[j] for j in range(4)]
                    if arm != 'm':
                        a = crossed
                for j in range(4):
                    if rng.random() < .25:
                        allele = rng.randrange(radix)
                        if arm != 'c':
                            a[j] = allele
                child = index(a, radix)
            children.append(evaluate(child))
            if audit is not None:
                audit.append((generation, slot, rng.getstate()))
        children += [evaluate(rng.randrange(radix**4)) for _ in range(2)]
        pop = sorted(pop[:3]+children, key=lambda p: -p[1])
        if audit is not None:
            audit.append((generation, 'immigrants', rng.getstate()))
    if len(queries) != QUERY_BUDGET:
        raise ValueError('Incomplete fixed query budget')
    return dict(selected=best[0], score=best[1], queries=queries,
                unique_queries=len(set(queries)), final_population=[p[0] for p in pop])
