import math
import random

BUDGET = 68


def need(condition, message):
    if not condition:
        raise ValueError(message)


class Requests:
    def __init__(self, oracle, radix, budget):
        self.oracle, self.radix, self.budget = oracle, radix, budget
        self.queries, self.seen, self.best = [], set(), None

    def query(self, cell):
        need(len(self.queries) < self.budget and type(cell) is int
             and 0 <= cell < self.radix ** 4, "Budget/domain violation")
        score = float(self.oracle(cell))
        need(math.isfinite(score), "Nonfinite score")
        self.queries.append(cell)
        self.seen.add(cell)
        if self.best is None or score > self.best[1]:
            self.best = (cell, score)
        return score

    def result(self, **diagnostics):
        need(len(self.queries) == self.budget, "Incomplete budget")
        return dict(selected=self.best[0], score=self.best[1], queries=self.queries,
                    unique_queries=len(self.seen), **diagnostics)


def coordinate_neighbors(cell, radix, design):
    word = design.digits(cell, radix)
    result = []
    for coordinate in range(4):
        for allele in range(radix):
            if allele != word[coordinate]:
                changed = word.copy()
                changed[coordinate] = allele
                result.append(design.index(changed, radix))
    return result


def simple_search(oracle, population, rng_seed, arm, radix, design, budget=BUDGET):
    need(arm in ("runique", "local") and radix in (4, 8) and len(population) == 16
         and 16 <= budget <= radix ** 4, "Bad baseline contract")
    rng, request = random.Random(rng_seed), Requests(oracle, radix, budget)
    for cell in population:
        request.query(cell)
    if arm == "runique":
        remaining = [cell for cell in range(radix ** 4) if cell not in request.seen]
        for cell in rng.sample(remaining, budget - 16):
            request.query(cell)
        return request.result(restarts=None, strict_moves=None)
    center, center_score = request.best
    restarts = moves = 0
    while len(request.queries) < budget:
        neighbors = coordinate_neighbors(center, radix, design)
        rng.shuffle(neighbors)
        improved = False
        for cell in neighbors:
            if len(request.queries) == budget:
                break
            score = request.query(cell)
            if score > center_score:
                center, center_score, improved = cell, score, True
                moves += 1
                break
        if not improved and len(request.queries) < budget:
            remaining = [cell for cell in range(radix ** 4) if cell not in request.seen]
            center = rng.choice(remaining) if remaining else rng.randrange(radix ** 4)
            center_score = request.query(center)
            restarts += 1
    return request.result(restarts=restarts, strict_moves=moves)
