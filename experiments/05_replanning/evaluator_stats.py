"""Prespecified paired analysis for the 24-opening H24 evaluator factorial.

analysis(games) consumes only the supplied records. Outcomes are relative to the
listed arm/evaluator. Effects and margins are win-fraction differences, not percent
changes. There is no file I/O, match execution, resampling, or adoption decision.
"""

from itertools import product
from math import fsum, sqrt
from statistics import fmean, variance

from scipy.stats import t as student_t


_LAYOUTS = ("offset", "opposite")
_OPPONENTS = ("ab", "fm")
_SEATS = ("R", "G")
_ARMS = ("GG", "RG")
_EVALUATORS = ("legacy", "assignment")
_OUTCOMES = ("W", "L", "U")
_STRATA = tuple(product(_LAYOUTS, _OPPONENTS))
_CELLS = tuple(product(_SEATS, _ARMS, _EVALUATORS))
_CHOICES = {"layout": _LAYOUTS, "opponent": _OPPONENTS, "seat": _SEATS,
            "arm": _ARMS, "evaluator": _EVALUATORS, "outcome": _OUTCOMES}
_ROOTS_PER_STRATUM = 6
_N_BLOCKS = len(_STRATA) * _ROOTS_PER_STRATUM
_N_GAMES = _N_BLOCKS * len(_CELLS)
_WEIGHT = 1 / len(_STRATA)
_T_QUANTILE = 0.9875
_MARGIN = 0.10
_ESTIMANDS = {
    "A": "GG_assignment - GG_legacy",
    "B": "(GG_assignment - RG_assignment) - (GG_legacy - RG_legacy)",
}


def _validated_blocks(games):
    if not isinstance(games, list) or len(games) != _N_GAMES:
        raise ValueError(f"games must be a list of exactly {_N_GAMES} records")
    blocks = {}
    for i, game in enumerate(games):
        if not isinstance(game, dict):
            raise ValueError(f"games[{i}] must be a dict")
        for key in ("block", *_CHOICES):
            if key not in game:
                raise ValueError(f"games[{i}] is missing {key!r}")
        block = game["block"]
        if type(block) is not int:  # True and 1 would otherwise identify the same root.
            raise ValueError(f"games[{i}].block must be an integer")
        for key, choices in _CHOICES.items():
            if not isinstance(game[key], str) or game[key] not in choices:
                raise ValueError(f"games[{i}].{key} must be one of {choices}")

        stratum = (game["layout"], game["opponent"])
        assigned, cells = blocks.setdefault(block, (stratum, {}))
        if assigned != stratum:
            raise ValueError(f"block {block} appears in multiple strata")
        cell = (game["seat"], game["arm"], game["evaluator"])
        if cell in cells:
            raise ValueError(f"block {block} has duplicate (seat, arm, evaluator) {cell}")
        cells[cell] = game["outcome"]

    counts = dict.fromkeys(_STRATA, 0)
    for block, (stratum, cells) in blocks.items():
        missing = [cell for cell in _CELLS if cell not in cells]
        if missing:
            raise ValueError(f"block {block} lacks (seat, arm, evaluator) {missing}")
        counts[stratum] += 1
    for stratum, n in counts.items():
        if n != _ROOTS_PER_STRATUM:
            raise ValueError(f"stratum {stratum} requires {_ROOTS_PER_STRATUM} roots; got {n}")
    return blocks


def _practical_class(ci):
    if ci is not None:
        lo, hi = ci
        if lo >= _MARGIN:
            return "positive_at_least_10pp"
        if hi <= -_MARGIN:
            return "negative_at_least_10pp"
        if -_MARGIN < lo and hi < _MARGIN:
            return "within_10pp"
    return "unresolved"


def _interval(grouped):
    samples = [grouped[h] for h in _STRATA]
    estimate = fsum(_WEIGHT * fmean(ds) for ds in samples)
    # Each sample contains paired root contrasts, not games or marginal arm rates.
    components = [_WEIGHT**2 * variance(ds) / len(ds) for ds in samples]
    total = fsum(components)
    se = sqrt(total)
    df, ci = None, None
    if total > 0:
        df = total**2 / fsum(v**2 / (len(ds) - 1) for v, ds in zip(components, samples))
        radius = float(student_t.ppf(_T_QUANTILE, df)) * se
        ci = [estimate - radius, estimate + radius]
    return {"estimate": estimate, "se": se, "df": df, "ci975": ci,
            "estimable": ci is not None, "practical_class": _practical_class(ci),
            "not_estimable_reason": None if ci is not None else "zero_total_within_stratum_variance"}


def analysis(games: list[dict]) -> dict:
    """Return a JSON report or raise ValueError for an invalid/incomplete design.

    Each integer block ID names one opening in one fixed layout/opponent stratum;
    exactly one record is required per (seat, arm, evaluator). Extras are ignored.
    scores[arm][evaluator] gives overall and by_opponent W/L/U counts. contrasts
    contains A and B with unrounded two-sided ci975 = [lower, upper] or None.
    practical_class uses only that interval: wholly >= +0.10, wholly <= -0.10,
    strictly inside (-0.10, +0.10), or unresolved. descriptives are points only.
    root_contrasts lists A and B averaged over seats, sorted by integer block ID.
    """
    blocks = _validated_blocks(games)
    scores = {
        arm: {ev: {"overall": dict.fromkeys(_OUTCOMES, 0),
                   "by_opponent": {opp: dict.fromkeys(_OUTCOMES, 0) for opp in _OPPONENTS}}
              for ev in _EVALUATORS} for arm in _ARMS
    }
    grouped = {key: {h: [] for h in _STRATA} for key in _ESTIMANDS}
    roots = []
    for block in sorted(blocks):
        stratum, cells = blocks[block]
        layout, opponent = stratum
        wins = {}
        for arm, ev in product(_ARMS, _EVALUATORS):
            seat_outcomes = [cells[seat, arm, ev] for seat in _SEATS]
            wins[arm, ev] = seat_outcomes.count("W") / len(_SEATS)
            for outcome in seat_outcomes:
                scores[arm][ev]["overall"][outcome] += 1
                scores[arm][ev]["by_opponent"][opponent][outcome] += 1
        a = wins["GG", "assignment"] - wins["GG", "legacy"]
        legacy_gap = wins["GG", "legacy"] - wins["RG", "legacy"]
        assignment_gap = wins["GG", "assignment"] - wins["RG", "assignment"]
        b = assignment_gap - legacy_gap
        grouped["A"][stratum].append(a)
        grouped["B"][stratum].append(b)
        roots.append({"block": block, "layout": layout, "opponent": opponent, "A": a, "B": b})

    # Each arm/evaluator has two seats at every root, so these marginal count
    # differences / 48 are also equal-weight averages of the four stratum means.
    n_per_cell = _N_BLOCKS * len(_SEATS)
    def point(arm1, ev1, arm0, ev0):
        return (scores[arm1][ev1]["overall"]["W"] - scores[arm0][ev0]["overall"]["W"]) / n_per_cell

    return {
        "method": {"interval": "stratified_paired_welch_t_bonferroni", "n_contrasts": 2,
                   "family_confidence": 0.95, "per_contrast_confidence": 0.975,
                   "t_quantile": _T_QUANTILE, "practical_margin": _MARGIN,
                   "n_blocks": _N_BLOCKS, "roots_per_stratum": _ROOTS_PER_STRATUM,
                   "stratum_weight": _WEIGHT},
        "contrasts": {k: {"estimand": name, **_interval(grouped[k])} for k, name in _ESTIMANDS.items()},
        "descriptives": {"gg_minus_rg_legacy": point("GG", "legacy", "RG", "legacy"),
                         "gg_minus_rg_assignment": point("GG", "assignment", "RG", "assignment"),
                         "rg_assignment_minus_legacy": point("RG", "assignment", "RG", "legacy")},
        "scores": scores,
        "root_contrasts": roots,
        "warnings": [
            "The 24 openings, not games or seats, are the sampling units. Block labels and balance are "
            "checked; opening identity, novelty, and independence require separate schedule verification.",
            "U contributes zero to the win indicator and remains in the denominator. It is not a loss.",
            "The two planned contrasts share roots. The Bonferroni family uses approximate t intervals "
            "with only six roots per fixed stratum; the method does not assume A and B are independent.",
            "Zero total within-stratum variance makes that contrast's interval not estimable, "
            "not evidence of equality or practical equivalence.",
            "B is a change in the GG-RG gap; a positive B alone does not show that GG improved. "
            "Opponent W/L/U counts and descriptive points are not subgroup tests or adoption rules.",
            "Practical classes describe adjusted intervals only; no class automatically promotes a policy.",
        ],
    }
