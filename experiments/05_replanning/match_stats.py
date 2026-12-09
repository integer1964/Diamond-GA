"""Prespecified statistics for the 128-game Classic H24 GG versus RG benchmark.

Public interface: analyze(games) -> dict. No file I/O or match execution.
Outcomes are from the listed arm's perspective. All differences are GG minus RG
in fractions (0.10 = ten percentage points); ci95 is [lower, upper] or None.
"""

from math import sqrt

import numpy as np
from scipy.stats import t as student_t


_LAYOUTS = ("offset", "opposite")
_OPPONENTS = ("ab", "fm")
_SEATS = ("R", "G")
_ARMS = ("GG", "RG")
_OUTCOMES = ("W", "L", "U")
_STRATA = tuple((layout, opp) for layout in _LAYOUTS for opp in _OPPONENTS)
_CELLS = tuple((seat, arm) for seat in _SEATS for arm in _ARMS)
_CHOICES = {"layout": _LAYOUTS, "opponent": _OPPONENTS, "seat": _SEATS,
            "arm": _ARMS, "outcome": _OUTCOMES}
_ROOTS_PER_STRATUM = 8
_N_GAMES = len(_STRATA) * _ROOTS_PER_STRATUM * len(_CELLS)
_MARGIN = 0.10
_BOOT_REPS = 20_000
_BOOT_SEED = 2026112517
_PAIR_KIND = {(True, False): "gg_only_win", (False, True): "rg_only_win",
              (True, True): "both_win", (False, False): "neither_win"}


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
        if type(block) is not int:  # In particular, True must not alias block 1.
            raise ValueError(f"games[{i}].block must be an integer")
        for key, choices in _CHOICES.items():
            if not isinstance(game[key], str) or game[key] not in choices:
                raise ValueError(f"games[{i}].{key} must be one of {choices}")

        stratum = (game["layout"], game["opponent"])
        assigned, cells = blocks.setdefault(block, (stratum, {}))
        if assigned != stratum:
            raise ValueError(f"block {block} appears in multiple strata")
        cell = (game["seat"], game["arm"])
        if cell in cells:
            raise ValueError(f"block {block} has duplicate (seat, arm) {cell}")
        cells[cell] = game["outcome"]

    sizes = dict.fromkeys(_STRATA, 0)
    for block, (stratum, cells) in blocks.items():
        missing = [cell for cell in _CELLS if cell not in cells]
        if missing:
            raise ValueError(f"block {block} lacks (seat, arm) {missing}")
        sizes[stratum] += 1
    for stratum, n in sizes.items():
        if n != _ROOTS_PER_STRATUM:
            raise ValueError(f"stratum {stratum} requires {_ROOTS_PER_STRATUM} roots; got {n}")
    return blocks


def _interpret_interval(estimate, ci):
    branch, equivalent, excludes = "unresolved", False, False
    if ci is not None:
        lo, hi = ci
        equivalent = -_MARGIN < lo and hi < _MARGIN
        excludes = hi < _MARGIN
        if lo >= _MARGIN:
            branch = "at_least_10pp"
        elif lo > 0:
            branch = ("positive_with_practical_point" if estimate >= _MARGIN
                      else "positive_smaller_point")
        elif hi < 0:
            branch = "negative"
        elif lo <= 0 <= hi and excludes:
            branch = "excludes_large_gain_not_superiority"
    return {"branch": branch, "practical_equivalence": equivalent,
            "excludes_gain_ge_10pp": excludes}


def _primary(roots):
    n_strata, n_roots = roots.shape
    estimate = float(roots.mean(axis=1).mean())
    # V_h = w_h^2 * s_h^2 / n_h, with sample variance across paired roots.
    components = roots.var(axis=1, ddof=1) / (n_strata**2 * n_roots)
    variance = float(components.sum())
    se = sqrt(variance)
    df, ci = None, None
    if variance > 0:
        df = variance**2 / float((components**2 / (n_roots - 1)).sum())
        radius = float(student_t.ppf(0.975, df)) * se
        ci = [estimate - radius, estimate + radius]
    return {"method": "stratified_paired_welch_t", "estimate": estimate,
            "se": se, "df": df, "ci95": ci, "estimable": ci is not None,
            "not_estimable_reason": None if ci is not None else "zero_total_within_stratum_variance",
            **_interpret_interval(estimate, ci)}


def _bootstrap(roots):
    n_strata, n_roots = roots.shape
    rng = np.random.Generator(np.random.PCG64(_BOOT_SEED))
    # Draw order: replicate, fixed stratum, then eight draws from sorted block IDs.
    indices = rng.integers(n_roots, size=(_BOOT_REPS, n_strata, n_roots), dtype=np.int64)
    sampled = roots[np.arange(n_strata)[:, None], indices]
    estimates = sampled.mean(axis=2).mean(axis=1)
    ci = np.percentile(estimates, [2.5, 97.5], method="linear").tolist()
    return {"method": "stratified_root_percentile", "role": "sensitivity_only",
            "rng": "PCG64", "seed": _BOOT_SEED, "replicates": _BOOT_REPS,
            "percentile_method": "linear", "ci95": ci}


def analyze(games: list[dict]) -> dict:
    """Validate a complete benchmark and return JSON-serializable statistics.

    Each globally unique integer block ID denotes one opening in one stratum.
    Required keys: block, layout, opponent, seat, arm, outcome. Extra keys are
    ignored. Invalid data raise ValueError; no partial analysis is returned.

    scores[arm] contains W/L/U counts overall and by_opponent. The same-seat
    table is overall and by_seat. Each root_contrasts entry (sorted by block)
    contains two seat differences in win indicators and their mean. primary
    weights the four stratum means equally. Only its unrounded t interval sets
    branch and flags; flags mean "criterion met", not a decision to promote.
    bootstrap is sensitivity only; secondary loss and U differences are descriptive.
    """
    blocks = _validated_blocks(games)
    scores = {arm: {"overall": dict.fromkeys(_OUTCOMES, 0),
                    "by_opponent": {opp: dict.fromkeys(_OUTCOMES, 0) for opp in _OPPONENTS}}
              for arm in _ARMS}
    discordance = {"overall": dict.fromkeys(_PAIR_KIND.values(), 0),
                   "by_seat": {seat: dict.fromkeys(_PAIR_KIND.values(), 0) for seat in _SEATS}}
    by_stratum = {key: [] for key in _STRATA}
    contrasts = []
    for block in sorted(blocks):
        (layout, opponent), cells = blocks[block]
        seat_differences = {}
        for seat in _SEATS:
            for arm in _ARMS:
                outcome = cells[seat, arm]
                scores[arm]["overall"][outcome] += 1
                scores[arm]["by_opponent"][opponent][outcome] += 1
            gg, rg = cells[seat, "GG"] == "W", cells[seat, "RG"] == "W"
            kind = _PAIR_KIND[gg, rg]
            discordance["overall"][kind] += 1
            discordance["by_seat"][seat][kind] += 1
            seat_differences[seat] = int(gg) - int(rg)
        difference = sum(seat_differences.values()) / len(_SEATS)
        by_stratum[layout, opponent].append(difference)
        contrasts.append({"block": block, "layout": layout, "opponent": opponent,
                          "seat_differences": seat_differences, "win_difference": difference})

    roots = np.asarray([by_stratum[key] for key in _STRATA], dtype=np.float64)
    primary = _primary(roots)
    n_per_arm = _N_GAMES // len(_ARMS)
    primary["win_fractions"] = {arm: scores[arm]["overall"]["W"] / n_per_arm for arm in _ARMS}
    gg, rg = scores["GG"]["overall"], scores["RG"]["overall"]
    secondary = {"role": "descriptive_only", "loss_difference": (gg["L"] - rg["L"]) / n_per_arm,
                 "u_difference": (gg["U"] - rg["U"]) / n_per_arm}
    warnings = [
        "The 32 openings are the sampling units, not the 128 games or 64 same-seat pairs. "
        "Block IDs and balance can be checked; distinct opening positions and independence are assumed.",
        "U remains in the win-fraction denominator with win indicator zero; it is not a loss.",
        "The paired t interval is approximate with eight roots per fixed stratum. The target gives "
        "equal weight to these four layout/opponent combinations, not to a broader opponent population.",
        "Loss/U differences and opponent/seat breakdowns are descriptive; there are no subgroup tests.",
        "Excluding a ten-point gain alone does not establish superiority or practical equivalence.",
        "The root bootstrap is sensitivity only. It cannot set the branch or flags, support promotion, "
        "or determine a final decision.",
    ]
    if not primary["estimable"]:
        warnings.append("Zero total within-stratum variance: the primary interval is not estimable. "
                        "A point estimate or collapsed bootstrap interval does not establish equality.")
    return {"scores": scores, "same_seat_discordance": discordance, "root_contrasts": contrasts,
            "primary": primary, "bootstrap": _bootstrap(roots), "secondary": secondary,
            "warnings": warnings}
