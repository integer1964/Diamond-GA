"""Prospective paired replication summaries, separate from development results."""
from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import sqrt

from scipy.stats import t

import decoder_factorial_metrics as prior

PRIMARY = ("GI-RI", "RK-RI")


def paired_units(rows, seeds_per_stratum):
    prior.need(type(seeds_per_stratum) is int and seeds_per_stratum >= 2, "Invalid sample size")
    prior.need(len(rows) == 64 * seeds_per_stratum, "Incomplete replication")
    prior.need(len({r["id"] for r in rows}) == len(rows), "Duplicate game ID")
    groups, strata, values, seeds = defaultdict(list), defaultdict(list), {}, set()
    for row in rows:
        prior.need(type(row["replicate"]) is int and 0 <= row["replicate"] < seeds_per_stratum,
                   "Invalid replication index")
        # Reuse record checks only; the old cohort limited replicate to0..3.
        # Preserve the real index below and in every reported/stored row.
        prior._validate_row(dict(row, replicate=0))
        groups[row["pair_id"]].append(row)
    for identity, group in sorted(groups.items()):
        prior.need(len(group) == 8 and {(r["arm"], r["own_color"]) for r in group}
                   == set(product(prior.ARMS, ("R", "G"))), "Incomplete paired seed")
        metadata = {(r["layout"], r["opponent"], r["generations"], r["stratum"],
                     r["replicate"], r["seed"]) for r in group}
        prior.need(len(metadata) == 1, "Paired metadata mismatch")
        layout, opponent, generations, stratum, replicate, seed = metadata.pop()
        prior.need(seed not in seeds, "Seed reused between independent units")
        seeds.add(seed)
        strata[stratum].append(identity)
        values[identity] = {"layout": layout, "opponent": opponent, "generations": generations,
            "replicate": replicate, "seed": seed, "contrasts": prior.panel(group)["500"]["contrasts"]}
    prior.need(len(strata) == 8, "Require eight strata")
    seen = set()
    for identities in strata.values():
        group = [values[key] for key in identities]
        design = {(v["layout"], v["opponent"], v["generations"]) for v in group}
        prior.need(len(group) == seeds_per_stratum and len(design) == 1 and not seen & design
                   and {v["replicate"] for v in group} == set(range(seeds_per_stratum)),
                   "Stratum coverage mismatch")
        seen.update(design)
    prior.need(seen == set(product(("offset", "opposite"), ("alphabeta", "flatmc"), (8, 32))),
               "Factor coverage mismatch")
    return values, strata


def interval(values, strata, effect, metric, family_size=1):
    """Equal-stratum paired mean, with approximate Satterthwaite t uncertainty."""
    means, variances, counts = [], [], []
    for identities in strata.values():
        x = [Fraction(values[key]["contrasts"][effect][metric]) for key in identities]
        mean = sum(x) / len(x)
        means.append(mean)
        variances.append(sum((v - mean) ** 2 for v in x) / (len(x) - 1))
        counts.append(len(x))
    estimate = sum(means) / len(means)
    components = [float(v / n) / len(means) ** 2 for v, n in zip(variances, counts)]
    variance = sum(components)
    if not variance:
        return {"estimate": str(estimate), "standard_error": 0.0, "interval": None,
            "df": None, "family_size": family_size,
            "warning": "No observed within-stratum variation; uncertainty is not known to be zero."}
    df = variance ** 2 / sum(v ** 2 / (n - 1) for v, n in zip(components, counts))
    half = float(t.ppf(1 - 0.05 / (2 * family_size), df)) * sqrt(variance)
    return {"estimate": str(estimate), "standard_error": sqrt(variance), "df": df,
        "interval": [float(estimate) - half, float(estimate) + half], "family_size": family_size,
        "method": "Approximate stratified paired t; Bonferroni across stated family, not exact finite-sample inference"}


def summarize(rows, seeds_per_stratum):
    values, strata = paired_units(rows, seeds_per_stratum)
    overall = prior.panel(rows)
    primary = {effect: interval(values, strata, effect, "own_goals", 2) for effect in PRIMARY}
    win = interval(values, strata, prior.INTERACTION, "win")
    win["warning"] = "Secondary sparse-event estimate; a narrow plug-in interval is not strong win-rate evidence."
    result = {"scope": "Fresh within-condition replication; no old games in these estimates; no model tuning",
        "games": len(rows), "paired_seed_units": len(values), "seeds_per_stratum": seeds_per_stratum,
        "primary_endpoint": "Own goal pieces at normal termination or 500 total plies, whichever occurs first",
        "primary": primary, "secondary_win_interaction": win, "overall": overall,
        "cost": {arm: prior.cost_summary([r for r in rows if r["arm"] == arm]) for arm in prior.ARMS},
        "paired_units": values, "automatic_model_promotion": False,
        "unresolved": "U is unresolved, never draw, loss, half-win, or goal-count adjudication"}
    for key in ("layout", "opponent", "generations", "own_color"):
        result["by_" + key] = {str(value): prior.panel([r for r in rows if r[key] == value])
            for value in sorted({r[key] for r in rows})}
    for effect in PRIMARY:
        prior.need(primary[effect]["estimate"] == overall["500"]["contrasts"][effect]["own_goals"],
                   "Paired estimator mismatch")
    return result
