"""Descriptive all-Leaf decoder factorial summaries; no study execution or I/O.

summarize(rows) and paired_units(rows) accept the normalized game schema used by
temporal_factorial_metrics, with arms GK/GI/RK/RI. G is genetic, R is resampling,
K is the existing endpoint-key control and I is index. Require 64 games per arm:
32 paired seeds, eight layout/opponent/generation strata, four replicates 0..3,
and both colors per arm/seed. GI/RI are 128 new games; GK/RK are 128 reused games.

The parent validator owns legal replay, all-Leaf/decoder configuration and source
provenance. This module checks normalized records and complete paired coverage.
Estimates, bounds, intervals and cost ratios are exact Fraction strings; counts
remain integers. Cost records describe decision work, not process wall time.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from random import Random

from temporal_factorial_metrics import (
    COST_FIELDS, _linear, _ordered, _validate_row as _validate_temporal_row,
    cost_summary as _temporal_cost_summary,
)
from temporal_transfer_metrics import CONTINUOUS, HORIZONS, average, endpoint, need

ARMS = ("GK", "GI", "RK", "RI")
CONTRASTS = (("GK", "GI"), ("RK", "RI"), ("GK", "RK"), ("GI", "RI"))
INTERACTION = "(GK-GI)-(RK-RI)"
EFFECTS = {a + "-" + b: {a: 1, b: -1} for a, b in CONTRASTS}
EFFECTS[INTERACTION] = {"GK": 1, "GI": -1, "RK": -1, "RI": 1}
OUTCOMES = {"win": "W", "loss": "L", "unresolved": "U"}
METRICS = tuple(OUTCOMES) + CONTINUOUS
BOOTSTRAP_METRICS = METRICS
BOOTSTRAP_SEED = 9171181
BOOTSTRAP_REPLICATES = 20000
BOOTSTRAP_INDICES = (499, 19499)
# Schema aliases only, not objective/decoder equivalences. Never report these.
_SCHEMA_ARMS = {"GK": "GL", "GI": "GM", "RK": "RL", "RI": "RM"}


def _validate_row(row):
    need(isinstance(row, dict), "Normalized row must be an object")
    need(row["arm"] in ARMS, "Unknown decoder arm")
    _validate_temporal_row(dict(row, arm=_SCHEMA_ARMS[row["arm"]]))


def eventual_win_bounds(arms):
    """Logical W..W+U extrema, not confidence intervals or draw assignments."""
    bounds = {arm: (Fraction(v["outcomes"]["W"], v["games"]),
                    Fraction(v["outcomes"]["W"] + v["outcomes"]["U"], v["games"]))
              for arm, v in arms.items()}
    effects = {}
    for name, coefficients in EFFECTS.items():
        effects[name] = [str(_linear(coefficients, {
            arm: bounds[arm][end if coefficient > 0 else 1-end]
            for arm, coefficient in coefficients.items()})) for end in (0, 1)]
    return {"arms": {arm: [str(x) for x in pair] for arm, pair in bounds.items()},
            "contrasts": effects,
            "meaning": "logical eventual-win bounds from W/U extrema; not confidence intervals"}


def panel(rows):
    result = {}
    for horizon in HORIZONS:
        arms, arm_values = {}, {}
        for arm in ARMS:
            points = [endpoint(row, horizon) for row in rows if row["arm"] == arm]
            need(bool(points), "Missing arm in panel")
            counts = Counter(point["outcome"] for point in points)
            means = {key: average(point[key] for point in points) for key in CONTINUOUS}
            arms[arm] = {"games": len(points), "outcomes": {k: counts[k] for k in OUTCOMES.values()},
                         "means": {key: str(value) for key, value in means.items()}}
            arm_values[arm] = {key: Fraction(counts[outcome], len(points))
                               for key, outcome in OUTCOMES.items()} | means
        need(len({value["games"] for value in arms.values()}) == 1, "Unbalanced panel")
        contrasts = {name: {metric: str(_linear(coefficients, {
            arm: arm_values[arm][metric] for arm in coefficients})) for metric in METRICS}
            for name, coefficients in EFFECTS.items()}
        result[str(horizon)] = {"arms": arms, "contrasts": contrasts,
                               "eventual_win_bounds": eventual_win_bounds(arms)}
    return result


def paired_units(rows):
    """Return (unit values, stratum -> unit IDs), with deterministic key order."""
    try:
        need(isinstance(rows, (list, tuple)) and len(rows) == 256, "Require all256 distinct games")
        groups, strata, seeds, values = defaultdict(list), defaultdict(list), set(), {}
        for row in rows:
            _validate_row(row)
            groups[row["pair_id"]].append(row)
        need(len({row["id"] for row in rows}) == 256, "Duplicate game id")
        need(len(groups) == 32, "Require32 paired seed units")
        need(len({str(key) for key in groups}) == 32, "Ambiguous serialized pair identifiers")
        for identity in _ordered(groups):
            group = groups[identity]
            need(len(group) == 8 and {(row["arm"], row["own_color"]) for row in group}
                 == {(arm, color) for arm in ARMS for color in ("R", "G")},
                 "Incomplete or duplicated paired unit")
            metadata = {(row["stratum"], row["layout"], row["opponent"], row["generations"],
                         row["replicate"], row["seed"]) for row in group}
            need(len(metadata) == 1, "Paired metadata differ")
            stratum, layout, opponent, generations, replicate, seed = next(iter(metadata))
            need(seed not in seeds, "Repeated independent seed")
            seeds.add(seed)
            strata[stratum].append(identity)
            values[identity] = {"stratum": stratum, "layout": layout, "opponent": opponent,
                "generations": generations, "replicate": replicate, "seed": seed,
                "contrasts": panel(group)["500"]["contrasts"]}
        need(len(strata) == 8 and all(len(ids) == 4 for ids in strata.values()), "Require eight four-seed strata")
        need(len({str(key) for key in strata}) == 8, "Ambiguous serialized stratum identifiers")
        seen = set()
        for identities in strata.values():
            group = [values[key] for key in identities]
            design = {(value["layout"], value["opponent"], value["generations"]) for value in group}
            need(len(design) == 1 and not design & seen
                 and {value["replicate"] for value in group} == set(range(4)),
                 "Stratum design or replicate mismatch")
            seen.update(design)
        return values, {key: strata[key] for key in _ordered(strata)}
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed normalized decoder factorial record: " + str(exc)) from exc


def bootstrap(values, strata):
    keys = [(effect, metric) for effect in EFFECTS for metric in BOOTSTRAP_METRICS]
    groups = [strata[key] for key in _ordered(strata)]
    vectors = []
    for effect, metric in keys:
        scaled = [2 * Fraction(values[identity]["contrasts"][effect][metric])
                  for group in groups for identity in group]
        need(all(value.denominator == 1 for value in scaled), "Nonintegral two-color endpoint")
        vectors.append([int(value) for value in scaled])
    distributions = [[] for _ in keys]
    random = Random(BOOTSTRAP_SEED)
    for _ in range(BOOTSTRAP_REPLICATES):
        # Reuse this joint draw for every endpoint/effect, preserving arms/colors.
        draws = [4 * stratum + random.randrange(4) for stratum in range(8) for _ in range(4)]
        for vector, samples in zip(vectors, distributions):
            samples.append(sum(vector[index] for index in draws))
    intervals = {}
    for (effect, metric), samples in zip(keys, distributions):
        samples.sort()
        intervals.setdefault(effect, {})[metric] = [
            str(Fraction(samples[index], 64)) for index in BOOTSTRAP_INDICES]
    return {"seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_REPLICATES,
        "indices": list(BOOTSTRAP_INDICES), "paired_seed_units": 32, "strata": 8,
        "paired_seeds_per_stratum": 4, "horizon": 500, "metrics": list(BOOTSTRAP_METRICS),
        "joint_draws_all_effects": True, "descriptive_only": True,
        "method": "stratified percentile; four paired seeds per stratum, eight equal strata; "
                  "all four arms and both colors kept together; retrospective descriptive only",
        "intervals": intervals}


def cost_summary(rows):
    """Reuse recorded-work accounting, expressing its ratios exactly."""
    result = _temporal_cost_summary(rows)
    result["median_played_plies"] = str(Fraction(result["median_played_plies"]))
    for phase in ("own", "external"):
        totals = result["totals"]
        count = totals[phase + "_search_count"]
        result[phase + "_mean_evaluations_per_search"] = (
            str(Fraction(totals[phase + "_evaluated_states"], count)) if count else None)
        result[phase + "_mean_search_ms"] = (
            str(Fraction(totals[phase + "_elapsed_ns"], count * 1000000)) if count else None)
    return result


def summarize(rows):
    values, strata = paired_units(rows)
    result = {"scope": "retrospective all-Leaf decoder factorial; 128 new GI/RI games plus "
        "128 reused GK/RK controls; descriptive only, not sealed, confirmatory, or equal-time",
        "games": len(rows), "paired_seed_units": len(values), "overall": panel(rows), "paired_units": values,
        "bootstrap": bootstrap(values, strata),
        "cost": {arm: cost_summary([row for row in rows if row["arm"] == arm]) for arm in ARMS},
        "cost_by_source": {
            "new_GI_RI": cost_summary([row for row in rows if row["arm"] in ("GI", "RI")]),
            "reused_GK_RK": cost_summary([row for row in rows if row["arm"] in ("GK", "RK")])},
        "source_metadata": "All-Leaf/decoder configuration, frozen source identities, runtime bridges "
            "and receipt wall times must be supplied by the runner/validator; costs here are recorded "
            "per-decision work, not process wall time or new execution of reused games"}
    for key in ("layout", "opponent", "generations", "own_color", "stratum"):
        result["by_" + key] = {str(value): panel([row for row in rows if row[key] == value])
                              for value in _ordered({row[key]: None for row in rows})}
    for effect in EFFECTS:
        for metric in METRICS:
            estimate = average(average(values[identity]["contrasts"][effect][metric] for identity in group)
                               for group in strata.values())
            need(estimate == Fraction(result["overall"]["500"]["contrasts"][effect][metric]),
                 "Paired estimator mismatch")
    result["primary"] = {"contrast": INTERACTION, "endpoint": "normal-win incidence by500 total plies",
        "estimate": result["overall"]["500"]["contrasts"][INTERACTION]["win"],
        "descriptive_interval": result["bootstrap"]["intervals"][INTERACTION]["win"],
        "eventual_win_bounds": result["overall"]["500"]["eventual_win_bounds"]["contrasts"][INTERACTION]}
    result["interpretation"] = {"automatic_promotion": False,
        "warning": "A positive interaction can arise solely from resampling harm (RK worse than RI), "
            "without genetic gain (GK better than GI); inspect all simple effects. No success screen "
            "or confirmatory significance claim is defined.",
        "representation_package": "Endpoint-key versus index changes the representation package, "
            "including its prior distribution; this is not an isolated causal effect of stability.",
        "game_theory": "These descriptive fullgames do not establish a Nash equilibrium or Nash optimality."}
    result["cap_sensitivity"] = {arm: {"resolved_after250_by500": sum(
        endpoint(row, 250)["outcome"] == "U" and endpoint(row, 500)["outcome"] != "U"
        for row in rows if row["arm"] == arm),
        "unresolved_at500": sum(row["outcome"] == "U" for row in rows if row["arm"] == arm),
        "no_moves": sum(row["terminal_kind"] == "no_moves" for row in rows if row["arm"] == arm)} for arm in ARMS}
    result["repeat_diagnostics"] = {arm: [dict(row["repeat_diagnostics"])
        for row in sorted(rows, key=lambda row: row["id"]) if row["arm"] == arm] for arm in ARMS}
    return result
