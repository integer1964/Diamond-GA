"""Retrospective four-arm completion of the temporal-transfer experiment.

summarize(rows) requires all 256 already validated normalized game records.
The schema is temporal_transfer_validate's production schema, extended with RL.
This module checks cohort pairing and normalized-record consistency, not legal
replay, frozen identities, or receipt provenance. The runner attaches source
references and receipt wall times; row work counters are not process wall time.
No old module globals are changed, and no study files are read or written.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from math import isfinite
from random import Random
from statistics import median

from temporal_transfer_metrics import CONTINUOUS, HORIZONS, average, endpoint, need

ARMS = ("GL", "GM", "RL", "RM")
CONTRASTS = (("GM", "GL"), ("RM", "RL"), ("GL", "RL"), ("GM", "RM"))
INTERACTION = "(GM-GL)-(RM-RL)"
EFFECTS = {a + "-" + b: {a: 1, b: -1} for a, b in CONTRASTS}
EFFECTS[INTERACTION] = {"GM": 1, "GL": -1, "RM": -1, "RL": 1}
OUTCOMES = {"win": "W", "loss": "L", "unresolved": "U"}
METRICS = tuple(OUTCOMES) + CONTINUOUS
BOOTSTRAP_METRICS = ("win", "loss", "goal_progress")
BOOTSTRAP_SEED = 9170581
BOOTSTRAP_REPLICATES = 20000
BOOTSTRAP_INDICES = (499, 19499)
# Kept local to avoid importing the replay validator and its numerical runtime.
COST_FIELDS = ("own_search_count", "external_search_count", "own_evaluated_states",
               "external_evaluated_states", "own_elapsed_ns", "external_elapsed_ns",
               "own_pairings", "own_generations")
POINT_FIELDS = {"observed_ply", "outcome", "own_assignment", "opp_assignment",
                "score", "score_fast", *CONTINUOUS}
REPEAT_FIELDS = {"unique_states", "repeated_states", "repeat_visits", "maximum_visits"}


def _integer(value, label, low=0, high=None):
    need(type(value) is int and value >= low and (high is None or value <= high),
         "Invalid integer: " + label)


def _identifier(value, label):
    need((isinstance(value, str) and bool(value.strip()))
         or (type(value) is int and value >= 0), "Invalid identifier: " + label)


def _ordered(mapping):
    return sorted(mapping, key=lambda value: (type(value).__name__, value))


def _validate_row(row):
    need(isinstance(row, dict), "Normalized row must be an object")
    need(isinstance(row["id"], str) and bool(row["id"].strip()), "Invalid game id")
    for key in ("pair_id", "stratum"):
        _identifier(row[key], key)
    _integer(row["replicate"], "replicate", high=3)
    _integer(row["seed"], "seed", low=1, high=2**64-1)
    _integer(row["generations"], "generations")
    _integer(row["max_plies"], "max_plies")
    need(row["arm"] in ARMS and row["own_color"] in ("R", "G"), "Unknown arm/seat")
    need(row["layout"] in ("offset", "opposite")
         and row["opponent"] in ("alphabeta", "flatmc")
         and row["generations"] in (8, 32) and row["max_plies"] == 500,
         "Design domain drift")
    _integer(row["plies"], "plies", high=500)
    need(row["terminal_kind"] in ("win", "horizon", "no_moves"), "Invalid terminal kind")
    need(row["outcome"] in OUTCOMES.values(), "Invalid final outcome")
    need((row["terminal_kind"] == "win") == (row["outcome"] in ("W", "L")),
         "Terminal kind/outcome mismatch")
    need(row["terminal_kind"] != "horizon" or row["plies"] == 500, "Premature cap")
    if row["outcome"] == "W":
        _integer(row["win_ply"], "win_ply", high=500)
        need(row["win_ply"] == row["plies"], "Win ply mismatch")
    else:
        need(row["win_ply"] is None, "Non-win has win ply")
    need(isinstance(row["checkpoints"], dict)
         and set(row["checkpoints"]) == {str(h) for h in HORIZONS}, "Missing/extra checkpoints")
    origins, absorbed = set(), None
    for horizon in HORIZONS:
        point = endpoint(row, horizon)
        need(isinstance(point, dict) and set(point) == POINT_FIELDS, "Invalid checkpoint schema")
        _integer(point["observed_ply"], "observed_ply", high=500)
        need(point["observed_ply"] == min(horizon, row["plies"]), "Checkpoint observation drift")
        expected = row["outcome"] if horizon >= row["plies"] else "U"
        need(point["outcome"] == expected, "Checkpoint outcome/absorption drift")
        for key in ("own_goals", "opp_goals"):
            _integer(point[key], key, high=10)
        for key in ("own_assignment", "opp_assignment"):
            _integer(point[key], key)
        for key in ("goal_progress", "assignment_progress", "goal_balance"):
            need(type(point[key]) is int, "Invalid integer: " + key)
        need(point["goal_balance"] == point["own_goals"] - point["opp_goals"], "Goal balance drift")
        origin = (point["own_goals"] - point["goal_progress"],
                  point["own_assignment"] + point["assignment_progress"])
        need(0 <= origin[0] <= 10 and origin[1] >= 0, "Invalid progress origin")
        origins.add(origin)
        for key in ("score", "score_fast"):
            need(type(point[key]) in (int, float) and isfinite(point[key]), "Nonfinite/invalid score")
        need((point["own_goals"] == 10) == (point["outcome"] == "W")
             and (point["opp_goals"] == 10) == (point["outcome"] == "L"), "Goals/outcome mismatch")
        if horizon >= row["plies"]:
            need(absorbed is None or point == absorbed, "Absorbed checkpoint changed")
            absorbed = point
    need(len(origins) == 1, "Progress baseline changes across checkpoints")
    costs = row["costs"]
    need(isinstance(costs, dict) and set(costs) == set(COST_FIELDS), "Invalid cost schema")
    for key, value in costs.items():
        _integer(value, key)
    own = (row["plies"] + int(row["own_color"] == "R")) // 2
    need(costs["own_search_count"] == own and costs["external_search_count"] == row["plies"] - own,
         "Role search counts/plies mismatch")
    generations = row["generations"]
    searches, remainder = divmod(costs["own_generations"], generations)
    need(remainder == 0 and searches <= own
         and costs["own_pairings"] == searches * (generations + 1) * 64,
         "Generation/pairing accounting drift")
    need(costs["own_evaluated_states"] <= 1000000 * own
         and costs["external_evaluated_states"] <= 2000 * costs["external_search_count"],
         "Evaluation cap accounting drift")
    repeat = row["repeat_diagnostics"]
    need(isinstance(repeat, dict) and set(repeat) == REPEAT_FIELDS, "Invalid repeat schema")
    for key, value in repeat.items():
        _integer(value, key)
    unique, repeats, visits, maximum = (repeat[k] for k in
        ("unique_states", "repeated_states", "repeat_visits", "maximum_visits"))
    need(1 <= unique <= row["plies"] + 1 and unique + visits == row["plies"] + 1
         and 0 <= repeats <= min(unique, visits) and 1 <= maximum <= visits + 1
         and visits <= repeats * (maximum - 1), "Repeat accounting drift")


def _linear(coefficients, values):
    return sum((coefficient * values[arm] for arm, coefficient in coefficients.items()), Fraction())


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
            "contrasts": effects, "meaning": "logical eventual-win bounds from W/U extrema; not confidence intervals"}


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
            arm_values[arm] = {key: Fraction(counts[outcome], len(points)) for key, outcome in OUTCOMES.items()} | means
        need(len({value["games"] for value in arms.values()}) == 1, "Unbalanced panel")
        contrasts = {name: {metric: str(_linear(coefficients, {
            arm: arm_values[arm][metric] for arm in coefficients})) for metric in METRICS}
            for name, coefficients in EFFECTS.items()}
        result[str(horizon)] = {"arms": arms, "contrasts": contrasts,
                               "eventual_win_bounds": eventual_win_bounds(arms)}
    return result


def paired_units(rows):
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
                 and {value["replicate"] for value in group} == set(range(4)), "Stratum design or replicate mismatch")
            seen.update(design)
        return values, {key: strata[key] for key in _ordered(strata)}
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed normalized factorial record: " + str(exc)) from exc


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
        # One joint draw preserves all four arms and both colors within a seed.
        draws = [4 * stratum + random.randrange(4) for stratum in range(8) for _ in range(4)]
        for vector, samples in zip(vectors, distributions):
            samples.append(sum(vector[index] for index in draws))
    intervals = {}
    for (effect, metric), samples in zip(keys, distributions):
        samples.sort()
        intervals.setdefault(effect, {})[metric] = [str(Fraction(samples[index], 64)) for index in BOOTSTRAP_INDICES]
    return {"seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_REPLICATES, "indices": list(BOOTSTRAP_INDICES),
        "paired_seed_units": 32, "horizon": 500, "metrics": list(BOOTSTRAP_METRICS), "joint_draws_all_effects": True,
        "method": "stratified percentile; four paired seeds per stratum, eight equal strata; both colors kept together; retrospective descriptive",
        "intervals": intervals}


def cost_summary(rows):
    totals = {key: sum(row["costs"][key] for row in rows) for key in COST_FIELDS}
    result = {"games": len(rows), "plies": sum(row["plies"] for row in rows),
              "median_played_plies": median(row["plies"] for row in rows), "totals": totals,
              "charged_evaluated_states": totals["own_evaluated_states"] + totals["external_evaluated_states"],
              "charged_elapsed_ns": totals["own_elapsed_ns"] + totals["external_elapsed_ns"]}
    for phase in ("own", "external"):
        count = totals[phase + "_search_count"]
        result[phase + "_mean_evaluations_per_search"] = totals[phase + "_evaluated_states"] / count if count else None
        result[phase + "_mean_search_ms"] = totals[phase + "_elapsed_ns"] / count / 1e6 if count else None
    return result


def summarize(rows):
    values, strata = paired_units(rows)
    result = {"scope": "retrospective four-arm completion; 64 new RL games plus 192 archived GL/GM/RM games; not sealed, confirmatory, or equal-time",
        "games": len(rows), "paired_seed_units": len(values), "overall": panel(rows), "paired_units": values,
        "bootstrap": bootstrap(values, strata),
        "cost": {arm: cost_summary([row for row in rows if row["arm"] == arm]) for arm in ARMS},
        "cost_by_source": {"new_RL": cost_summary([row for row in rows if row["arm"] == "RL"]),
                           "reused_GL_GM_RM": cost_summary([row for row in rows if row["arm"] != "RL"])},
        "source_metadata": "Frozen source identities, runtime bridges and receipt wall times must be supplied by the runner; costs here are recorded per-decision work, not new execution of archived games"}
    for key in ("layout", "opponent", "generations", "own_color", "stratum"):
        result["by_" + key] = {str(value): panel([row for row in rows if row[key] == value])
                              for value in _ordered({row[key]: None for row in rows})}
    for effect in EFFECTS:
        for metric in METRICS:
            estimate = average(average(values[identity]["contrasts"][effect][metric] for identity in group)
                               for group in strata.values())
            need(estimate == Fraction(result["overall"]["500"]["contrasts"][effect][metric]), "Paired estimator mismatch")
    result["primary"] = {"contrast": INTERACTION, "endpoint": "normal-win incidence by500 total plies",
        "estimate": result["overall"]["500"]["contrasts"][INTERACTION]["win"],
        "descriptive_interval": result["bootstrap"]["intervals"][INTERACTION]["win"],
        "eventual_win_bounds": result["overall"]["500"]["eventual_win_bounds"]["contrasts"][INTERACTION]}
    result["interpretation"] = {"automatic_promotion": False,
        "warning": "A positive interaction can arise solely because RM worsens relative to RL; inspect all simple effects. No success screen or confirmatory significance claim is defined."}
    result["cap_sensitivity"] = {arm: {"resolved_after250_by500": sum(
        endpoint(row, 250)["outcome"] == "U" and endpoint(row, 500)["outcome"] != "U" for row in rows if row["arm"] == arm),
        "unresolved_at500": sum(row["outcome"] == "U" for row in rows if row["arm"] == arm),
        "no_moves": sum(row["terminal_kind"] == "no_moves" for row in rows if row["arm"] == arm)} for arm in ARMS}
    result["repeat_diagnostics"] = {arm: [dict(row["repeat_diagnostics"]) for row in sorted(rows, key=lambda row: row["id"])
                                        if row["arm"] == arm] for arm in ARMS}
    return result
