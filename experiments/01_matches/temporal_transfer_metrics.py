"""Paired full-game summaries. Unresolved games never receive a draw score."""
from collections import Counter, defaultdict
from fractions import Fraction
from random import Random
from statistics import median

ARMS = ("GL", "GM", "RM")
HORIZONS = (250, 300, 400, 500)
CONTRASTS = (("GM", "GL"), ("GM", "RM"), ("GL", "RM"))
CONTINUOUS = ("own_goals", "opp_goals", "goal_progress", "assignment_progress", "goal_balance")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def average(values):
    values = list(values)
    need(bool(values), "Empty estimator")
    return sum((Fraction(v) for v in values), Fraction()) / len(values)


def endpoint(row, horizon):
    value = row["checkpoints"][str(horizon)]
    need(value["outcome"] in ("W", "L", "U"), "Unknown endpoint outcome")
    return value


def panel(rows):
    result = {}
    for horizon in HORIZONS:
        arms = {}
        for arm in ARMS:
            points = [endpoint(row, horizon) for row in rows if row["arm"] == arm]
            need(bool(points), "Missing arm in panel")
            counts = Counter(p["outcome"] for p in points)
            arms[arm] = {"games": len(points), "outcomes": {k: counts[k] for k in ("W", "L", "U")},
                "means": {key: str(average(p[key] for p in points)) for key in CONTINUOUS}}
        need(len({v["games"] for v in arms.values()}) == 1, "Unbalanced panel")
        contrasts = {}
        for a, b in CONTRASTS:
            n = arms[a]["games"]
            contrasts[a+"-"+b] = {"win": str(Fraction(arms[a]["outcomes"]["W"]-arms[b]["outcomes"]["W"], n)),
                "loss": str(Fraction(arms[a]["outcomes"]["L"]-arms[b]["outcomes"]["L"], n)),
                "unresolved": str(Fraction(arms[a]["outcomes"]["U"]-arms[b]["outcomes"]["U"], n)),
                **{key: str(Fraction(arms[a]["means"][key])-Fraction(arms[b]["means"][key])) for key in CONTINUOUS}}
        result[str(horizon)] = {"arms": arms, "contrasts": contrasts}
    return result


def paired_units(rows):
    need(len(rows) == 192 and len({r["id"] for r in rows}) == 192, "Require all192 distinct games")
    units = defaultdict(list)
    for row in rows:
        need(row["arm"] in ARMS and row["own_color"] in ("R", "G"), "Unknown arm/seat")
        need(row["layout"] in ("offset", "opposite") and row["opponent"] in ("alphabeta", "flatmc")
             and row["generations"] in (8, 32) and row["max_plies"] == 500, "Design domain drift")
        units[row["pair_id"]].append(row)
    need(len(units) == 32, "Require32 paired seed units")
    strata = defaultdict(list)
    seeds = set()
    values = {}
    for identity, group in sorted(units.items()):
        need(len(group) == 6 and {(r["arm"], r["own_color"]) for r in group}
             == {(a, c) for a in ARMS for c in ("R", "G")}, "Incomplete or duplicated paired unit")
        metadata = {(r["stratum"], r["layout"], r["opponent"], r["generations"], r["replicate"], r["seed"]) for r in group}
        need(len(metadata) == 1, "Paired metadata differ")
        stratum, layout, opponent, generations, replicate, seed = next(iter(metadata))
        need(type(seed) is int and 0 < seed < 2**64 and seed not in seeds, "Repeated/invalid independent seed")
        need(type(replicate) is int and 0 <= replicate < 4, "Invalid replicate")
        seeds.add(seed)
        strata[stratum].append(identity)
        lookup = {(r["arm"], r["own_color"]): r for r in group}
        values[identity] = {"stratum": stratum, "layout": layout, "opponent": opponent,
            "generations": generations, "replicate": replicate, "seed": seed, "contrasts": {}}
        for a, b in CONTRASTS:
            values[identity]["contrasts"][a+"-"+b] = {}
            for metric, outcome in (("win", "W"), ("loss", "L")):
                numerator = sum(int(endpoint(lookup[a, color], 500)["outcome"] == outcome)
                                - int(endpoint(lookup[b, color], 500)["outcome"] == outcome) for color in ("R", "G"))
                values[identity]["contrasts"][a+"-"+b][metric] = str(Fraction(numerator, 2))
    need(len(strata) == 8 and all(len(ids) == 4 for ids in strata.values()), "Require eight four-seed strata")
    seen_design = set()
    for identity, ids in strata.items():
        group = [values[key] for key in ids]
        design = {(r["layout"], r["opponent"], r["generations"]) for r in group}
        need(len(design) == 1 and not design & seen_design and {r["replicate"] for r in group} == set(range(4)),
             "Stratum design or replicate mismatch")
        seen_design.update(design)
    return values, dict(sorted(strata.items()))


def bootstrap(values, strata):
    keys = [(a+"-"+b, metric) for a, b in CONTRASTS for metric in ("win", "loss")]
    groups = list(strata.values())
    vectors = {key: [[int(2*Fraction(values[i]["contrasts"][key[0]][key[1]])) for i in ids]
                     for ids in groups] for key in keys}
    distribution = {key: [] for key in keys}
    random = Random(9170561)
    for _ in range(20000):
        draws = [[random.randrange(4) for _ in range(4)] for _ in groups]
        for key in keys:
            distribution[key].append(sum(vectors[key][s][i] for s, sample in enumerate(draws) for i in sample))
    result = {}
    for (contrast, metric), samples in distribution.items():
        samples.sort()
        result.setdefault(contrast, {})[metric] = [str(Fraction(samples[i], 64)) for i in (499, 19499)]
    return {"seed": 9170561, "replicates": 20000, "indices": [499, 19499], "paired_seed_units": 32,
        "method": "stratified percentile; four paired seeds per stratum, eight equal strata; descriptive",
        "intervals": result}


def screen(result, contrast):
    effect = result["overall"]["500"]["contrasts"][contrast]
    checks = {"positive_win_incidence500": Fraction(effect["win"]) > 0,
        "descriptive_lower_above_zero": Fraction(result["bootstrap"]["intervals"][contrast]["win"][0]) > 0,
        "no_aggregate_loss_increase": Fraction(effect["loss"]) <= 0,
        "nonnegative_win250": Fraction(result["overall"]["250"]["contrasts"][contrast]["win"]) >= 0}
    for key in ("layout", "opponent", "generations"):
        checks["nonnegative_each_"+key] = all(Fraction(p["500"]["contrasts"][contrast]["win"]) >= 0
                                              for p in result["by_"+key].values())
    return {"checks": checks, "passed": all(checks.values()),
        "meaning": "eligibility for fresh equal-time check only; no default promotion or universal claim"}


def costs(rows):
    result = {}
    for arm in ARMS:
        selected = [r for r in rows if r["arm"] == arm]
        totals = Counter()
        for row in selected:
            totals.update(row["costs"])
        own = totals["own_search_count"]
        external = totals["external_search_count"]
        result[arm] = {"games": len(selected), "plies": sum(r["plies"] for r in selected),
            "median_played_plies": median(r["plies"] for r in selected), "totals": dict(totals),
            "own_mean_evaluations_per_search": totals["own_evaluated_states"]/own if own else None,
            "external_mean_evaluations_per_search": totals["external_evaluated_states"]/external if external else None,
            "own_mean_search_ms": totals["own_elapsed_ns"]/own/1e6 if own else None,
            "external_mean_search_ms": totals["external_elapsed_ns"]/external/1e6 if external else None}
    return result


def summarize(rows):
    values, strata = paired_units(rows)
    result = {"scope": "fresh initial-board development confirmation; familiar opponents; not equal-time or sealed holdout",
        "games": len(rows), "paired_seed_units": len(values), "overall": panel(rows), "paired_units": values,
        "bootstrap": bootstrap(values, strata), "cost": costs(rows)}
    for key in ("layout", "opponent", "generations", "own_color", "stratum"):
        result["by_"+key] = {str(value): panel([r for r in rows if r[key] == value]) for value in sorted({r[key] for r in rows})}
    for contrast in ("GM-GL", "GM-RM"):
        estimate = average(v["contrasts"][contrast]["win"] for v in values.values())
        need(estimate == Fraction(result["overall"]["500"]["contrasts"][contrast]["win"]), "Paired estimator mismatch")
    result["primary"] = {"contrast": "GM-GL", "endpoint": "normal win by500 total plies",
        "estimate": result["overall"]["500"]["contrasts"]["GM-GL"]["win"],
        "descriptive_interval": result["bootstrap"]["intervals"]["GM-GL"]["win"]}
    result["objective_transfer_screen"] = screen(result, "GM-GL")
    result["genetic_added_value_screen"] = screen(result, "GM-RM")
    result["cap_sensitivity"] = {arm: {"resolved_after250_by500": sum(
        endpoint(r, 250)["outcome"] == "U" and endpoint(r, 500)["outcome"] != "U" for r in rows if r["arm"] == arm),
        "unresolved_at500": sum(endpoint(r, 500)["outcome"] == "U" for r in rows if r["arm"] == arm),
        "no_moves": sum(r["terminal_kind"] == "no_moves" for r in rows if r["arm"] == arm)} for arm in ARMS}
    if all("repeat_diagnostics" in r for r in rows):
        result["repeat_diagnostics"] = {arm: [r["repeat_diagnostics"] for r in rows if r["arm"] == arm] for arm in ARMS}
    return result
