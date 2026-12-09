"""Pure descriptive summaries for 128 fresh reactive-fitness games at G32.

No I/O, runner, native execution, bootstrap, CI or power calculation. Two colors
form a seed unit; two seeds form each layout/opponent/external-cap stratum, with
eight equal strata. Budgets have DISTINCT seeds, not crossover budget pairing.
All counts are integers and means/differences/ratios are exact Fraction strings.
Only output labels G0/G1/R0/R1 are used, even in logical eventual-win bounds.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product

import decoder_factorial_metrics as prior

ARMS = ("G0", "G1", "R0", "R1")
MODES = {"G0": "shadow", "G1": "mixed", "R0": "shadow", "R1": "mixed"}
INTERACTION = "(G1-G0)-(R1-R0)"
EFFECTS = {"G1-G0": {"G1": 1, "G0": -1}, "R1-R0": {"R1": 1, "R0": -1},
           "G1-R1": {"G1": 1, "R1": -1}, "G0-R0": {"G0": 1, "R0": -1},
           INTERACTION: {"G1": 1, "G0": -1, "R1": -1, "R0": 1}}
_ALIASES = {"G0": "GI", "G1": "GK", "R0": "RI", "R1": "RK"}
_EFFECT_ALIASES = {"G1-G0": "GK-GI", "R1-R0": "RK-RI", "G1-R1": "GK-RK",
                   "G0-R0": "GI-RI", INTERACTION: prior.INTERACTION}
REACTIVE_FIELDS = ("own_reactive_rollouts", "own_reactive_used_rollouts")
ASSIGNMENT = ("own_assignment", "opp_assignment")


def _groups(rows):
    try:
        prior.need(isinstance(rows, (list, tuple)) and len(rows) == 128, "Require all 128 fresh games")
        groups, strata, seeds = defaultdict(list), defaultdict(list), set()
        for row in rows:
            prior.need(isinstance(row, dict) and row.get("arm") in ARMS, "Invalid reactive arm")
            prior._validate_row(dict(row, arm=_ALIASES[row["arm"]]))
            cap = row["external_evaluations"]
            prior.need(type(cap) is int and cap in (500, 2000), "Invalid external cap")
            prior.need(row["generations"] == 32 and type(row["replicate"]) is int
                       and row["replicate"] in (0, 1), "Require G32 and replicate 0/1")
            prior.need(row["stratum"] == f"{row['layout']}_{row['opponent']}_b{cap}", "Stratum identity drift")
            prior.need(row["response_mode"] == MODES[row["arm"]], "Response mode/arm mismatch")
            for field in REACTIVE_FIELDS:
                prior.need(type(row[field]) is int and row[field] >= 0, "Invalid reactive counter")
            nonclosure = row["costs"]["own_generations"] // 32
            prior.need(row["own_reactive_rollouts"] == nonclosure * 528, "Reactive schedule totals drift")
            prior.need(row["own_reactive_used_rollouts"] == (
                row["own_reactive_rollouts"] if row["response_mode"] == "mixed" else 0), "Reactive used totals drift")
            prior.need(row["costs"]["external_evaluated_states"] <=
                       cap * row["costs"]["external_search_count"], "Actual external cost cap drift")
            groups[row["pair_id"]].append(row)
        prior.need(len({r["id"] for r in rows}) == 128, "Duplicate game ID")
        prior.need(len(groups) == 16 and len({str(k) for k in groups}) == 16, "Require 16 unambiguous paired units")
        for identity in prior._ordered(groups):
            group = groups[identity]
            prior.need(len(group) == 8 and {(r["arm"], r["own_color"]) for r in group}
                       == set(product(ARMS, ("R", "G"))), "Missing or duplicate arm/color cells")
            metadata = {(r["stratum"], r["layout"], r["opponent"], r["external_evaluations"],
                         r["replicate"], r["seed"]) for r in group}
            prior.need(len(metadata) == 1, "Paired seed metadata mismatch")
            stratum, _, _, _, _, seed = next(iter(metadata))
            prior.need(seed not in seeds, "Seed reused across independent units")
            seeds.add(seed)
            strata[stratum].append(identity)
        prior.need(len(strata) == 8, "Require eight strata")
        seen = set()
        for ids in strata.values():
            heads = [groups[key][0] for key in ids]
            design = {(r["layout"], r["opponent"], r["external_evaluations"]) for r in heads}
            prior.need(len(ids) == 2 and {r["replicate"] for r in heads} == {0, 1}
                       and len(design) == 1 and not seen & design, "Stratum coverage mismatch")
            seen.update(design)
        prior.need(seen == set(product(("offset", "opposite"), ("alphabeta", "flatmc"), (500, 2000))),
                   "Factor coverage mismatch")
        return {k: groups[k] for k in prior._ordered(groups)}, {k: strata[k] for k in sorted(strata)}
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed normalized reactive-fitness record: " + str(exc)) from exc


def _panel(rows):
    panels = prior.panel([dict(r, arm=_ALIASES[r["arm"]]) for r in rows])
    result = {}
    for h, panel in panels.items():
        arms = {arm: panel["arms"][_ALIASES[arm]] for arm in ARMS}
        contrasts = {effect: panel["contrasts"][alias] for effect, alias in _EFFECT_ALIASES.items()}
        for arm, entry in arms.items():
            entry["rates"] = {metric: str(Fraction(entry["outcomes"][outcome], entry["games"]))
                              for metric, outcome in prior.OUTCOMES.items()}
            for metric in ASSIGNMENT:
                entry["means"][metric] = str(prior.average(prior.endpoint(r, int(h))[metric]
                                                         for r in rows if r["arm"] == arm))
        for effect, coefficients in EFFECTS.items():
            for metric in ASSIGNMENT:
                contrasts[effect][metric] = str(sum(weight * Fraction(arms[arm]["means"][metric])
                                                   for arm, weight in coefficients.items()))
        old_bounds = panel["eventual_win_bounds"]
        result[h] = {"arms": arms, "contrasts": contrasts, "eventual_win_bounds": {
            "arms": {arm: old_bounds["arms"][_ALIASES[arm]] for arm in ARMS},
            "contrasts": {effect: old_bounds["contrasts"][alias] for effect, alias in _EFFECT_ALIASES.items()},
            "meaning": old_bounds["meaning"]}}
    return result


def _cost(rows):
    result = prior.cost_summary(rows)
    for field in REACTIVE_FIELDS:
        total = sum(r[field] for r in rows)
        result[field] = total
        n = result["totals"]["own_search_count"]
        result[field + "_per_own_decision"] = str(Fraction(total, n)) if n else None
    return result


def _summary(rows):
    return {"games": len(rows), "overall": _panel(rows), "cost": _cost(rows),
            "cost_by_arm": {arm: _cost([r for r in rows if r["arm"] == arm]) for arm in ARMS}}


def _transitions(groups):
    pairs = {family: [] for family in ("G", "R")}
    for group in groups.values():
        cells = {(r["arm"], r["own_color"]): r for r in group}
        for family, color in product(pairs, ("R", "G")):
            pairs[family].append((cells[family + "0", color], cells[family + "1", color]))
    panels = {}
    for horizon in prior.HORIZONS:
        panels[str(horizon)] = {}
        for family, group in pairs.items():
            counts = Counter((prior.endpoint(a, horizon)["outcome"], prior.endpoint(b, horizon)["outcome"])
                             for a, b in group)
            panels[str(horizon)][family + "0->" + family + "1"] = {
                "matched_game_pairs": len(group),
                "counts": {a: {b: counts[a, b] for b in "WLU"} for a in "WLU"}}
    return {"orientation": "rows: shadow (0); columns: mixed (1)", "by_horizon": panels,
            "warning": "Same seed, color and external cap; budgets are not paired. These "
                       "are paired treatment outcomes, not temporal transitions or independent visits."}


def _confirmation_screen(arms):
    wins = {a: arms[a]["outcomes"]["W"] for a in ARMS}
    losses = {a: arms[a]["outcomes"]["L"] for a in ARMS}
    interaction = sum(c * Fraction(wins[a], arms[a]["games"]) for a, c in EFFECTS[INTERACTION].items())
    conditions = {
        "G1_normal_wins_at_least_G0_plus_2": wins["G1"] >= wins["G0"] + 2,
        "G1_normal_losses_no_more_than_G0": losses["G1"] <= losses["G0"],
        "positive_normal_win_interaction": interaction > 0,
    }
    return {
        "confirmation_screen": all(conditions.values()),
        "confirmation_screen_conditions": conditions,
        "confirmation_screen_observed": {"normal_wins": wins, "normal_losses": losses,
            "games_per_arm": {a: arms[a]["games"] for a in ARMS}, "normal_win_interaction": str(interaction)},
        "confirmation_screen_scope": "Prespecified engineering screen at 500 plies, 32 games per arm. "
            "True means eligible only for considering a fresh confirmation; not significance, "
            "power, promotion or automatic trial authorization. Failure ends tuning of this tested "
            "candidate: do not adjust response weights or append seeds to pass. All strata and "
            "costs remain visible; retain the current default. No automatic larger trial.",
        "automatic_confirmation_trial": False,
    }


def summarize(rows):
    groups, strata = _groups(rows)
    result = _summary(rows)
    units = {}
    for key, group in groups.items():
        units[str(key)] = {k: group[0][k] for k in
            ("stratum", "layout", "opponent", "external_evaluations", "generations", "replicate", "seed")}
        units[str(key)]["overall"] = _panel(group)
    estimates = {}
    for h, panel in result["overall"].items():
        estimates[h] = {}
        for effect, metrics in panel["contrasts"].items():
            estimates[h][effect] = {}
            for metric, value in metrics.items():
                estimate = prior.average(prior.average(units[str(key)]["overall"][h]["contrasts"][effect][metric]
                                                       for key in ids) for ids in strata.values())
                prior.need(estimate == Fraction(value), "Paired equal-stratum estimator mismatch")
                estimates[h][effect][metric] = str(estimate)
    result.update({"schema_version": 1, "scope": "128 fresh development games only; no old-game pooling",
        "arms": list(ARMS), "effects": list(EFFECTS), "generations": 32,
        "paired_seed_units": 16, "strata": 8, "seeds_per_stratum": 2, "cells_per_seed": 8,
        "games_per_arm": 32, "horizons": list(prior.HORIZONS), "paired_units": units,
        "paired_estimates": estimates, "transitions": _transitions(groups),
        "aggregation": "Average colors within seed, two seeds within stratum, then eight equal strata. "
                       "A stratum is layout/opponent/external cap; seeds differ across caps.",
        "confidence_intervals": None,
        "interpretation": {
            "automatic_model_promotion": False, "confirmatory": False, "power_calculated": False,
            "reinforcement_learning": False,
            "treatment": "0 ignores the scheduled reactive scores; 1 mixes them into fitness. "
                "Both execute 528 reactive rollouts and 2112 coevolution pairings per nonclosure root. "
                "Immediate closure executes neither. No final revalidation or archive intervention.",
            "work": "Both modes pay for shadow/mixed reactive work. Actual own/external evaluation "
                "counts and time are retained separately, including ignored rollouts. Same schedule "
                "does not imply equal actual cost, equal whole-game work or equal wall time.",
            "limits": "Only two seeds per stratum; zero wins or zero differences do not establish "
                "zero uncertainty, equivalence or power. U is unresolved, never a draw or half-win. "
                "Goal/assignment endpoints stop at termination or cap; goals may retreat and are "
                "not validated win surrogates. L->U is not L->W. Positive interaction alone can "
                "reflect harm to resampling; inspect both mixed-minus-shadow simple effects.",
            "validation_scope": "Normalized coverage/types/accounting only. Parent verifies "
                "fresh namespace, frozen provenance, native response-score inclusion and full replay.",
        }})
    for key in ("layout", "opponent", "external_evaluations", "own_color", "stratum"):
        result["by_" + key] = {str(value): _summary([r for r in rows if r[key] == value])
                              for value in prior._ordered({r[key]: None for r in rows})}
    result["by_arm"] = {arm: {"overall": {h: p["arms"][arm] for h, p in result["overall"].items()},
                                "cost": result["cost_by_arm"][arm]} for arm in ARMS}
    result.update(_confirmation_screen(result["overall"]["500"]["arms"]))
    return result
