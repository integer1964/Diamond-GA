"""Pure analysis of the prespecified 512-game reactive-fitness confirmation.

summarize(rows) accepts normalized, replay-validated records, not native JSONL.
validate_rows(rows) checks the full 8-stratum/64-seed/512-cell design and work
accounting without computing summaries. Both are read-only and perform no I/O.
Fresh seeds, archive identity and native protocol/config projection are checked
by the parent runner/validator, not inferred from normalized outcomes here.

All descriptive arithmetic remains exact Fraction strings. Only two normal-win
contrasts at 500 plies receive approximate stratified paired-seed t intervals.
The old development cohort is neither loaded nor pooled with this cohort.
"""
from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import isfinite, sqrt

import reactive_fitness_metrics as previous

prior = previous.prior
ARMS = previous.ARMS
MODES = previous.MODES
EFFECTS = previous.EFFECTS
INTERACTION = previous.INTERACTION
PRIMARY_EFFECTS = ("G1-G0", INTERACTION)
PRIMARY_HORIZON = "500"
PRACTICAL_THRESHOLD = Fraction(1, 20)
STRATA = tuple(product(("offset", "opposite"), ("alphabeta", "flatmc"), (500, 2000)))


def _groups(rows):
    try:
        prior.need(isinstance(rows, (list, tuple)) and len(rows) == 512,
                   "Require all 512 confirmation games")
        groups, strata, seeds = defaultdict(list), defaultdict(list), set()
        for row in rows:
            prior.need(isinstance(row, dict) and row.get("arm") in ARMS,
                       "Invalid reactive arm")
            prior.need(type(row["replicate"]) is int and 0 <= row["replicate"] < 8,
                       "Require replicate 0..7")
            # The legacy schema allows only 0..3. Validate the actual replicate
            # above and its complete coverage below; project only this field.
            prior._validate_row(dict(row, arm=previous._ALIASES[row["arm"]], replicate=0))
            prior.need(row["generations"] == 32, "Require G32")
            cap = row["external_evaluations"]
            prior.need(type(cap) is int and cap in (500, 2000), "Invalid external cap")
            prior.need(row["stratum"] == f"{row['layout']}_{row['opponent']}_b{cap}",
                       "Stratum identity drift")
            prior.need(row["response_mode"] == MODES[row["arm"]], "Response mode/arm mismatch")
            for field in previous.REACTIVE_FIELDS:
                prior.need(type(row[field]) is int and row[field] >= 0,
                           "Invalid reactive counter")
            nonclosure = row["costs"]["own_generations"] // 32
            prior.need(row["own_reactive_rollouts"] == 528 * nonclosure,
                       "Reactive schedule totals drift")
            used = row["own_reactive_rollouts"] if row["response_mode"] == "mixed" else 0
            prior.need(row["own_reactive_used_rollouts"] == used, "Reactive used totals drift")
            prior.need(row["costs"]["external_evaluated_states"] <=
                       cap * row["costs"]["external_search_count"], "Actual external cost cap drift")
            groups[row["pair_id"]].append(row)
        prior.need(len({r["id"] for r in rows}) == 512, "Duplicate game ID")
        prior.need(len(groups) == 64 and len({str(k) for k in groups}) == 64,
                   "Require 64 unambiguous paired units")
        cells = set(product(ARMS, ("R", "G")))
        for identity in prior._ordered(groups):
            group = groups[identity]
            prior.need(len(group) == 8 and {(r["arm"], r["own_color"]) for r in group} == cells,
                       "Missing or duplicate arm/color cells")
            metadata = {(r["stratum"], r["layout"], r["opponent"], r["external_evaluations"],
                         r["replicate"], r["seed"]) for r in group}
            prior.need(len(metadata) == 1, "Paired seed metadata mismatch")
            stratum, _, _, _, _, seed = next(iter(metadata))
            prior.need(seed not in seeds, "Seed reused across independent units")
            seeds.add(seed)
            strata[stratum].append(identity)
        prior.need(len(strata) == 8, "Require eight strata")
        seen = set()
        for identities in strata.values():
            heads = [groups[key][0] for key in identities]
            design = {(r["layout"], r["opponent"], r["external_evaluations"]) for r in heads}
            prior.need(len(identities) == 8 and {r["replicate"] for r in heads} == set(range(8))
                       and len(design) == 1 and not seen & design, "Stratum coverage mismatch")
            seen.update(design)
        prior.need(seen == set(STRATA), "Factor coverage mismatch")
        return ({k: sorted(groups[k], key=lambda r: (r["arm"], r["own_color"]))
                 for k in prior._ordered(groups)},
                {k: sorted(strata[k], key=lambda identity: groups[identity][0]["replicate"])
                 for k in sorted(strata)})
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed normalized reactive-confirmation record: " + str(exc)) from exc


def validate_rows(rows):
    """Raise ValueError on incomplete/malformed normalized data; return None."""
    _groups(rows)


def _interval(stratum_values):
    """Eight groups of eight color-averaged paired-seed win contrasts."""
    prior.need(len(stratum_values) == 8, "Inference requires eight strata")
    details = {}
    for name in sorted(stratum_values):
        values = [Fraction(value) for value in stratum_values[name]]
        prior.need(len(values) == 8, "Inference requires eight seed units per stratum")
        n = len(values)
        mean = sum(values, Fraction()) / n
        variance = sum(((value - mean) ** 2 for value in values), Fraction()) / (n - 1)
        details[name] = {"n": n, "d_hj": [str(value) for value in values],
                         "mean": str(mean), "sample_variance": str(variance),
                         "v_h": str(variance / n)}
    estimate = sum((Fraction(d["mean"]) for d in details.values()), Fraction()) / 8
    variances = [Fraction(d["v_h"]) for d in details.values()]
    sum_v = sum(variances, Fraction())
    se2 = sum_v / 64
    differences = [Fraction(value) for d in details.values() for value in d["d_hj"]]
    result = {
        "endpoint": "normal_win_incidence", "horizon": 500,
        "estimate": str(estimate), "estimate_float": float(estimate),
        "strata": details, "standard_error_squared": str(se2),
        "standard_error": sqrt(float(se2)), "degrees_of_freedom": None,
        "degrees_of_freedom_exact": None, "critical_value": None,
        "confidence_level": 0.975, "quantile_probability": 0.9875,
        "seed_effect_signs": {"positive": sum(value > 0 for value in differences),
                              "negative": sum(value < 0 for value in differences),
                              "zero": sum(value == 0 for value in differences)},
        "nonzero_variance_strata": sum(v > 0 for v in variances),
        "zero_variance_strata": sum(v == 0 for v in variances),
        "ci": None, "status": "not_estimable", "lower_positive": False,
        "reason": "All within-stratum paired-seed sample variances are zero; "
                  "the requested t interval is not estimable, not a zero-width interval.",
    }
    if not sum_v:
        return result
    from scipy.stats import t

    df = sum_v ** 2 / sum((v ** 2 / 7 for v in variances), Fraction())
    prior.need(7 <= df <= 56, "Satterthwaite df outside the eight-by-eight design")
    critical = float(t.ppf(0.9875, float(df)))
    prior.need(isfinite(critical) and critical > 0, "Invalid t critical value")
    half_width = critical * result["standard_error"]
    ci = [float(estimate) - half_width, float(estimate) + half_width]
    result.update({"degrees_of_freedom": float(df), "degrees_of_freedom_exact": str(df),
                   "critical_value": critical, "ci": ci, "status": "estimable",
                   "lower_positive": ci[0] > 0, "reason": None})
    return result


def _decision_flags(inference, arms):
    estimates = {name: Fraction(inference[name]["estimate"]) for name in PRIMARY_EFFECTS}
    thresholds = {name: value >= PRACTICAL_THRESHOLD for name, value in estimates.items()}
    losses = {arm: arms[arm]["outcomes"]["L"] for arm in ARMS}
    loss_flag = losses["G1"] <= losses["G0"]
    return {
        "replication_positive": all(inference[name]["status"] == "estimable"
                                    and inference[name]["ci"] is not None
                                    and inference[name]["ci"][0] > 0 for name in PRIMARY_EFFECTS),
        "practical_flags": {
            "threshold": str(PRACTICAL_THRESHOLD), "estimate_at_least_threshold": thresholds,
            "smallest_passing_positive_estimate": "7/128",
            "G1_normal_losses_no_more_than_G0": loss_flag, "normal_losses": losses,
            "all_met": all(thresholds.values()) and loss_flag,
            "meaning": "Point-estimate checks only: both primary win effects at least 0.05 "
                       "and G1 normal losses no greater than G0 (128 games per arm). "
                       "Exact fractions are compared: the smallest attainable passing positive "
                       "estimate is 7/128, not the rounded percentage of a smaller difference. "
                       "The loss comparison is not a noninferiority test or proof. "
                       "These flags do not authorize automatic model promotion.",
        },
        "automatic_model_promotion": False,
    }


def summarize(rows):
    """Return JSON-safe descriptives and the two prespecified primary intervals.

    Descriptive panels retain the previous module's shape and exact strings.
    primary_inference.effects[effect] adds exact estimate/variance strings,
    floating SE/df/critical_value, ci=[lower, upper] or None, and status.
    Source provenance and all native replay validation belong to the caller.
    """
    groups, strata = _groups(rows)
    result = previous._summary(rows)
    units = {}
    for key, group in groups.items():
        units[str(key)] = {k: group[0][k] for k in
            ("stratum", "layout", "opponent", "external_evaluations", "generations", "replicate", "seed")}
        units[str(key)]["overall"] = previous._panel(group)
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
    inference = {}
    for effect in PRIMARY_EFFECTS:
        values = {stratum: [units[str(key)]["overall"][PRIMARY_HORIZON]["contrasts"][effect]["win"]
                            for key in ids] for stratum, ids in strata.items()}
        entry = _interval(values)
        for stratum, ids in strata.items():
            entry["strata"][stratum]["paired_unit_ids"] = [str(key) for key in ids]
        prior.need(entry["estimate"] == estimates[PRIMARY_HORIZON][effect]["win"],
                   "Primary/descriptive estimator mismatch")
        inference[effect] = entry
    result.update({
        "schema_version": 1, "scope": "512 fresh confirmation games only; no development-game pooling",
        "arms": list(ARMS), "effects": list(EFFECTS), "generations": 32,
        "paired_seed_units": 64, "strata": 8, "seeds_per_stratum": 8, "cells_per_seed": 8,
        "games_per_arm": 128, "horizons": list(prior.HORIZONS), "paired_units": units,
        "paired_estimates": estimates, "transitions": previous._transitions(groups),
        "aggregation": "Average the two colors within each seed/arm, form paired contrasts, "
                       "average eight seeds within stratum, then average eight equal strata. "
                       "Seeds differ across external caps; games are not 512 independent Bernoulli units.",
        "primary_inference": {
            "effects": inference, "horizon": 500, "endpoint": "normal_win_incidence",
            "method": "Approximate stratified paired-seed t intervals with Welch-Satterthwaite df",
            "approximate": True, "family_alpha": 0.05, "comparisons": 2,
            "individual_confidence_level": 0.975, "quantile_probability": 0.9875,
            "multiplicity": "Two-sided Bonferroni intervals for the two prespecified primary effects only",
            "independent_seed_units": 64, "stratum_weights": "1/8", "ci_clipped": False,
            "win_indicator": "1 for W, 0 for L or U; U remains unresolved and is not relabeled a loss",
            "formulas": {"v_h": "s_h^2/n_h", "SE_squared": "sum(v_h)/64",
                         "df": "sum(v_h)^2 / sum(v_h^2/(n_h-1))",
                         "ci": "estimate +/- t.ppf(0.9875, df) * SE"},
            "assumptions": "Independent seeds within/across the eight fixed strata. Colors and "
                           "all four treatment arms stay paired within seed. Only eight paired units "
                           "per stratum; discrete sparse-win contrasts make t coverage approximate, "
                           "not an exact finite-sample guarantee. Constant observed differences do "
                           "not establish zero uncertainty. No inference to untested game domains.",
        },
        "secondary_inference": None,
        "interpretation": {
            "automatic_model_promotion": False, "reinforcement_learning": False,
            "power_calculated": False,
            "treatment": "0 ignores the scheduled reactive scores; 1 mixes them into fitness. "
                         "Both pay for 528 reactive rollouts and 2112 coevolution pairings per "
                         "nonclosure G32 root. Immediate closure executes neither.",
            "work": "Actual own/external evaluation counts and time remain separate, including "
                    "ignored reactive work. Equal schedules do not imply equal actual costs. "
                    "Summed native decision times are not runner wall time.",
            "secondary": "All other effects, horizons, subgroups, transitions and progress endpoints "
                         "are descriptive only, with no significance claims or confidence intervals. "
                         "Eventual-win bounds are logical W..W+U bounds, not confidence intervals.",
            "limits": "U is unresolved, not a draw or half-win. Goal counts may retreat and are "
                      "not validated win surrogates. A positive interaction alone may reflect "
                      "harm to resampling, so replication_positive also requires a positive G1-G0 "
                      "lower bound. Positive G1-G0 and interaction do not establish G1>R1. "
                      "This is not automatic promotion, a noninferiority finding or a joint-power claim.",
            "validation_scope": "Normalized coverage/types/accounting only. The parent must bind "
                                "the new frozen 512-job plan, fresh independent seeds and all source "
                                "receipts, validate native protocol/config and legal replay, and "
                                "exclude development rows. No outcome-dependent filtering here.",
        },
    })
    for key in ("layout", "opponent", "external_evaluations", "own_color", "stratum"):
        result["by_" + key] = {str(value): previous._summary([r for r in rows if r[key] == value])
                              for value in prior._ordered({r[key]: None for r in rows})}
    result["by_arm"] = {arm: {"overall": {h: p["arms"][arm] for h, p in result["overall"].items()},
                                "cost": result["cost_by_arm"][arm]} for arm in ARMS}
    result.update(_decision_flags(inference, result["overall"][PRIMARY_HORIZON]["arms"]))
    return result
