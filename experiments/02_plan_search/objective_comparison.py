"""Source-paired inference; no tests on correlated trajectory/search repeats."""
from collections import defaultdict
from fractions import Fraction
from math import fsum, isclose, sqrt
from statistics import fmean, variance

from scipy.stats import t
import domain as finite_design
from optimizer import initial, search
from local_search import simple_search
from objective_design import (N, REPLICATES, REPEATS, FAMILIES, OBJECTIVES, ARMS,
                     STRATA, PRIMARY, BUDGET, schedule, search_seeds)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def interval(groups, family_size=6):
    need(len(groups) == 16 and all(len(g) == REPLICATES for g in groups), 'Wrong strata')
    mean = fmean(fmean(g) for g in groups)
    components = [variance(g) / (len(g) * 16**2) for g in groups]
    total = fsum(components)
    if total <= 0:
        return dict(mean=mean, se=0., df=None, ci=None, ci95=None, confirmed=False)
    df = total**2 / fsum(c*c/(len(g)-1) for c, g in zip(components, groups))
    se = sqrt(total)
    width = float(t.ppf(1-.05/(2*family_size), df))*se
    width95 = float(t.ppf(.975, df))*se
    return dict(mean=mean, se=se, df=df, ci=[mean-width, mean+width],
                ci95=[mean-width95, mean+width95], confirmed=mean-width > 0,
                confidence=1-.05/family_size)


def metrics(table, selected, heads):
    low, high = min(table), max(table)
    head = heads[selected]
    q = max(v for v, a in zip(table, heads) if a == head)
    span = high-low
    regret = 0. if not span else (high-table[selected])/span
    h = 0. if not span else (high-q)/span
    tail = 0. if not span else (q-table[selected])/span
    need(isclose(regret, h+tail, abs_tol=1e-12), 'Regret decomposition')
    return dict(regret=regret, h=h, tail=tail, selected_value=table[selected],
                optimum_hit=float(table[selected] == high))


def benchmark(record):
    radix, tables, heads = record['radix'], record['tables'], record['heads']
    need(radix in (4, 8) and len(heads) == radix**4, 'Incomplete heads')
    runs = []
    for repeat in range(REPEATS):
        seeds = search_seeds(record['id'], repeat)
        population = initial(seeds['initial'], radix)
        for family in FAMILIES:
            other = FAMILIES[1-FAMILIES.index(family)]
            for objective in OBJECTIVES:
                table = tables[family][objective]
                need(len(table) == radix**4, 'Incomplete table')
                for arm in ARMS:
                    rng_seed = seeds['variation_gmc' if arm in ('g', 'm') else 'variation_r']
                    if arm == 'local':
                        output = simple_search(table.__getitem__, population, rng_seed,
                                               'local', radix, finite_design)
                    else:
                        output = search(table.__getitem__, population, rng_seed, arm, radix)
                    need(len(output['queries']) == BUDGET and output['queries'][:16] == population,
                         'Request or initialization drift')
                    chosen = output['selected']
                    need(chosen == max(output['queries'], key=table.__getitem__), 'Best/tie drift')
                    own_metrics = metrics(table, chosen, heads)
                    own_metrics.update(endpoint_goals=tables[family]['goals'][chosen],
                                       endpoint_assignment_distance=-tables[family]['assignment'][chosen],
                                       transfer_goals=tables[other]['goals'][chosen],
                                       transfer_assignment_distance=-tables[other]['assignment'][chosen])
                    runs.append(dict(repeat=repeat, family=family, objective=objective, arm=arm,
                                     **output, metrics=own_metrics,
                                     transfer=metrics(tables[other][objective], chosen, heads)))
    means, effects, properties = {}, {}, {}
    for family in FAMILIES:
        for objective in OBJECTIVES:
            key = f'{family}/{objective}'
            table = tables[family][objective]
            properties[key] = dict(minimum=min(table), maximum=max(table),
                                   flat=min(table) == max(table), distinct_scores=len(set(table)))
            means[key] = {}
            subset = [r for r in runs if r['family'] == family and r['objective'] == objective]
            for arm in ARMS:
                items = [r for r in subset if r['arm'] == arm]
                means[key][arm] = {k: fmean(r['metrics'][k] for r in items) for k in items[0]['metrics']}
                means[key][arm].update(transfer_regret=fmean(r['transfer']['regret'] for r in items),
                                       transfer_value=fmean(r['transfer']['selected_value'] for r in items),
                                       unique_requests=fmean(r['unique_queries'] for r in items))
            for arm in ('r', 'm', 'local'):
                # Check exact binary-float score contrast, not just subtracted rounded regrets.
                gs = [r for r in subset if r['arm'] == 'g']
                others = [r for r in subset if r['arm'] == arm]
                span = Fraction(max(table))-Fraction(min(table))
                exact = fsum(float((Fraction(g['score'])-Fraction(a['score']))/span) if span else 0.
                             for g, a in zip(gs, others))/REPEATS
                diff = means[key][arm]['regret']-means[key]['g']['regret']
                need(isclose(diff, exact, abs_tol=1e-12), 'Independent paired contrast failed')
                effects[f'{key}/{arm}_minus_g'] = exact
    raw_effects = {f'{key}/{metric}/g_minus_r': arms['g'][metric]-arms['r'][metric]
                   for key, arms in means.items()
                   for metric in ('endpoint_goals', 'endpoint_assignment_distance', 'transfer_goals')}
    return dict(id=record['id'], radix=radix, means=means, effects=effects, raw_effects=raw_effects, properties=properties,
                head_count=len(set(heads)), legal_heads=record['legal_heads'],
                coverage=len(set(heads))/record['legal_heads'], runs=runs)


def summarize(rows):
    specs = {s['id']: s for s in schedule()}
    need(len(rows) == N and {r['id'] for r in rows} == set(specs), 'Incomplete cohort')
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(specs[row['id']][key] for key in STRATA)].append(row)
    need(len(groups) == 16 and all(len(g) == REPLICATES for g in groups.values()), 'Unbalanced cohort')
    effects = {}
    for key in rows[0]['effects']:
        result = interval([[r['effects'][key] for r in g] for g in groups.values()],
                          6 if key in PRIMARY else 1)
        result['primary'] = key in PRIMARY
        result['descriptive_only'] = key not in PRIMARY
        if key not in PRIMARY:
            result['confirmed'] = None
        result['directions'] = {label: sum(test(r['effects'][key]) for r in rows)
                                for label, test in [('positive', lambda x: x > 1e-12),
                                                    ('zero', lambda x: abs(x) <= 1e-12),
                                                    ('negative', lambda x: x < -1e-12)]}
        effects[key] = result
    means = {key: {arm: {m: fmean(r['means'][key][arm][m] for r in rows)
                         for m in rows[0]['means'][key][arm]} for arm in ARMS}
             for key in rows[0]['means']}
    flat = {key: sum(r['properties'][key]['flat'] for r in rows) for key in means}
    raw_effects = {key: dict(interval([[r['raw_effects'][key] for r in g] for g in groups.values()], 1),
                            confirmed=None, descriptive_only=True)
                   for key in rows[0]['raw_effects']}
    return dict(independent_units=N, radix=rows[0]['radix'], repeats=REPEATS, raw_effects=raw_effects,
                primary=list(PRIMARY), primary_family_confidence=.95, effects=effects, means=means,
                joint_confirmed=all(effects[key]['confirmed'] for key in PRIMARY),
                flat_sources=flat, mean_head_coverage=fmean(r['coverage'] for r in rows),
                historical_data_pooled=False, full_game_strength=False, equal_cpu_time=False,
                unseen_algorithm_families=False, source_rows=rows)
