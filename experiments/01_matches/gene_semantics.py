from collections import Counter
import statistics


PRIOR = tuple(p/8 for _ in range(8) for p in (.75, .125, .125))
UNIFORM = (1/24,)*24


def valid(snapshot):
    legal = set(snapshot['legal'])
    if len(legal) != len(snapshot['legal']):
        raise ValueError('Duplicate action IDs')
    for key in ('ranked', 'decoded'):
        if len(snapshot[key]) != (24 if legal else 0) or not set(snapshot[key]) <= legal:
            raise ValueError('Invalid decoding')
    win = snapshot['immediate_win']
    if win is not None and (win not in legal or snapshot['decoded'] != [win]*24):
        raise ValueError('Invalid winning override')
    if win is None and snapshot['ranked'] != snapshot['decoded']:
        raise ValueError('Unexpected decoder override')


def action_mass(actions, weights):
    mass = Counter()
    for action, weight in zip(actions, weights):
        mass[action] += weight
    return mass


def measure(before, after):
    valid(before)
    valid(after)
    if not before['legal'] or not after['legal']:
        return None
    a, b, legal = before['decoded'], after['decoded'], set(after['legal'])
    categories = ['same' if x == y else 'illegal' if x not in legal else 'legal_changed'
                  for x, y in zip(a, b)]
    metrics = {}
    for label, weights in (('uniform', UNIFORM), ('prior', PRIOR)):
        metrics.update({label+'_'+category: sum(p for p, c in zip(weights, categories) if c == category)
                        for category in ('same', 'illegal', 'legal_changed')})
        mass = action_mass(b, weights)
        identical = sum(p*p for p in weights)
        neutral = sum(p*p for p in mass.values())
        metrics[label+'_same_action'] = neutral
        metrics[label+'_same_allele'] = identical
        metrics[label+'_distinct_allele_alias'] = max(0., neutral-identical)
    alias_before, split = 0., 0.
    for i in range(24):
        for j in range(24):
            if i != j and a[i] == a[j]:
                mass = PRIOR[i]*PRIOR[j]
                alias_before += mass
                split += mass*(b[i] != b[j])
    metrics.update(distinct_actions=len(set(b)), legal_actions=len(legal),
        action_coverage=len(set(b))/len(legal),
        two_state_signatures=len(set(zip(a, b))),
        prior_alias_before=alias_before, prior_alias_split_mass=split,
        prior_alias_split_fraction=split/alias_before if alias_before else None)
    return metrics


def group(rows, core=False, phase=None):
    per_game, records = [], []
    for row in rows:
        selected = [r for r in row['replies'] if r['metrics'] is not None
            and (not core or r['core']) and (phase is None or r['after']['phase'] == phase)]
        records.extend(selected)
        if not selected:
            continue
        keys = selected[0]['metrics']
        means = {}
        counts = {}
        for key in keys:
            values = [r['metrics'][key] for r in selected if r['metrics'][key] is not None]
            means[key] = statistics.mean(values) if values else None
            counts[key] = len(values)
        per_game.append(dict(id=row['id'], seed=row['seed'], observations=len(selected),
                             means=means, metric_observations=counts))
    means, games_per_metric = {}, {}
    for key in per_game[0]['means'] if per_game else ():
        values = [r['means'][key] for r in per_game if r['means'][key] is not None]
        means[key] = statistics.mean(values) if values else None
        games_per_metric[key] = len(values)
    signatures = len({tuple(r['after']['decoded'][g] for r in records) for g in range(24)}) if records else 0
    return dict(games=len(rows), contributing_games=len(per_game), observations=len(records),
        game_means=means, games_per_metric=games_per_metric,
        distinct_allele_signatures_across_states=signatures, per_game=per_game)


def summarize(rows):
    groups = {}
    for arm in ('G0', 'R0'):
        selected = [r for r in rows if r['arm'] == arm]
        groups[arm] = dict(all=group(selected), core=group(selected, core=True),
            phases={p: group(selected, core=True, phase=p)
                    for p in sorted({r['after']['phase'] for row in selected for r in row['replies']})},
            terminal_replies_excluded=sum(r['terminal_replies_excluded'] for r in selected),
            empty_queries_excluded=sum(r['empty_queries_excluded'] for r in selected),
            override_replies=sum(not r['core'] and r['metrics'] is not None
                                 for row in selected for r in row['replies']))
    return dict(groups=groups, scope='Descriptive current-decoder diagnostic on known-outcome games; no causal or strength inference')
