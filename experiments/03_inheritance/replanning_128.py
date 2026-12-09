"""Whole-source paired inference for the prespecified online ablation."""
from collections import Counter
import numpy as np


def need(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(records):
    need(len(records) == 64, 'Expected all64 scheduled source blocks')
    need(len({r['id'] for r in records}) == 64, 'Duplicate source ID')
    need(len({r['source_seed'] for r in records}) == 64, 'Duplicate source seed')
    groups = {}
    for row in records:
        need(row['status'] in ('complete', 'source_unavailable'), 'Technical failure is not an outcome')
        need(row['gi128'] == (row['effects']['alphabeta']['128'] + row['effects']['flatmc']['128']) / 2,
             'Source weighting mismatch')
        key = tuple(row[k] for k in ('layout', 'focal', 'sampling_ply', 'ab_color'))
        groups.setdefault(key, []).append(row)
    need(len(groups) == 16 and all(len(g) == 4 for g in groups.values()), 'Unbalanced strata')
    need(all({r['replicate'] for r in g} == set(range(4)) for g in groups.values()), 'Replicate mismatch')
    values = np.array([[[r['gi128'], r['effects']['alphabeta']['128'],
                        r['effects']['flatmc']['128']]
                       for r in sorted(groups[k], key=lambda r: r['replicate'])]
                      for k in sorted(groups)])
    need(np.isfinite(values).all() and (np.abs(values) <= 10).all(), 'Invalid differences')
    rng = np.random.default_rng(2026103019)
    draws = rng.integers(0, 4, size=(20000, 16, 4))
    bootstrap = values[np.arange(16)[None, :, None], draws].mean(axis=(1, 2))
    centers = values.mean(axis=(0, 1))
    limits = np.quantile(bootstrap, [.025, .975], axis=0)
    effects = {key: {'mean': float(centers[j]), 'ci95': limits[:, j].tolist()}
               for j, key in enumerate(('primary', 'alphabeta', 'flatmc'))}
    available = [r for r in records if r['status'] == 'complete']
    reset = sum(r['reset_tail_loci'] for r in records)
    wl = {o: {a: dict(Counter(r['outcomes'][o][a] for r in available)) for a in ('g', 'i')}
          for o in ('alphabeta', 'flatmc')}
    changes = sum(r['first_move_changes'] for r in records)
    costs = {a: sum(r['focal_evaluations'][a] for r in records) for a in ('g', 'i')}
    intervals = {}
    for h in ('8', '16', '32', '64', '128'):
        intervals[h] = {o: sum(r['effects'][o][h] for r in records) / 64
                        for o in ('alphabeta', 'flatmc')}
    gate = bool(centers[0] >= .05 and limits[0, 0] > 0 and len(available) >= 48 and reset > 0)
    return {**effects, 'gate': gate, 'scheduled_sources': 64, 'available_sources': len(available),
            'independent_units': 'Scheduled source seed blocks, not individual trajectories',
            'unavailable_zero_differences': 64 - len(available),
            'unique_available_roots': len({(r['layout'], r['root_state']) for r in available}),
            'primary_metric': 'Own goal pieces after128 additional plies or earlier terminal state',
            'w_l_u_descriptive': wl, 'source_first_decision_changes': changes,
            'source_first_decision_comparisons': 2 * len(available),
            'focal_evaluations': costs, 'reset_tail_loci': reset,
            'horizon_effects_descriptive': intervals, 'training': False, 'promotion': False}
