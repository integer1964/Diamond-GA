"""Prospectively fixed, fresh-source finite robustness study."""
import hashlib
import itertools

NAME = 'robustness-extension-20261117-v1'
N = 64
REPLICATES = 4
REPEATS = 32
WORKERS = 4
BUDGET = 68
OPPONENT_BUDGET = 256
FAMILIES = ('ab', 'flatmc')
OBJECTIVES = ('fast', 'goals', 'assignment')
ARMS = ('g', 'r', 'm', 'local')
STRATA = ('layout', 'focal', 'sampling_ply', 'ab_color')
PRIMARY = tuple(f'{f}/{o}/r_minus_g' for f in FAMILIES for o in OBJECTIVES)


def seed(label):
    return int.from_bytes(hashlib.sha256(f'{NAME}|{label}'.encode('ascii')).digest()[:8], 'little')


def schedule():
    return [dict(id=(identity := f'rx17-{layout}-{focal}-p{ply}-ab{ab}-r{rep}'),
                 layout=layout, focal=focal, sampling_ply=ply, ab_color=ab, replicate=rep,
                 **{r+'_seed': seed(r+'|'+identity) for r in ('source', 'play', 'planner')})
            for rep, layout, focal, ply, ab in itertools.product(
                range(REPLICATES), ('offset', 'opposite'), ('R', 'G'), (24, 48), ('R', 'G'))]


def alphabet(identity):
    rows = [[seed(f'allele|{identity}|{j}|{a}') for a in range(8)] for j in range(4)]
    if any(len(set(row)) != 8 for row in rows):
        raise ValueError('Duplicate allele; no redraw')
    return rows


def search_seeds(identity, repeat):
    return {r: seed(f'{r}|{identity}|{repeat}') for r in ('initial', 'variation_gmc', 'variation_r')}
