"""Fixed fresh cohort; larger N, unchanged finite optimizer and native oracle."""
import hashlib
import itertools
from domain import (
    alphabet, make_bank, NESTED_INDICES,
    SPLITS, RADICES, ARMS, REPEATS, QUERY_BUDGET, STRATA, SEED_FIELDS)

NAMESPACE = 'finite-confirmation-20261116-v1'
REPLICATES = 16
N = 16 * REPLICATES
WORKERS = 6
PRIMARY = tuple(f'k{k}_training_regret_{a}_minus_g' for k in RADICES for a in ('r', 'm'))
FAMILY_ALPHA = .05


def seed(label):
    return int.from_bytes(hashlib.sha256(f'{NAMESPACE}|{label}'.encode('ascii')).digest()[:8], 'little')


def schedule():
    return [dict(id=(identity := f'fc26-{layout}-{focal}-p{ply}-ab{ab}-r{rep:02}'),
                 stage='census', layout=layout, focal=focal, sampling_ply=ply,
                 ab_color=ab, replicate=rep,
                 **{k: seed(k+'|'+identity) for k in SEED_FIELDS})
            for rep, layout, focal, ply, ab in itertools.product(range(REPLICATES),
                ('offset', 'opposite'), ('R', 'G'), (24, 48), ('R', 'G'))]


def optimizer_seeds(identity, radix, rep):
    return dict(initial=seed(f'initial|{identity}|{radix}|{rep}'),
                variation_gmc=seed(f'variation|{identity}|{radix}|{rep}'),
                variation_r=seed(f'variation-r|{identity}|{radix}|{rep}'))
