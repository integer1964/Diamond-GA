"""Fresh nested4/8 domains; unchanged priors and source stratum distribution."""
import hashlib
import itertools
from base_alphabet import alphabet as old_alphabet, make_bank


NAMESPACE = 'finite-domain-scale-20261104-v1'
SPLITS = ('selection', 'assessment')
ARMS = ('g', 'r', 'm', 'c')
RADICES = (4, 8)
REPEATS = 32
QUERY_BUDGET = 68
STRATA = ('layout', 'focal', 'sampling_ply', 'ab_color')
SEED_FIELDS = ('source_seed', 'play_seed', 'planner_seed', 'intervention_seed', 'probe_seed')


def seed(label):
    return int.from_bytes(hashlib.sha256(f'{NAMESPACE}|{label}'.encode('ascii')).digest()[:8], 'little')


def alphabet(identity):
    base = old_alphabet(identity)
    result = [row+[seed(f'extra-allele|{identity}|{j}|{a}') for a in range(4, 8)]
              for j, row in enumerate(base)]
    if any(len(set(row)) != 8 for row in result):
        raise ValueError('Duplicate numeric allele; stop without redraw')
    return result


def digits(value, radix):
    return [(value//radix**(3-j)) % radix for j in range(4)]


def index(word, radix):
    return sum(v*radix**(3-j) for j, v in enumerate(word))


NESTED_INDICES = tuple(index(digits(i, 4), 8) for i in range(256))
