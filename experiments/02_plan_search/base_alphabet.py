import hashlib
import itertools
import math
import random


NAMESPACE = 'finite-landscape-20261104-v1'
SPLITS = ('selection', 'assessment')


def seed(label):
    return int.from_bytes(hashlib.sha256(f'{NAMESPACE}|{label}'.encode('ascii')).digest()[:8], 'little')


def alphabet(identity):
    rows = [[seed(f'allele|{identity}|{locus}|{a}') for a in range(4)] for locus in range(4)]
    if not all(len(set(r)) == 4 for r in rows):
        raise ValueError('Duplicate alphabet values; no silent replacement')
    return rows


def alphabet_tsv(rows):
    return ''.join('\t'.join(map(str, (j, *row)))+'\n' for j, row in enumerate(rows)).encode('ascii')


def make_bank(priors, identity):
    if set(priors) != {'default', 'multiteacher'}:
        raise ValueError('Unexpected frozen priors')
    rows = []
    for split, family, replica in itertools.product(SPLITS, ('default', 'multiteacher'), range(4)):
        weights = priors[family]
        if len(weights) != 36 or not all(math.isfinite(w) for w in weights):
            raise ValueError('Bad prior')
        rng = random.Random(seed(f'policy|{identity}|{split}|{family}|{replica}'))
        values = [max(-200., min(200., w+.35*max(1., abs(w))*rng.gauss(0, 1))) for w in weights]
        rows.append(dict(id=f'{split}-{family}-{replica}', split=split, family=family, weights=values))
    return rows
