from itertools import product


def need(condition, message):
    if not condition:
        raise ValueError(message)


def nested_indices(k):
    need(k in (4, 8), 'Unsupported finite domain')
    return [((a * 8 + b) * 8 + c) * 8 + d
            for a, b, c, d in product(range(k), repeat=4)]


def endpoint(path):
    need(len(path) >= 2, 'Missing first endpoint')
    return path[0], path[-1]


def decomposition(values, heads, chosen):
    need(len(values) == len(heads) and 0 <= chosen < len(values), 'Invalid table index')
    low, high = min(values), max(values)
    q = max(v for v, a in zip(values, heads) if a == heads[chosen])
    span = high - low
    if span == 0:
        return dict(h=0., t=0., r=0.)
    return dict(h=(high - q) / span, t=(q - values[chosen]) / span,
                r=(high - values[chosen]) / span)
