import numpy as np


def need(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(records):
    need(len(records)==64,'Incomplete sources')
    groups={}
    for r in records:
        key=tuple(r[k] for k in ('layout','focal','sampling_ply','ab_color'))
        groups.setdefault(key,[]).append(r)
    need(len(groups)==16 and all(len(g)==4 for g in groups.values()),'Unbalanced sources')
    values=np.array([[[r['gi32'],r['opponent_means']['alphabeta']['32'],r['opponent_means']['flatmc']['32']]
        for r in sorted(groups[k],key=lambda r:r['replicate'])] for k in sorted(groups)])
    rng=np.random.default_rng(2026102917);draw=rng.integers(0,4,size=(20000,16,4))
    boot=values[np.arange(16)[None,:,None],draw].mean(axis=(1,2))
    means=values.mean(axis=(0,1));ci=np.quantile(boot,[.025,.975],axis=0)
    contrasts={k:{'mean':float(means[j]),'ci95':ci[:,j].tolist()} for j,k in enumerate(('primary','alphabeta','flatmc'))}
    return {**contrasts,'gate':bool(means[0]>=.05 and ci[0,0]>0),
        'gate_scope':'Pooled fixed-panel progress only; individual opponent intervals are descriptive',
        'source_denominator':64,'same_roots_as_legality_memory':True,'new_sources':0,'new_full_games':0,
        'independent_units':'Source roots, not slots/branches/opponents','training':False,'promotion':False,
        'replayed_moves':sum(r['replayed_moves'] for r in records),
        'opponent_evaluations':sum(r['opponent_evaluations'] for r in records)}
