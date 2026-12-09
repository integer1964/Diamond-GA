from collections import Counter, defaultdict
import hashlib
import itertools
import math
import statistics
from scipy.stats import t


def need(condition, message):
    if not condition:
        raise ValueError(message)


def interval(groups):
    """Approximate stratified mean interval with unbiased within-stratum variance."""
    h = len(groups)
    need(h > 0 and all(len(g) >= 2 for g in groups), 'Insufficient replicate strata')
    mean = statistics.mean(statistics.mean(g) for g in groups)
    variances = [statistics.variance(g) / (len(g) * h * h) for g in groups]
    variance = sum(variances)
    if not variance:
        return dict(mean=mean, ci95_approx=None, standard_error=0., df=None)
    df = variance ** 2 / sum(v * v / (len(g) - 1) for v, g in zip(variances, groups))
    se = math.sqrt(variance)
    width = float(t.ppf(.975, df)) * se
    return dict(mean=mean, ci95_approx=[mean - width, mean + width], standard_error=se, df=df)


ARMS=('none','tail')
STRATA=('layout','focal','sampling_ply','ab_color')


def schedule():
    rows=[]
    for layout,focal,ply,ab,rep in itertools.product(('offset','opposite'),('R','G'),(24,48),('R','G'),range(4)):
        identity=f'tail-confirm-{layout}-{focal}-p{ply}-ab{ab}-r{rep}'
        row=dict(id=identity,layout=layout,focal=focal,sampling_ply=ply,ab_color=ab,replicate=rep,
                 reply_mode=(int(layout=='opposite')+int(focal=='G')+int(ply==48)+int(ab=='G'))%2)
        for role in ('source','play','planner'):
            row[role+'_seed']=int.from_bytes(hashlib.sha256(('tail-confirmation-20261111-v1|'+role+'|'+identity).encode()).digest()[:8],'little')
        rows.append(row)
    return rows


def estimate(cells,key):
    groups=defaultdict(list)
    for r in cells:groups[tuple(r[k] for k in STRATA)].append(r[key])
    need(len(groups)==16 and all(len(g)==4 for g in groups.values()),'Stratum counts')
    return dict(interval(list(groups.values())),positive=sum(r[key]>0 for r in cells),negative=sum(r[key]<0 for r in cells),zero=sum(r[key]==0 for r in cells))


def gate(primary,eligible,exposed):
    return eligible>=48 and exposed>=48 and primary['mean']>=.1 and primary['ci95_approx'] is not None and primary['ci95_approx'][0]>0


def analyze(rows):
    need(len(rows)==64 and {r['spec']['id'] for r in rows}=={s['id'] for s in schedule()},'Source inventory')
    horizons={}
    for h in (8,16,32,64):
        cells=[]
        for r in rows:
            vals={};margins={};scores={}
            for a in ARMS:
                ps=[next(p for p in t['checkpoints'] if p['horizon']==h) for t in r['trajectories'] if t['condition']==a]
                vals[a]=statistics.mean(p['goals'] for p in ps) if ps else r['structural_goals']
                margins[a]=statistics.mean(p['goals']-p['opponent_goals'] for p in ps) if ps else r['structural_goals']-r['structural_opponent_goals']
                scores[a]=statistics.mean({'W':1,'L':-1,'U':0}[p['outcome']] for p in ps) if ps else {'W':1,'L':-1,'U':0}[r['structural_outcome']]
            cells.append(dict(id=r['spec']['id'],**{k:r['spec'][k] for k in STRATA},means=vals,
                difference=vals['tail']-vals['none'],margin_difference=margins['tail']-margins['none'],win_score_difference=scores['tail']-scores['none']))
        horizons[str(h)]=dict(effect=estimate(cells,'difference'),margin=estimate(cells,'margin_difference'),
            win_score=estimate(cells,'win_score_difference'),means={a:statistics.mean(r['means'][a] for r in cells) for a in ARMS},
            eligible_means={a:statistics.mean(c['means'][a] for c,r in zip(cells,rows) if r['available']) if any(r['available'] for r in rows) else None for a in ARMS},source_rows=cells)
    available=[r for r in rows if r['available']];exposed=sum(all(t['hook_calls']==1 for t in r['targets'].values()) for r in available)
    primary=horizons['64']['effect'];passes=gate(primary,len(available),exposed)
    mode_effects={str(m):statistics.mean(
        next(p['goals'] for t in r['trajectories'] if t['condition']=='tail' and t['mode']==m for p in t['checkpoints'] if p['horizon']==64)
        -next(p['goals'] for t in r['trajectories'] if t['condition']=='none' and t['mode']==m for p in t['checkpoints'] if p['horizon']==64)
        if r['available'] else 0 for r in rows) for m in (0,1)}
    return dict(source_units=64,eligible=len(available),exposed=exposed,new_continuations=sum(len(r['trajectories']) for r in rows),
        horizons=horizons,primary_by_mode=mode_effects,
        primary_by_layout={l:statistics.mean(r['difference'] for r in horizons['64']['source_rows'] if r['layout']==l) for l in ('offset','opposite')},
        outcomes={a:dict(Counter(t['outcome'] for r in rows for t in r['trajectories'] if t['condition']==a)) for a in ARMS},
        same_first_actions=sum(tuple(r['targets']['none']['chosen_path'][i] for i in (0,-1))==tuple(r['targets']['tail']['chosen_path'][i] for i in (0,-1)) for r in available),
        costs={a:dict(mean_evaluations=statistics.mean(r['targets'][a]['stats']['evaluatedStates'] for r in available),mean_ms=statistics.mean(r['targets'][a]['search_ms'] for r in available)) if available else None for a in ARMS},
        replayed_moves=sum(r['replayed_moves'] for r in rows),gate_pass=passes,promotion=False,
        classification='fresh_source_signal_not_full_agent_confirmation' if passes else 'criterion_not_met_no_extension_or_retuning')
