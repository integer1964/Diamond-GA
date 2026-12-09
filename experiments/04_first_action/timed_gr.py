from collections import defaultdict
from fractions import Fraction
import math
import statistics as st
from scipy.stats import t

ARMS = ('g_timed', 'r_timed')
FIELDS=('layout','focal','sampling_ply','ab_color')


def need(condition, message):
    if not condition:
        raise ValueError(message)


def interval(groups,n):
    need(len(groups)==16 and all(len(g)==n for g in groups),'Unbalanced source inventory')
    components=[];means=[]
    # Exact binary-float fractions provide a separate arithmetic path from historical code.
    for group in groups:
        x=list(map(Fraction,group));s=sum(x)
        means.append(s/n)
        components.append((sum(v*v for v in x)-s*s/n)/(n-1)/n/256)
    mean=float(sum(means)/16);variance=sum(components)
    if not variance:return dict(mean=mean,se=0,df=None,ci=None,lower_positive=False)
    df=float(variance*variance/sum(c*c/(n-1) for c in components))
    se=math.sqrt(float(variance));half=float(t.ppf(.9875,df))*se
    return dict(mean=mean,se=se,df=df,ci=[mean-half,mean+half],lower_positive=mean-half>0,
                confidence=.975,method='stratified paired t; approximate')


def action_estimate(rows,h):
    groups=defaultdict(list);means={a:[] for a in ARMS}
    for row in rows:
        values={a:st.mean(next(p['goals'] for p in x['checkpoints'] if p['horizon']==h)
                  for x in row['trajectories'] if x['condition']==a) for a in ARMS}
        for a in ARMS:means[a].append(values[a])
        groups[tuple(row['spec'][k] for k in FIELDS)].append(values[ARMS[0]]-values[ARMS[1]])
    need(len(rows)==128 and len({r['spec']['id'] for r in rows})==128,'Incomplete action study')
    result=interval(list(groups.values()),8)
    result.update(horizon=h,means={a:st.mean(v) for a,v in means.items()},
        directions=dict(positive=sum(x>0 for g in groups.values() for x in g),
                        negative=sum(x<0 for g in groups.values() for x in g)))
    return result
