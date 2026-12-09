"""Source-paired estimates; four simultaneous primary intervals, no interim looks."""
from collections import defaultdict
from fractions import Fraction
import math
from statistics import fmean, variance
from scipy.stats import t
from optimizer import initial, search
from design import (
    N, REPLICATES, NAMESPACE, PRIMARY, FAMILY_ALPHA, SPLITS, RADICES, ARMS,
    REPEATS, QUERY_BUDGET, STRATA, schedule, optimizer_seeds)
from domain import NESTED_INDICES


def need(condition, message):
    if not condition:
        raise ValueError(message)


METRICS = ('training_regret', 'assessment_regret', 'training_optimum_hit',
           'assessment_optimum_hit', 'unique_queries')


def domain_tables(record):
    need(record['status'] == 'complete' and set(record['tables']) == set(SPLITS), 'Incomplete source tables')
    for t in record['tables'].values():
        need(len(t) == 4096 and all(type(v) in (int, float) and math.isfinite(v) for v in t),
             'Incomplete/nonfinite8-domain table')
    return {8: record['tables'], 4: {s: [record['tables'][s][i] for i in NESTED_INDICES] for s in SPLITS}}


def normalized(table, chosen, bound):
    low, high = bound
    return 0. if high == low else (high-table[chosen])/(high-low)


def means_and_effects(runs):
    means = {str(k): {a: {m: fmean(r[m] for r in runs if r['radix'] == k and r['arm'] == a)
                         for m in METRICS} for a in ARMS} for k in RADICES}
    effects = {f'k{k}_{m}_{a}_minus_g': means[str(k)][a][m]-means[str(k)]['g'][m]
               for k in RADICES for m in METRICS for a in ('r', 'm', 'c')}
    for m in ('training_regret', 'assessment_regret'):
        for a in ('r', 'm', 'c'):
            effects[f'k8_minus_k4_{m}_{a}_minus_g'] = effects[f'k8_{m}_{a}_minus_g']-effects[f'k4_{m}_{a}_minus_g']
    return means, effects


def estimate(groups, family_size=4):
    need(len(groups)==16 and all(len(g)==REPLICATES for g in groups), 'Wrong source strata')
    h=len(groups)
    mean=fmean(fmean(g) for g in groups)
    components=[variance(g)/(len(g)*h*h) for g in groups]
    v=math.fsum(components)
    if v<=0:
        return dict(mean=mean, standard_error=0., df=None, ci=None, ci95=None,
                    lower_positive=False, confidence=1-FAMILY_ALPHA/family_size)
    df=v*v/math.fsum(c*c/(len(g)-1) for c,g in zip(components,groups))
    se=math.sqrt(v)
    q=float(t.ppf(1-FAMILY_ALPHA/(2*family_size),df))
    q95=float(t.ppf(.975,df))
    return dict(mean=mean,standard_error=se,df=df,confidence=1-FAMILY_ALPHA/family_size,
                ci=[mean-q*se,mean+q*se],ci95=[mean-q95*se,mean+q95*se],
                lower_positive=mean-q*se>0,method='stratified paired t / Welch-Satterthwaite; approximate')


def benchmark(record):
    tables=domain_tables(record)
    bounds={k:{s:(min(t),max(t)) for s,t in tables[k].items()} for k in RADICES}
    runs=[]
    for k in RADICES:
        for rep in range(REPEATS):
            fixed=optimizer_seeds(record['id'],k,rep)
            population=initial(fixed['initial'],k)
            for split in SPLITS:
                other=SPLITS[1-SPLITS.index(split)]
                for arm in ARMS:
                    seen=[]
                    def oracle(i):
                        seen.append(i)
                        return tables[k][split][i]
                    result=search(oracle,population,
                        fixed['variation_r' if arm=='r' else 'variation_gmc'],arm,k)
                    chosen=result['selected']
                    need(seen==result['queries'] and len(seen)==QUERY_BUDGET and seen[:16]==population,
                         'Query budget/initial population drift')
                    need(chosen==max(seen,key=lambda i:tables[k][split][i]),'Selected unqueried/nonbest value')
                    metrics={}
                    for label,s in (('training',split),('assessment',other)):
                        low,high=bounds[k][s]
                        metrics[label+'_regret']=0. if high==low else (high-tables[k][s][chosen])/(high-low)
                        metrics[label+'_optimum_hit']=tables[k][s][chosen]==high
                    runs.append(dict(radix=k,repeat=rep,split=split,arm=arm,**result,**metrics))
    means,effects=means_and_effects(runs)
    # A second arithmetic path uses exact binary-float fractions and selected scores.
    for k in RADICES:
        for a in ('r','m','c'):
            by={(r['repeat'],r['split'],r['arm']):r for r in runs if r['radix']==k}
            pieces=[]
            for rep in range(REPEATS):
                for s in SPLITS:
                    low,high=bounds[k][s]
                    rg,ra=by[rep,s,'g'],by[rep,s,a]
                    pieces.append(Fraction(0) if high==low else
                        (Fraction(tables[k][s][rg['selected']])-Fraction(tables[k][s][ra['selected']])) /
                        (Fraction(high)-Fraction(low)))
            exact=float(sum(pieces)/len(pieces))
            need(math.isclose(exact,effects[f'k{k}_training_regret_{a}_minus_g'],abs_tol=1e-12),
                 'Independent source contrast arithmetic mismatch')
    return dict(id=record['id'],runs=runs,arm_means=means,effects=effects,
                dimensions={str(k):{s:dict(minimum=bounds[k][s][0],maximum=bounds[k][s][1])
                                   for s in SPLITS} for k in RADICES})


def summarize(rows):
    wanted={s['id']:s for s in schedule()}
    need(len(rows)==N and len({r['id'] for r in rows})==N and {r['id'] for r in rows}==set(wanted),
         'Incomplete fresh cohort; no interim inference')
    groups=defaultdict(list)
    for row in rows:
        spec=wanted[row['id']]
        need(all(row[k]==spec[k] for k in (*STRATA,'replicate')),'Wrong source metadata')
        need(row['optimizer_runs']==512 and row['query_attempts']==512*68,'Wrong run inventory')
        groups[tuple(spec[k] for k in STRATA)].append(row)
    need(len(groups)==16 and all(len(g)==REPLICATES and {r['replicate'] for r in g}==set(range(REPLICATES))
                               for g in groups.values()),'Unbalanced source strata')
    effects={key:estimate([[r['effects'][key] for r in g] for g in groups.values()],4)
             for key in PRIMARY}
    # Independently check the mean without weighting optimizer repeats as samples.
    for key,result in effects.items():
        exact=float(sum(Fraction(r['effects'][key]) for r in rows)/N)
        need(math.isclose(result['mean'],exact,abs_tol=1e-13),'Source mean arithmetic mismatch')
    metrics=tuple(rows[0]['arm_means']['4']['g'])
    return dict(schema=NAMESPACE, independent_units=N,strata=16,replicates_per_stratum=REPLICATES,
        radices=[4,8],paired_domains_same_sources=True,primary=list(PRIMARY),effects=effects,
        primary_family_confidence=.95,individual_confidence=.9875,
        joint_confirmed=all(e['lower_positive'] for e in effects.values()),
        classification='fresh256_four_effects_confirmed' if all(e['lower_positive'] for e in effects.values())
                       else 'fresh256_joint_not_confirmed',
        arm_means={str(k):{a:{m:fmean(r['arm_means'][str(k)][a][m] for r in rows) for m in metrics}
                          for a in ARMS} for k in RADICES},
        directions={k:dict(positive=sum(r['effects'][k]>0 for r in rows),zero=sum(r['effects'][k]==0 for r in rows),
                           negative=sum(r['effects'][k]<0 for r in rows)) for k in PRIMARY},
        query_budget=68,optimizer_runs=N*512,query_attempts=N*512*68,
        census_cells=N*8192,census_paths=N*65536,
        historical_data_pooled=False,equal_time=False,full_game_strength=False,
        model_changed=False,training=False,promotion=False,automatic_extension=False,
        source_rows=rows)
