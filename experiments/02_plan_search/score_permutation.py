from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
import random
import statistics as st
import design as fd
import optimizer

NAME = 'report-strengthening-20261116-v1'


def need(condition, message):
    if not condition:
        raise ValueError(message)


def seed(label):
    return int.from_bytes(hashlib.sha256((NAME+'|'+label).encode()).digest()[:8],'little')


def maps(identity):
    output=[]
    for rep in range(32):
        value=list(range(4096));s=seed(f'permutation|{identity}|{rep}')
        random.Random(s).shuffle(value)
        output.append(dict(repeat=rep,seed=s,mapping=value))
    return output


def verify_map(mapping):
    need(len(mapping)==4096 and all(type(x) is int for x in mapping) and set(mapping)==set(range(4096)),
         'Not a complete word permutation')


def structure_one(record,old):
    historical={(r['repeat'],r['split'],r['arm']):r for r in old['runs'] if r['radix']==8 and r['arm'] in ('g','r')}
    tables=record['tables'];runs=[];mapping_hashes=[]
    need(len(historical)==128 and set(tables)==set(fd.SPLITS),'Missing source cells')
    for perm in maps(record['id']):
        rep=perm['repeat'];mapping=perm['mapping'];verify_map(mapping)
        mapping_hashes.append(dict(repeat=rep,seed=perm['seed'],sha256=hashlib.sha256(json.dumps(mapping).encode()).hexdigest()))
        fixed=fd.optimizer_seeds(record['id'],8,rep);population=optimizer.initial(fixed['initial'],8)
        scrambled={s:[tables[s][i] for i in mapping] for s in fd.SPLITS}
        need(Counter(zip(*(tables[s] for s in fd.SPLITS)))==Counter(zip(*(scrambled[s] for s in fd.SPLITS))),
             'Joint score multiset changed')
        for split in fd.SPLITS:
            low,high=min(tables[split]),max(tables[split]);span=high-low
            for arm in ('g','r'):
                oldrun=historical[rep,split,arm];v=fixed['variation_r' if arm=='r' else 'variation_gmc']
                reproduced=optimizer.search(tables[split].__getitem__,population,v,arm,8)
                need(all(oldrun[k]==value for k,value in reproduced.items()),'Original log mismatch')
                queries=[]
                def oracle(i):queries.append(i);return scrambled[split][i]
                result=optimizer.search(oracle,population,v,arm,8)
                need(result['queries']==queries and len(queries)==68 and queries[:16]==population
                     and result['selected']==max(queries,key=scrambled[split].__getitem__),'Query contract failed')
                if arm=='r':need(queries==oldrun['queries'],'R query sequence changed')
                loss=0. if not span else (high-scrambled[split][result['selected']])/span
                exact=Fraction(0) if not span else (Fraction(high)-Fraction(tables[split][mapping[result['selected']]]))/(Fraction(high)-Fraction(low))
                need(math.isclose(loss,float(exact),abs_tol=1e-13),'Mapped loss mismatch')
                runs.append(dict(repeat=rep,split=split,arm=arm,**result,
                    original_regret=oldrun['training_regret'],scrambled_regret=loss))
    means={c:{a:st.mean(r[c+'_regret'] for r in runs if r['arm']==a) for a in ('g','r')} for c in ('original','scrambled')}
    advantages={c:means[c]['r']-means[c]['g'] for c in means}
    return dict(id=record['id'],runs=runs,maps=mapping_hashes,means=means,advantages=advantages,
        interaction=advantages['original']-advantages['scrambled'])
