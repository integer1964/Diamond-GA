from collections import defaultdict
from itertools import combinations, product
import hashlib
import math
from statistics import fmean, variance
from scipy.stats import t


ARMS = ("g", "r", "local")
PAIRS = list(combinations(ARMS, 2))
H = (8, 16, 32, 64)
METRICS = ("goals", "win", "loss", "unresolved")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def nested_indices(k):
    need(k in (4, 8), 'Unsupported finite domain')
    return [((a * 8 + b) * 8 + c) * 8 + d
            for a, b, c, d in product(range(k), repeat=4)]


def first_actions(spec, src, probe, runs):
    name = spec["id"]
    need(probe["root_state"] == src["history"][-1], "Root mismatch")
    heads = probe["first_heads"]["selection"]
    need(heads == probe["first_heads"]["assessment"], "First action depends on search panel")
    data = {}
    for k in (4, 8):
        idx = nested_indices(k)
        keys = {a: [] for a in ARMS}
        for split in ("selection", "assessment"):
            scores = probe["tables"][split]
            for rep in range(32):
                block = runs[name, k, split, rep]
                for a in ARMS:
                    initial, selected, score = block[a]
                    need(initial == block["g"][0], "Different initialization")
                    j = idx[selected]
                    need(abs(score - scores[j]) < 1e-9, "Selected score mismatch")
                    u, v = heads[j]
                    keys[a].append(73*u + v)
        data[str(k)] = keys
    used = sorted({key for row in data.values() for keys in row.values() for key in keys})
    seed = int.from_bytes(hashlib.sha256(("grl-h64-v1|" + name).encode()).digest()[:8], "little")
    return dict(spec=dict(spec, play_seed=seed), choices=data, actions=used)


def score(row):
    scores = {}
    for c in row["checkpoints"]:
        need(c["outcome"] in ("W", "L", "U"), "Unexpected outcome")
        scores[c["horizon"]] = dict(goals=c["goals"], win=int(c["outcome"] == "W"),
                                    loss=int(c["outcome"] == "L"), unresolved=int(c["outcome"] == "U"))
    need(set(scores) == set(H), "Missing checkpoint")
    return scores


def summarize(root, values, count):
    spec = root["spec"]
    need(set(values) == set(root["actions"]) and all(len(v) == count for v in values.values()), "Incomplete paths")
    item = dict(id=spec["id"], stratum=[spec[s] for s in ("layout", "focal", "sampling_ply", "ab_color")])
    for k, arms in root["choices"].items():
        result = item[k] = {}
        result["all_same"] = fmean(len(set(xs)) == 1 for xs in zip(*arms.values()))
        result["same"] = {a+"-"+b: fmean(x == y for x, y in zip(arms[a], arms[b])) for a, b in PAIRS}
        for h in H:
            result[str(h)] = {a: {m: fmean(v[h][m] for x in arms[a] for v in values[x]) for m in METRICS}
                              for a in ARMS}
    return item


def contrast(rows, k, a, b, interval):
    ds = [r[k]["64"][a]["goals"] - r[k]["64"][b]["goals"] for r in rows]
    out = dict(goals=fmean(ds), positive=sum(d > 0 for d in ds), ties=ds.count(0),
               negative=sum(d < 0 for d in ds), same=fmean(r[k]["same"][a+"-"+b] for r in rows))
    if interval:
        groups = defaultdict(list)
        for row, d in zip(rows, ds):
            groups[tuple(row["stratum"])].append(d)
        need(len(groups) == 16 and all(len(g) == 15 for g in groups.values()), "Unbalanced strata")
        variances = [variance(g)/len(g)/16**2 for g in groups.values()]
        v = sum(variances)
        if v:
            df = v*v / sum(w*w/14 for w in variances)
            half = float(t.ppf(1 - .05/(2*6), df)) * math.sqrt(v)
            out.update(df=df, adjusted_interval=[fmean(ds)-half, fmean(ds)+half])
        else:
            out.update(df=None, adjusted_interval=None)
    return out


def report(rows, new):
    need(len(rows) == len(set(r["id"] for r in rows)) == (240 if new else 16), "Wrong root count")
    output = dict(roots=len(rows), fresh_roots=False, new_continuations=new, rows=rows)
    lines = ["국면 수: %d | 탐색당 68회 요청 | 첫 수 포함 양측 최대 64수" % len(rows),
             "각 국면과 선택 반복의 가중치는 동일. 비율은 선택 빈도로 가중한 후속 결과이며 전체 대국 승률이 아님."]
    if new:
        lines.append("기존 240국면의 새 후속 경로. 목표 말 수 차이 6개에 Bonferroni 보정 근사 구간(각 99.17%).")
    else:
        lines.append("기존 16국면 재집계. 기술통계만 사용.")
    for k in ("4", "8"):
        stats = output[k] = dict(all_same=fmean(r[k]["all_same"] for r in rows))
        lines += ["", f"k={k}: 세 방법 첫 수 모두 일치 {stats['all_same']:.2%}",
                  "방법 | H8 / H16 / H32 / H64 평균 자기 목표 말 수 | H64 승 / 패 / 미종결"]
        for a in ARMS:
            stats[a] = {str(h): {m: fmean(r[k][str(h)][a][m] for r in rows) for m in METRICS} for h in H}
            lines.append(a + " | " + " / ".join(f"{stats[a][str(h)]['goals']:.4f}" for h in H) +
                         " | " + " / ".join(f"{stats[a]['64'][m]:.2%}" for m in METRICS[1:]))
        for a, b in PAIRS:
            c = stats[a+"-"+b] = contrast(rows, k, a, b, new)
            ci = c.get("adjusted_interval")
            suffix = f" [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else ""
            lines.append(f"{a}-{b}: 첫 수 일치 {c['same']:.2%}, H64 목표 말 수 차 {c['goals']:+.4f}{suffix}, "
                         f"국면별 양/동/음 {c['positive']}/{c['ties']}/{c['negative']}")
    return output, lines
