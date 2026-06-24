"""为论文补统计检验：RQ1 相邻SNR配对McNemar+风险差+BH-FDR；RQ2 类别误识×成功 Fisher+OR；
RQ3 large-v3 vs base 配对McNemar。用法：python stats.py results/full.jsonl"""
import json, sys
from scipy.stats import binomtest, fisher_exact

rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "results/full.jsonl") if l.strip()]


def smap(filt):
    m = {}
    for r in rows:
        if filt(r):
            m[(r["task_id"], r["episode_idx"], r["seed"])] = int(r["success"])
    return m


def mcnemar(mA, mB):
    ks = set(mA) & set(mB)
    b = sum(1 for k in ks if mA[k] == 1 and mB[k] == 0)
    c = sum(1 for k in ks if mA[k] == 0 and mB[k] == 1)
    n = b + c
    p = 1.0 if n == 0 else binomtest(b, n, 0.5).pvalue
    rd = (sum(mA[k] for k in ks) - sum(mB[k] for k in ks)) / len(ks) if ks else float("nan")
    return b, c, p, len(ks), rd


def bh(ps):
    m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); q = [0]*m; prev = 1.0
    for rank, i in enumerate(reversed(order)):
        prev = min(prev, ps[i]*m/(m-rank)); q[i] = round(prev, 4)
    return q


SNR = ["clean_speech", "snr0", "snrm5", "snrm10"]
print("==== RQ1 相邻SNR配对McNemar (large-v3) ====")
labels, ps = [], []
for suite in ["libero_spatial", "libero_object"]:
    for noise in ["factory1", "babble"]:
        mp = {c: smap(lambda r, c=c, nf=("none" if c == "clean_speech" else noise), s=suite:
                      r["task_suite"] == s and r.get("asr", "lv3") == "lv3"
                      and r["condition"] == c and r.get("noise") == nf) for c in SNR}
        for a, b in zip(SNR, SNR[1:]):
            bb, cc, p, n, rd = mcnemar(mp[a], mp[b])
            labels.append(f"{suite[7:]}/{noise} {a}->{b}"); ps.append(p)
            print(f"  {labels[-1]:34s} p={p:.3g} rd={rd:+.3f} n={n} (b={bb},c={cc})")
qs = bh(ps)
print("  BH-FDR q:", {l: q for l, q in zip(labels, qs) if "snrm5" in l or "snr0->" in l})

print("\n==== RQ2 类别误识×成功 Fisher (large-v3, 含噪) ====")
for suite in ["libero_spatial", "libero_object"]:
    print(f"-- {suite} --")
    for cat in ["verb", "object", "spatial", "attribute"]:
        t = [[0, 0], [0, 0]]
        for r in rows:
            if r["task_suite"] != suite or r.get("asr", "lv3") != "lv3":
                continue
            ce = r.get("cat_errors")
            if not ce or not ce.get(cat) or ce[cat]["total"] == 0:
                continue
            t[1 if ce[cat]["err"] > 0 else 0][int(r["success"])] += 1
        try:
            odds, p = fisher_exact(t)
        except Exception:
            odds, p = float("nan"), float("nan")
        nm = t[1][0]+t[1][1]; no = t[0][0]+t[0][1]
        srm = t[1][1]/nm if nm else float("nan"); sro = t[0][1]/no if no else float("nan")
        print(f"  {cat:9s} 误识SR={srm:.3f}(n={nm}) 未误识SR={sro:.3f}(n={no}) OR={odds:.3f} p={p:.3g}")

print("\n==== RQ3 large-v3 vs base 配对McNemar (object/factory1) ====")
for c in SNR:
    nf = "none" if c == "clean_speech" else "factory1"
    mlv = smap(lambda r, c=c, nf=nf: r["task_suite"] == "libero_object" and r.get("asr", "lv3") == "lv3" and r["condition"] == c and r.get("noise") == nf)
    mba = smap(lambda r, c=c, nf=nf: r["task_suite"] == "libero_object" and r.get("asr") == "base" and r["condition"] == c and r.get("noise") == nf)
    bb, cc, p, n, rd = mcnemar(mlv, mba)
    print(f"  {c:12s} p={p:.3g} rd(lv3-base)={rd:+.3f} n={n} (b={bb},c={cc})")
