"""对抗审稿后的全面重分析(纯CPU,现有 full.jsonl + gate_summary.json,无需GPU)。
覆盖:P0-B修正RQ2(排除clean_speech)+OR的95%CI; P2 SNR分层Mantel-Haenszel OR; P1精确配对McNemar(p/n/b/c)+风险差CI;
P3效应量; RQ3 lv3vsbase; oracle vs clean固有损失配对检验; P4闸门边际有效完成率+误拦代价(从gate_summary)。
用法:python stats2.py results/full.jsonl results/gate_summary.json"""
import json, sys, math
from scipy.stats import binomtest, fisher_exact

FULL = sys.argv[1] if len(sys.argv) > 1 else "results/full.jsonl"
GATE = sys.argv[2] if len(sys.argv) > 2 else "results/gate_summary.json"
rows = [json.loads(l) for l in open(FULL) if l.strip()]


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k/n; d = 1+z*z/n
    c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (c-h, c+h)


def or_ci(a, b, c, d):  # 2x2 [ [a=mis&fail,b=mis&succ],[c=ok&fail,d=ok&succ] ] -> OR of (success|misheard) vs (success|ok)
    # 用 success 维度的 OR：odds(success|mis)=b/a ; odds(success|ok)=d/c ; OR=(b/a)/(d/c)
    a_,b_,c_,d_ = a+0.5,b+0.5,c+0.5,d+0.5  # Haldane
    orr = (b_*c_)/(a_*d_)
    se = math.sqrt(1/a_+1/b_+1/c_+1/d_)
    lo = math.exp(math.log(orr)-1.96*se); hi = math.exp(math.log(orr)+1.96*se)
    return orr, lo, hi


def smap(filt):
    return {(r["task_id"], r["episode_idx"], r["seed"]): int(r["success"]) for r in rows if filt(r)}


def mcnemar(mA, mB):
    ks = set(mA) & set(mB)
    b = sum(1 for k in ks if mA[k] == 1 and mB[k] == 0)
    c = sum(1 for k in ks if mA[k] == 0 and mB[k] == 1)
    n = b+c; p = 1.0 if n == 0 else binomtest(b, n, 0.5).pvalue
    rd = (sum(mA[k] for k in ks)-sum(mB[k] for k in ks))/len(ks) if ks else float("nan")
    return b, c, p, len(ks), rd


print("==== P0-B/P3 RQ2 修正(排除clean_speech,仅含噪) 各类词 误识vs未误识 + OR[95%CI] + Fisher ====")
CATS = ["verb", "object", "spatial", "attribute"]
for suite in ["libero_spatial", "libero_object"]:
    print(f"-- {suite} --")
    for cat in CATS:
        t = [[0, 0], [0, 0]]
        for r in rows:
            if r["task_suite"] != suite or r.get("asr", "lv3") != "lv3":
                continue
            if r["condition"] == "clean_speech":   # P0-B: 排除洁净
                continue
            ce = r.get("cat_errors")
            if not ce or not ce.get(cat) or ce[cat]["total"] == 0:
                continue
            t[1 if ce[cat]["err"] > 0 else 0][int(r["success"])] += 1
        a, b = t[1][0], t[1][1]; c, d = t[0][0], t[0][1]
        nm, no = a+b, c+d
        srm = b/nm if nm else float("nan"); sro = d/no if no else float("nan")
        try: _, p = fisher_exact([[a, b], [c, d]])
        except Exception: p = float("nan")
        orr, lo, hi = or_ci(a, b, c, d)
        print(f"  {cat:9s} 误识SR={srm:.3f}(n={nm}) 未误识SR={sro:.3f}(n={no}) OR={orr:.3f}[{lo:.3f},{hi:.3f}] p={p:.3g}")

print("\n==== P2 RQ2 SNR分层 + Mantel-Haenszel 合并OR (物体名词,控SNR混杂) ====")
for suite in ["libero_spatial", "libero_object"]:
    num = den = 0.0; strata = []
    for cond in ["snr0", "snrm5", "snrm10"]:
        t = [[0, 0], [0, 0]]
        for r in rows:
            if r["task_suite"] != suite or r.get("asr", "lv3") != "lv3" or r["condition"] != cond:
                continue
            ce = r.get("cat_errors")
            if not ce or not ce.get("object") or ce["object"]["total"] == 0:
                continue
            t[1 if ce["object"]["err"] > 0 else 0][int(r["success"])] += 1
        a, b = t[1][0], t[1][1]; c, d = t[0][0], t[0][1]; N = a+b+c+d
        strata.append(f"{cond}:mis(n={a+b})ok(n={c+d})")
        if N:
            num += b*c/N; den += a*d/N
    mh = num/den if den else float("nan")
    print(f"  {suite} 物体名词 MH-OR(success|mis vs ok)={mh:.3f} | 分层薄度: {strata}")

print("\n==== P1/P3 RQ1 相邻SNR 配对McNemar (large-v3): p/配对n/b/c/风险差 ====")
SNR = ["clean_speech", "snr0", "snrm5", "snrm10"]
for suite in ["libero_spatial", "libero_object"]:
    for noise in ["factory1", "babble"]:
        mp = {cc: smap(lambda r, cc=cc, nf=("none" if cc == "clean_speech" else noise), s=suite:
                       r["task_suite"] == s and r.get("asr", "lv3") == "lv3" and r["condition"] == cc and r.get("noise") == nf) for cc in SNR}
        out = []
        for x, y in zip(SNR, SNR[1:]):
            b, c, p, n, rd = mcnemar(mp[x], mp[y])
            out.append(f"{x}->{y}: p={p:.3g} n={n} b={b} c={c} rd={rd:+.3f}")
        print(f"  {suite}/{noise}: " + " | ".join(out))

print("\n==== oracle vs clean_speech 固有损失 配对McNemar ====")
for suite in ["libero_spatial", "libero_object"]:
    mo = smap(lambda r, s=suite: r["task_suite"] == s and r.get("asr", "lv3") == "lv3" and r["condition"] == "text_oracle")
    mc = smap(lambda r, s=suite: r["task_suite"] == s and r.get("asr", "lv3") == "lv3" and r["condition"] == "clean_speech")
    b, c, p, n, rd = mcnemar(mo, mc)
    print(f"  {suite}: oracle-clean rd={rd:+.3f} p={p:.3g} n={n} (b={b},c={c})")

print("\n==== RQ3 large-v3 vs base 配对McNemar (object/factory1) ====")
for cond in SNR:
    nf = "none" if cond == "clean_speech" else "factory1"
    mlv = smap(lambda r, c=cond, nf=nf: r["task_suite"] == "libero_object" and r.get("asr", "lv3") == "lv3" and r["condition"] == c and r.get("noise") == nf)
    mba = smap(lambda r, c=cond, nf=nf: r["task_suite"] == "libero_object" and r.get("asr") == "base" and r["condition"] == c and r.get("noise") == nf)
    b, c2, p, n, rd = mcnemar(mlv, mba)
    print(f"  {cond:12s} p={p:.3g} n={n} b={b} c={c2} rd(lv3-base)={rd:+.3f}")

print("\n==== P4 闸门:边际有效完成率 + 误拦代价 (从 gate_summary) ====")
g = json.load(open(GATE))
print(f"  {'格':34s} {'放行率':>6s} {'放行后SR':>8s} {'边际有效SR':>10s} {'被拦本会败率':>12s} {'误拦本会成功数':>12s}")
for k in sorted(g):
    d = g[k]; pr = d["pass_rate"]; es = d["exec_success"]; rej = d["rejected"]; wf = d["rejected_wouldfail_rate"]
    marg = (pr*es) if es == es else float("nan")           # 边际有效完成率=放行且成功/总
    wf = 0.0 if wf != wf else wf
    rej_succ = round(rej*(1-wf))                            # 被误拦却本会成功的条数
    print(f"  {k:34s} {pr:6.2f} {es:8.3f} {marg:10.3f} {wf:12.3f} {rej_succ:12d}")
print("\nSTATS2_DONE")
