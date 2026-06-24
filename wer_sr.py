"""重分析(现有数据,无需GPU):WER 与任务成功率的关系。
- 按 WER 分箱给出每箱成功率(剂量-反应);
- 逻辑回归 success ~ WER 报系数与 McFadden 伪R2;
- 点二列相关 r(WER, success)。
用法:python wer_sr.py results/full.jsonl"""
import json, sys, math
import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "results/full.jsonl") if l.strip()]
# 仅取有 WER 的(含噪+clean_speech, large-v3 与 base 分开看主用 lv3)
def analyze(tag, recs):
    w = np.array([r["wer"] for r in recs], float)
    y = np.array([int(r["success"]) for r in recs], float)
    print(f"\n=== {tag}  n={len(recs)} ===")
    # 分箱
    bins = [(-.01,.05),(.05,.15),(.15,.30),(.30,.60),(.60,2.01)]
    print(f"  {'WER区间':14s} {'n':>5s} {'成功率':>7s}")
    for lo, hi in bins:
        m = (w > lo) & (w <= hi)
        if m.sum():
            print(f"  ({lo:.2f},{hi:.2f}]     {int(m.sum()):>5d} {y[m].mean():7.3f}")
    # 点二列相关
    if w.std() > 0:
        r = np.corrcoef(w, y)[0, 1]
        print(f"  点二列相关 r(WER,success) = {r:.3f}")
    # 逻辑回归 success ~ WER (牛顿法, 简单实现)
    X = np.column_stack([np.ones_like(w), w]); b = np.zeros(2)
    for _ in range(50):
        p = 1/(1+np.exp(-X@b)); p = np.clip(p, 1e-6, 1-1e-6)
        W = p*(1-p); g = X.T@(y-p); H = X.T@(X*W[:,None])
        try: b = b + np.linalg.solve(H+1e-6*np.eye(2), g)
        except Exception: break
    p = np.clip(1/(1+np.exp(-X@b)), 1e-6, 1-1e-6)
    ll = (y*np.log(p)+(1-y)*np.log(1-p)).sum()
    p0 = y.mean(); ll0 = (y*np.log(p0)+(1-y)*np.log(1-p0)).sum()
    mcf = 1-ll/ll0 if ll0 != 0 else float('nan')
    print(f"  logit(success)= {b[0]:.2f} + ({b[1]:.2f})*WER ; McFadden伪R2={mcf:.3f}")

for suite in ["libero_spatial", "libero_object"]:
    recs = [r for r in rows if r["task_suite"] == suite and r.get("asr","lv3") == "lv3" and r.get("wer") is not None]
    if recs: analyze(f"{suite} (large-v3)", recs)
print("\nWER_SR_DONE")
