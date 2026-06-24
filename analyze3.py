"""充实度深挖(现有 full.jsonl,纯CPU):逐任务异质性、错误类型×SNR交互、WER→成功留出预测、连续剂量-反应。
用法:python analyze3.py results/full.jsonl"""
import json, sys, math
import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "results/full.jsonl") if l.strip()]
SNR = {"snr0": 0, "snrm3": -3, "snrm5": -5, "snrm7": -7, "snrm10": -10}


def logit_fit(X, y, iters=100):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = np.clip(1/(1+np.exp(-X@b)), 1e-9, 1-1e-9); W = p*(1-p)
        try: b = b+np.linalg.solve(X.T@(X*W[:, None])+1e-6*np.eye(X.shape[1]), X.T@(y-p))
        except Exception: break
    return b


def auc(y, s):
    pos = s[y == 1]; neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    return float(np.mean([1.0*(a > b)+0.5*(a == b) for a in pos for b in neg]))


print("==== 1) 逐任务异质性 (large-v3, factory1, 各SNR成功率的任务间范围) ====")
for suite in ["libero_spatial", "libero_object"]:
    print(f"-- {suite} --")
    for c in ["snr0", "snrm5", "snrm7"]:
        per = {}
        for r in rows:
            if r["task_suite"] == suite and r.get("asr", "lv3") == "lv3" and r["condition"] == c and r.get("noise") == "factory1":
                per.setdefault(r["task_id"], []).append(int(r["success"]))
        srs = [np.mean(v) for v in per.values() if v]
        if srs:
            print(f"  {c:7s} 任务均SR={np.mean(srs):.2f} 范围[{min(srs):.2f},{max(srs):.2f}] (任务间std={np.std(srs):.2f}, {len(srs)}任务)")

print("\n==== 2) 错误类型 × SNR 交互 (large-v3, 某类误识时成功率, 按SNR) ====")
for suite in ["libero_spatial", "libero_object"]:
    print(f"-- {suite} (物体名词被误识时成功率) --")
    for c in ["snr0", "snrm5", "snrm7", "snrm10"]:
        sw, so = [], []
        for r in rows:
            if r["task_suite"] != suite or r.get("asr", "lv3") != "lv3" or r["condition"] != c:
                continue
            ce = (r.get("cat_errors") or {}).get("object")
            if not ce or ce["total"] == 0: continue
            (sw if ce["err"] > 0 else so).append(int(r["success"]))
        f = lambda v: f"{np.mean(v):.2f}(n{len(v)})" if v else "-"
        print(f"  {c:7s} 误识={f(sw)} 未误识={f(so)}")

print("\n==== 3) WER→成功 留出预测 (训练task0-4, 测试task5-9) ====")
for suite in ["libero_spatial", "libero_object"]:
    tr = [(r["wer"], int(r["success"])) for r in rows if r["task_suite"] == suite and r.get("asr", "lv3") == "lv3" and r.get("wer") is not None and r["task_id"] <= 4]
    te = [(r["wer"], int(r["success"])) for r in rows if r["task_suite"] == suite and r.get("asr", "lv3") == "lv3" and r.get("wer") is not None and r["task_id"] >= 5]
    if not tr or not te: continue
    Xtr = np.array([[1, w] for w, _ in tr]); ytr = np.array([y for _, y in tr], float)
    b = logit_fit(Xtr, ytr)
    Xte = np.array([[1, w] for w, _ in te]); yte = np.array([y for _, y in te], float)
    pte = 1/(1+np.exp(-Xte@b))
    # Brier + AUC 留出
    brier = float(np.mean((pte-yte)**2)); a = auc(yte, pte)
    print(f"  {suite}: 训练 logit=1*{b[0]:.2f}+WER*{b[1]:.2f} | 留出 AUC={a:.3f} Brier={brier:.3f} (训练{len(tr)}/测试{len(te)})")

print("\n==== 4) 连续剂量-反应 (logistic SR~SNR_dB, large-v3, 含噪) + 半成功SNR ====")
for suite in ["libero_spatial", "libero_object"]:
    for nz in ["factory1", "babble"]:
        pts = [(SNR[r["condition"]], int(r["success"])) for r in rows if r["task_suite"] == suite and r.get("asr", "lv3") == "lv3" and r["condition"] in SNR and r.get("noise") == nz]
        if not pts: continue
        X = np.array([[1, s] for s, _ in pts]); y = np.array([v for _, v in pts], float)
        b = logit_fit(X, y)
        # 半成功(取oracle/2~0.37)对应SNR: solve logit(0.37)= b0+b1*snr
        target = 0.37; z = math.log(target/(1-target))
        snr_half = (z-b[0])/b[1] if b[1] != 0 else float("nan")
        print(f"  {suite}/{nz}: logit(SR)={b[0]:.2f}+{b[1]:.3f}*SNR | SR=0.37 处 SNR≈{snr_half:.1f}dB")
print("\nANALYZE3_DONE")
