"""X1 失败模式分析:失败模式×SNR分布、危险失败(抓错物体)率、ASR错误类型→失败模式混淆、完成步数×SNR。
join x1.jsonl(failure_mode) 与 full.jsonl(cat_errors,asr=lv3,seed0)。用法:python x1_analyze.py"""
import json, collections
import numpy as np

P = "/home/qyb/TongBu/IDEA_Noisy_Voice_Grasping/results"
x1 = [json.loads(l) for l in open(f"{P}/x1.jsonl") if l.strip()]
full = {}
for l in open(f"{P}/full.jsonl"):
    r = json.loads(l)
    if r.get("asr", "lv3") == "lv3" and r.get("seed") == 0:
        full[(r["task_suite"], r["task_id"], r["episode_idx"], r["condition"], r.get("noise", "none"))] = r

MODES = ["success", "picked_target_not_placed", "wrong_object", "no_grasp"]
SNRC = ["snr0", "snrm3", "snrm5", "snrm7", "snrm10"]

print("==== 1) 失败模式×SNR 分布 (factory1, 占比%) ====")
for suite in ["libero_spatial", "libero_object"]:
    print(f"-- {suite} --   " + "  ".join(f"{m[:9]:>9s}" for m in MODES))
    for c in ["text_oracle"] + SNRC:
        recs = [r for r in x1 if r["task_suite"] == suite and r["condition"] == c and (r.get("noise") == "factory1" or c == "text_oracle")]
        if not recs: continue
        n = len(recs); cnt = collections.Counter(r["failure_mode"] for r in recs)
        print(f"  {c:11s} n={n:3d}  " + "  ".join(f"{100*cnt.get(m,0)/n:8.1f}%" for m in MODES))

print("\n==== 2) 危险失败(wrong_object 抓错物体)率 × SNR ====")
for suite in ["libero_spatial", "libero_object"]:
    row = []
    for c in SNRC:
        recs = [r for r in x1 if r["task_suite"] == suite and r["condition"] == c and r.get("noise") == "factory1"]
        wr = np.mean([r["failure_mode"] == "wrong_object" for r in recs]) if recs else float("nan")
        row.append(f"{c}={wr:.2f}")
    print(f"  {suite}: " + " ".join(row))

print("\n==== 3) ASR错误类型 → 失败模式 (object, 物体名词误识 vs 未误识) ====")
for cond in SNRC:
    grp = {"物体名词误识": collections.Counter(), "未误识": collections.Counter()}
    for r in x1:
        if r["task_suite"] != "libero_object" or r["condition"] != cond or r.get("noise") != "factory1":
            continue
        fr = full.get(("libero_object", r["task_id"], r["episode_idx"], cond, "factory1"))
        if not fr or not fr.get("cat_errors"):
            continue
        ce = fr["cat_errors"].get("object")
        if not ce or ce["total"] == 0:
            continue
        k = "物体名词误识" if ce["err"] > 0 else "未误识"
        grp[k][r["failure_mode"]] += 1
    def fmt(c):
        t = sum(c.values())
        return f"n={t} " + " ".join(f"{m[:6]}={100*c.get(m,0)/t:.0f}%" for m in MODES) if t else "n=0"
    print(f"  {cond}: [物体名词误识] {fmt(grp['物体名词误识'])} | [未误识] {fmt(grp['未误识'])}")

print("\n==== 4) 成功episode完成步数 × SNR (object/factory1) ====")
for c in ["text_oracle"] + SNRC:
    recs = [r["term_step"] for r in x1 if r["task_suite"] == "libero_object" and r["condition"] == c and (r.get("noise") == "factory1" or c == "text_oracle") and r["failure_mode"] == "success"]
    if recs:
        print(f"  {c:11s} 成功n={len(recs)} 完成步数 中位={np.median(recs):.0f} 均值={np.mean(recs):.0f}")
print("\nX1_ANALYZE_DONE")
