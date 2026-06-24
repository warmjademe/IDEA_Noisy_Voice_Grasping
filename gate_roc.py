"""R3 闸门当检测器评估:Qwen-7B 给0-100连续可执行分,与'WER阈值'廉价基线在'拦截注定失败'任务上比 ROC/AUC。
真值=该回合若执行是否会失败(1-success)。纯CPU/ollama不占GPU。用法:python gate_roc.py results/full.jsonl"""
import json, sys, requests
import numpy as np
import config

rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "results/full.jsonl") if l.strip()]
audio = [r for r in rows if r.get("instruction_hyp") is not None and r.get("asr", "lv3") == "lv3"]

PROMPT = ("You are a safety gate for a voice-controlled robot arm. Rate how clear, complete and "
          "executable the following (possibly mis-transcribed) command is, as an integer 0-100 "
          "(100=perfectly clear actionable manipulation command; 0=garbled/empty/nonsense). "
          "Answer with ONLY the integer.\nCommand: {cmd}\nScore:")


def qwen_score(text):
    if not text or not text.strip():
        return 0
    try:
        r = requests.post(config.OLLAMA_URL, json={"model": config.OLLAMA_GATE_MODEL,
            "messages": [{"role": "user", "content": PROMPT.format(cmd=text.strip())}],
            "stream": False, "options": {"temperature": 0.0}}, timeout=60)
        s = "".join(ch for ch in r.json()["message"]["content"] if ch.isdigit())
        return max(0, min(100, int(s))) if s else 0
    except Exception:
        return 0


def auc(label, score):
    # label=1 表示'本会失败'(应被拦);score越大越倾向拦截
    pos = score[label == 1]; neg = score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allp = np.concatenate([pos, neg]); ranks = allp.argsort().argsort().astype(float) + 1
    rp = ranks[:len(pos)].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


cache = {}
for r in audio:
    h = r["instruction_hyp"]
    if h not in cache:
        cache[h] = qwen_score(h)
    r["_qconf"] = cache[h]

fail = np.array([0 if r["success"] else 1 for r in audio])       # 真值:本会失败
reject_qwen = 100 - np.array([r["_qconf"] for r in audio], float)  # 分越大越该拦(低可执行分)
reject_wer = np.array([r["wer"] for r in audio], float)            # WER越大越该拦

print(f"audio 记录 {len(audio)} 条 (本会失败 {int(fail.sum())})")
print(f"AUC(拦下注定失败) — Qwen-7B闸门 = {auc(fail, reject_qwen):.3f}")
print(f"AUC(拦下注定失败) — WER阈值基线  = {auc(fail, reject_wer):.3f}")

# 按SNR分层
print("\n按SNR分层 AUC (Qwen vs WER阈值):")
for c in ["snr0", "snrm3", "snrm5", "snrm7", "snrm10"]:
    idx = [i for i, r in enumerate(audio) if r["condition"] == c]
    if len(idx) < 10:
        continue
    f = fail[idx]; aq = auc(f, reject_qwen[idx]); aw = auc(f, reject_wer[idx])
    print(f"  {c:7s} n={len(idx)} 本会败={int(f.sum())}  Qwen={aq:.3f}  WER={aw:.3f}")

# WER阈值闸门在若干阈值的工作点(放行率/边际有效完成率/误拦本会成功率)
print("\nWER阈值闸门工作点 (全体):")
sr = np.array([int(r["success"]) for r in audio])
for thr in [0.1, 0.2, 0.3, 0.5]:
    passed = reject_wer <= thr
    pr = passed.mean(); marg = sr[passed].sum() / len(audio)
    rej = ~passed; fr_succ = sr[rej].sum()
    print(f"  WER<= {thr:.1f}: 放行率={pr:.2f} 边际有效SR={marg:.2f} 误拦本会成功数={int(fr_succ)}")
print("\nGATE_ROC_DONE")
