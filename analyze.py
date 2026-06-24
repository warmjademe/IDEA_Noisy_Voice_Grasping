"""分析 results JSONL，按 (套件, ASR) 分组、每种噪声一条 SNR-成功率曲线，产出
summary.json / REPORT.md / 每组一张曲线图 + RQ2 错误类型图。纯 CPU。
用法：python analyze.py results/full.jsonl
"""
from __future__ import annotations
import json
import os
import sys
from collections import defaultdict
import numpy as np

import config

SNR_CONDITIONS_KEYS = {"snr10", "snr5", "snr0", "snrm3", "snrm5", "snrm7",
                       "snrm8", "snrm10", "snrm12", "snrm15"}
AUDIO_SNR = ["clean_speech", "snr10", "snr5", "snr0", "snrm3", "snrm5",
             "snrm7", "snrm8", "snrm10", "snrm12", "snrm15"]
SNR_DB = {"clean_speech": 30, "snr10": 10, "snr5": 5, "snr0": 0, "snrm3": -3,
          "snrm5": -5, "snrm7": -7, "snrm8": -8, "snrm10": -10,
          "snrm12": -12, "snrm15": -15}     # clean 当 +30dB 画图
REFS = ["text_oracle", "random_text", "empty"]
CATS = ["verb", "object", "spatial", "attribute"]


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def boot_ci(x, n_boot=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, len(x), replace=True).mean() for _ in range(n_boot)]
    return {"sr": float(x.mean()), "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)), "n": int(len(x))}


def mcnemar(paired):
    from scipy.stats import binomtest
    b = sum(1 for a, c in paired if a == 1 and c == 0)
    c = sum(1 for a, cc in paired if a == 0 and cc == 1)
    n = b + c
    return float(1.0 if n == 0 else binomtest(b, n, 0.5).pvalue), n


def rq2_tally(sub):
    cat = {c: {"err": 0, "total": 0} for c in CATS}
    with_e = {c: [] for c in CATS}
    without_e = {c: [] for c in CATS}
    for r in sub:
        ce = r.get("cat_errors")
        if not ce:
            continue
        for c in CATS:
            d = ce.get(c)
            if not d or d["total"] == 0:
                continue
            cat[c]["err"] += d["err"]; cat[c]["total"] += d["total"]
            (with_e if d["err"] > 0 else without_e)[c].append(int(r["success"]))
    return {
        "cat_wer": {c: (cat[c]["err"] / cat[c]["total"] if cat[c]["total"] else None) for c in CATS},
        "sr_caterr": {c: (float(np.mean(with_e[c])) if with_e[c] else None) for c in CATS},
        "sr_noerr": {c: (float(np.mean(without_e[c])) if without_e[c] else None) for c in CATS},
    }


def plot_group(tag, refs, curves, fpath):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for nm, cur in curves.items():
        xs = [SNR_DB[c] for c in AUDIO_SNR if c in cur]
        ys = [cur[c]["sr"] for c in AUDIO_SNR if c in cur]
        lo = [cur[c]["lo"] for c in AUDIO_SNR if c in cur]
        hi = [cur[c]["hi"] for c in AUDIO_SNR if c in cur]
        order = np.argsort(xs); xs = np.array(xs)[order]; ys = np.array(ys)[order]
        lo = np.array(lo)[order]; hi = np.array(hi)[order]
        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], marker="o", capsize=3, label=nm)
    for c, color, ls in [("text_oracle", "g", "--"), ("random_text", "orange", ":"),
                         ("empty", "r", ":")]:
        if refs.get(c):
            ax.axhline(refs[c]["sr"], color=color, ls=ls, lw=1, label=f"{c}")
    ax.set_xlabel("SNR (dB; clean plotted at +30)"); ax.set_ylabel("success rate")
    ax.set_title(tag); ax.set_ylim(-0.02, 1.02); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(fpath, dpi=150); plt.close(fig)


def main(path):
    rows = load(path)
    if not rows:
        print("无数据"); return
    os.makedirs(config.FIGS, exist_ok=True)
    suites = sorted(set(r["task_suite"] for r in rows))
    asrs = sorted(set(r.get("asr", "lv3") for r in rows))
    summary = {"n_records": len(rows), "groups": {}}
    report = [f"# Noisy Voice Grasping 结果速览  (记录 {len(rows)})", ""]

    for suite in suites:
        for asr in asrs:
            sub = [r for r in rows if r["task_suite"] == suite and r.get("asr", "lv3") == asr]
            if not sub:
                continue
            tag = f"{suite}|{asr}"
            refs = {c: boot_ci([int(r["success"]) for r in sub if r["condition"] == c])
                    for c in REFS}
            refs = {k: v for k, v in refs.items() if v}
            clean = boot_ci([int(r["success"]) for r in sub if r["condition"] == "clean_speech"])
            noises = sorted(set(r["noise"] for r in sub
                                if r["condition"] in SNR_CONDITIONS_KEYS and r["noise"] != "none"))
            curves = {}
            for nm in noises:
                cur = {}
                if clean:
                    cur["clean_speech"] = clean
                for c in AUDIO_SNR:
                    if c == "clean_speech":
                        continue
                    v = boot_ci([int(r["success"]) for r in sub
                                 if r["condition"] == c and r["noise"] == nm])
                    if v:
                        cur[c] = v
                curves[nm] = cur
            rq2 = rq2_tally(sub)
            summary["groups"][tag] = {"refs": refs, "curves": curves, "rq2": rq2}

            fpath = os.path.join(config.FIGS, f"rq1_{suite}_{asr}.png")
            try:
                plot_group(tag, refs, curves, fpath)
            except Exception as e:
                print("plot fail", tag, e)

            report.append(f"## {tag}")
            for c, v in refs.items():
                report.append(f"- [ref] {c}: SR={v['sr']:.3f} CI[{v['lo']:.3f},{v['hi']:.3f}] n={v['n']}")
            for nm, cur in curves.items():
                report.append(f"- 噪声 {nm}:")
                for c in AUDIO_SNR:
                    if c in cur:
                        v = cur[c]
                        report.append(f"    {c}: SR={v['sr']:.3f} CI[{v['lo']:.3f},{v['hi']:.3f}] n={v['n']}")
            report.append(f"- RQ2 各类听错时成功率: {rq2['sr_caterr']}")
            report.append(f"- RQ2 该类没错时成功率: {rq2['sr_noerr']}")
            report.append("")

    out_dir = os.path.dirname(path) or "."
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "REPORT.md"), "w") as f:
        f.write("\n".join(report))
    print("\n".join(report))
    print(f"\n写出 summary.json / REPORT.md / figs（每组一张 rq1_*.png）")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(config.RESULTS, "results.jsonl"))
