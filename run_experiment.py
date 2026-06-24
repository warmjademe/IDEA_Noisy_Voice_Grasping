"""主实验驱动：语音层接固定黑盒策略，跑 LIBERO，记 JSONL（可续跑）。

支持多噪声类型(--noises)与可选弱 ASR(--asr base，供 RQ3 对照)。
去重/记录键 = (task, episode, condition, seed, noise, asr)，故双噪声/双ASR不会互相误判已完成。

条件 condition：
  text_oracle  : 跳过音频，喂真值指令（上界 sanity）         noise=none
  clean_speech : TTS 语音不加噪 → ASR（TTS+ASR 地板）          noise=none
  snr0/snrm5/snrm10/snrm15/snr5/snr10 : TTS + 噪声(每个 --noises) → ASR
  random_text  : 喂另一任务指令（下界，措辞合法但指错事）       noise=none
  empty        : 喂空串（no-op 下界）                          noise=none

用法（全量单套件单噪声示例）：
  python run_experiment.py --task_suite libero_spatial --tasks 0..9 --n_episodes 10 \
     --seeds 0 1 2 --conditions text_oracle clean_speech snr0 snrm5 snrm10 random_text empty \
     --noises factory1 babble --asr large --out results/full.jsonl
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import random
import numpy as np

import config
import audio_layer as AL
import tts_layer as TL
import rollout as RO

MAX_STEPS = {"libero_spatial": 220, "libero_object": 280,
             "libero_goal": 300, "libero_10": 520, "libero_90": 400}
SNR_CONDITIONS = {"snr10": 10, "snr5": 5, "snr0": 0, "snrm3": -3,
                  "snrm5": -5, "snrm7": -7, "snrm8": -8, "snrm10": -10,
                  "snrm12": -12, "snrm15": -15}


def _seed(*xs):
    h = hashlib.md5("_".join(map(str, xs)).encode()).digest()
    return int.from_bytes(h[:4], "little")


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["task_suite"], r["task_id"], r["episode_idx"],
                              r["condition"], r["seed"], r.get("noise", "none"),
                              r.get("asr", "lv3")))
                except Exception:
                    pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_suite", default="libero_spatial")
    ap.add_argument("--tasks", type=int, nargs="+", required=True)
    ap.add_argument("--n_episodes", type=int, default=config.N_EPISODES_PER_TASK)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--conditions", nargs="+",
                    default=["text_oracle", "clean_speech", "snr0", "snrm5",
                             "snrm10", "random_text", "empty"])
    ap.add_argument("--noises", nargs="+", default=["factory1"])
    ap.add_argument("--asr", choices=["large", "base"], default="large")
    ap.add_argument("--out", default=os.path.join(config.RESULTS, "results.jsonl"))
    ap.add_argument("--attn", default="sdpa")
    args = ap.parse_args()

    asr_tag = "base" if args.asr == "base" else "lv3"
    ckpt = config.OPENVLA_CKPT[args.task_suite]
    cfg = RO.make_cfg(args.task_suite, ckpt)
    max_steps = MAX_STEPS[args.task_suite]

    needs_audio = any(c in SNR_CONDITIONS or c == "clean_speech" for c in args.conditions)
    print(f"[load] policy {ckpt} ...", flush=True)
    model, processor = RO.load_policy(cfg, attn_implementation=args.attn)
    from experiments.robot.robot_utils import get_image_resize_size
    resize_size = get_image_resize_size(cfg)

    asr = TTS = noise = None
    if needs_audio:
        asr_model = config.ASR_MODEL_BASE if args.asr == "base" else config.ASR_MODEL
        print(f"[load] ASR={asr_model} / TTS / noise ...", flush=True)
        asr = AL.ASR(asr_model, config.ASR_DEVICE, config.ASR_COMPUTE,
                     config.ASR_BEAM, config.ASR_LANG)
        voices = TL.download_voices(os.path.join(config.DATA, "piper_voices"))
        TTS = TL.TTS(voices)
        noise = AL.NoiseBank(config.NOISE_DIR)

    # Phase1：先建每个 env 取指令+初始状态后立刻关闭，避免同时占多个渲染上下文撑爆显存。
    print(f"[env] 收集 {args.task_suite} tasks {args.tasks} 指令 ...", flush=True)
    instructions, init_map = {}, {}
    for tid in args.tasks:
        env, init_states, instr = RO.make_env(cfg, tid)
        instructions[tid] = instr
        init_map[tid] = init_states
        try:
            env.close()
        except Exception:
            pass
        print(f"  task {tid}: {instr!r}", flush=True)
    voice_keys = TTS.voice_keys() if TTS else ["_none"]

    def fed_instruction(cond, tid, ep, seed, noise_name):
        """返回 (喂策略的文字, asr_hyp_or_None, wer_or_None, cat_errors_or_None)。"""
        ref = instructions[tid]
        if cond == "text_oracle":
            return ref, None, None, None
        if cond == "empty":
            return "", None, None, None
        if cond == "random_text":
            others = [t for t in args.tasks if t != tid] or args.tasks
            rng = random.Random(_seed(seed, tid, ep, "rand"))
            return instructions[rng.choice(others)], None, None, None
        vk = voice_keys[ep % len(voice_keys)]
        clean = TTS.synth(ref, vk)
        if cond == "clean_speech":
            wav = clean
        else:
            snr = SNR_CONDITIONS[cond]
            rng = np.random.default_rng(_seed(seed, tid, ep, cond, noise_name))
            wav = AL.add_noise_at_snr(clean, noise.get(noise_name), snr, rng)
        hyp = asr.transcribe(wav)
        return hyp, hyp, AL.wer(ref, hyp), AL.per_category_errors(ref, hyp)

    done = load_done(args.out)
    fout = open(args.out, "a")
    n_new = 0

    def run_and_record(cond, tid, ep, seed, noise_name, env, init_states):
        nonlocal n_new
        key = (args.task_suite, tid, ep, cond, seed, noise_name, asr_tag)
        if key in done:
            return
        instr, hyp, w, cats = fed_instruction(cond, tid, ep, seed, noise_name)
        success = RO.run_episode(cfg, model, processor, env, init_states[ep],
                                 instr, resize_size, max_steps)
        rec = {"task_suite": args.task_suite, "task_id": tid, "episode_idx": ep,
               "condition": cond, "seed": seed, "noise": noise_name, "asr": asr_tag,
               "instruction_ref": instructions[tid], "instruction_hyp": hyp,
               "wer": w, "cat_errors": cats, "success": bool(success)}
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
        done.add(key); n_new += 1
        print(f"[{args.task_suite} t{tid} e{ep} {cond} s{seed} {noise_name} {asr_tag}] "
              f"succ={success} wer={w}", flush=True)

    # Phase2：每任务单独开/关 env（同时只 1 个渲染上下文，显存稳）
    for tid in args.tasks:
        env, init_states, _ = RO.make_env(cfg, tid)
        n_ep = min(args.n_episodes, len(init_states))
        for seed in args.seeds:
            for ep in range(n_ep):
                for cond in args.conditions:
                    if cond in SNR_CONDITIONS:        # 噪声相关：每种噪声各跑
                        for nm in args.noises:
                            run_and_record(cond, tid, ep, seed, nm, env, init_states)
                    else:                            # 非噪声：noise=none，只跑一次
                        run_and_record(cond, tid, ep, seed, "none", env, init_states)
        try:
            env.close()
        except Exception:
            pass
    fout.close()
    print(f"RUN_COMPLETE new={n_new}", flush=True)


if __name__ == "__main__":
    main()
