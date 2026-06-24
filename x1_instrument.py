"""X1 失败模式 instrumented 重放:不改策略、只在回合末从 obs 读物体/夹爪状态,把二值 success
分解为 {success/wrong_object/picked_target_not_placed/no_grasp} + 终止步/原因。写 results/x1.jsonl。
用法:python x1_instrument.py --task_suite ... (同 run_experiment 参数子集) 或经 run_x1.sh。
"""
from __future__ import annotations
import argparse, hashlib, json, os, random
import numpy as np
import config, audio_layer as AL, tts_layer as TL, rollout as RO

MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
SNR_C = {"snr0": 0, "snrm3": -3, "snrm5": -5, "snrm7": -7, "snrm10": -10}


def _seed(*xs):
    return int.from_bytes(hashlib.md5("_".join(map(str, xs)).encode()).digest()[:4], "little")


def manip_objects(env):
    """可抓物体(排除篮子/goal等 obj_of_interest[1:] 与区域)。返回名字列表与目标名。"""
    e = env.env
    ooi = list(e.obj_of_interest)
    target = ooi[0]
    goal = set(ooi[1:])
    objs = [k for k in e.objects_dict.keys() if k not in goal]
    return objs, target


def held_object(obs, objs, init_z):
    """启发式:夹爪近闭合 + 最近物体<6cm + 该物体较初始抬升>3cm => 判为夹持该物体。"""
    grip = float(np.sum(obs["robot0_gripper_qpos"]))
    eef = obs["robot0_eef_pos"]
    best, bestd = None, 1e9
    for o in objs:
        p = obs.get(o + "_pos")
        if p is None:
            continue
        d = float(np.linalg.norm(p - eef))
        lifted = (p[2] - init_z.get(o, p[2])) > 0.03
        if d < 0.06 and lifted and grip < 0.06 and d < bestd:
            best, bestd = o, d
    return best


def run_instr(cfg, model, processor, env, init_state, instr, resize, max_steps):
    from experiments.robot.robot_utils import get_action, normalize_gripper_action, invert_gripper_action
    from experiments.robot.libero.libero_utils import get_libero_image, get_libero_dummy_action, quat2axisangle
    env.reset(); obs = env.set_init_state(init_state)
    objs, target = manip_objects(env)
    init_z = {o: float(obs[o + "_pos"][2]) for o in objs if obs.get(o + "_pos") is not None}
    t, success, term = 0, False, "timeout"
    while t < max_steps + cfg.num_steps_wait:
        if t < cfg.num_steps_wait:
            obs, _, done, _ = env.step(get_libero_dummy_action(cfg.model_family)); t += 1; continue
        img = get_libero_image(obs, resize)
        ob = {"full_image": img, "state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))}
        a = get_action(cfg, model, ob, instr, processor=processor)
        a = invert_gripper_action(normalize_gripper_action(a, binarize=True))
        obs, _, done, _ = env.step(a.tolist())
        if done:
            success, term = True, "success"; break
        t += 1
    held = held_object(obs, objs, init_z)
    if success:
        mode = "success"
    elif held == target:
        mode = "picked_target_not_placed"
    elif held is not None:
        mode = "wrong_object"
    else:
        mode = "no_grasp"
    return success, {"failure_mode": mode, "held_object": held, "target_object": target,
                     "term_step": t, "term_reason": term}


def load_done(path):
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line); done.add((r["task_suite"], r["task_id"], r["episode_idx"], r["condition"], r["seed"], r.get("noise", "none")))
            except Exception: pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_suite", default="libero_object")
    ap.add_argument("--tasks", type=int, nargs="+", required=True)
    ap.add_argument("--n_episodes", type=int, default=50)
    ap.add_argument("--conditions", nargs="+", default=["text_oracle", "clean_speech", "snr0", "snrm3", "snrm5", "snrm7", "snrm10"])
    ap.add_argument("--noises", nargs="+", default=["factory1", "babble"])
    ap.add_argument("--out", default=os.path.join(config.RESULTS, "x1.jsonl"))
    a = ap.parse_args()
    cfg = RO.make_cfg(a.task_suite, config.OPENVLA_CKPT[a.task_suite]); maxs = MAX_STEPS[a.task_suite]
    model, processor = RO.load_policy(cfg, attn_implementation="sdpa")
    from experiments.robot.robot_utils import get_image_resize_size
    resize = get_image_resize_size(cfg)
    need_audio = any(c in SNR_C or c == "clean_speech" for c in a.conditions)
    asr = TTS = noise = None
    if need_audio:
        asr = AL.ASR(config.ASR_MODEL, config.ASR_DEVICE, config.ASR_COMPUTE, config.ASR_BEAM, config.ASR_LANG)
        TTS = TL.TTS(TL.download_voices(os.path.join(config.DATA, "piper_voices"))); noise = AL.NoiseBank(config.NOISE_DIR)
    instrs = {}
    for tid in a.tasks:
        _, _, instr = RO.make_env(cfg, tid); instrs[tid] = instr
    vks = TTS.voice_keys() if TTS else ["_none"]
    done = load_done(a.out); fout = open(a.out, "a"); n_new = 0

    def fed(cond, tid, ep, nz):
        ref = instrs[tid]
        if cond == "text_oracle": return ref, None
        vk = vks[ep % len(vks)]; clean = TTS.synth(ref, vk)
        if cond == "clean_speech": wav = clean
        else:
            rng = np.random.default_rng(_seed(0, tid, ep, cond, nz)); wav = AL.add_noise_at_snr(clean, noise.get(nz), SNR_C[cond], rng)
        hyp = asr.transcribe(wav); return hyp, hyp

    for tid in a.tasks:
        env, init_states, _ = RO.make_env(cfg, tid); n_ep = min(a.n_episodes, len(init_states))
        for ep in range(n_ep):
            for cond in a.conditions:
                nzs = a.noises if cond in SNR_C else ["none"]
                for nz in nzs:
                    key = (a.task_suite, tid, ep, cond, 0, nz)
                    if key in done: continue
                    instr, hyp = fed(cond, tid, ep, nz)
                    succ, info = run_instr(cfg, model, processor, env, init_states[ep], instr, resize, maxs)
                    rec = {"task_suite": a.task_suite, "task_id": tid, "episode_idx": ep, "condition": cond, "seed": 0, "noise": nz, "instruction_hyp": hyp, "success": bool(succ), **info}
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush(); done.add(key); n_new += 1
                    print(f"[{a.task_suite} t{tid} e{ep} {cond} {nz}] {info['failure_mode']} held={info['held_object']} t={info['term_step']}", flush=True)
        try: env.close()
        except Exception: pass
    fout.close(); print(f"X1_RUN_COMPLETE new={n_new}", flush=True)


if __name__ == "__main__":
    main()
