"""冒烟测试，分两段跑：
  python smoke_test.py            # 段A：import + MuJoCo EGL 无头渲染（快，无大下载）
  python smoke_test.py --full     # 段A + 段B：OpenVLA 4bit 加载 + 单条 text_oracle rollout（慢，下 16GB ckpt）
"""
from __future__ import annotations
import argparse
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("MUJOCO_GL", "egl")
import config  # noqa: F401  导入即设好 openvla/LIBERO 的 sys.path


def section_a():
    print("=== 段A: imports ===", flush=True)
    import importlib
    for m in ["torch", "transformers", "mujoco", "robosuite", "libero",
              "faster_whisper", "jiwer", "librosa", "soundfile"]:
        importlib.import_module(m)
        print("  import ok:", m, flush=True)
    import torch
    print("  cuda:", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

    print("=== 段A: MuJoCo EGL 无头渲染 ===", flush=True)
    import numpy as np
    import config
    import rollout as RO
    cfg = RO.make_cfg("libero_spatial", config.OPENVLA_CKPT["libero_spatial"])
    env, init_states, instr = RO.make_env(cfg, 0)
    env.reset()
    obs = env.set_init_state(init_states[0])
    from experiments.robot.libero.libero_utils import get_libero_image
    img = get_libero_image(obs, 224)
    assert img is not None and np.asarray(img).ndim == 3, "渲染图异常"
    print(f"  渲染 OK，图 shape={np.asarray(img).shape}，任务0指令={instr!r}", flush=True)
    env.close()
    print(">>> 段A 通过：仿真栈 + EGL 无头渲染可用", flush=True)


def section_b():
    print("=== 段B: OpenVLA 4bit 加载 + 单条 rollout (text_oracle) ===", flush=True)
    import config
    import rollout as RO
    from experiments.robot.robot_utils import get_image_resize_size
    cfg = RO.make_cfg("libero_spatial", config.OPENVLA_CKPT["libero_spatial"])
    model, processor = RO.load_policy(cfg, attn_implementation="sdpa")
    resize = get_image_resize_size(cfg)
    env, init_states, instr = RO.make_env(cfg, 0)
    succ = RO.run_episode(cfg, model, processor, env, init_states[0], instr,
                          resize, max_steps=220)
    env.close()
    print(f">>> 段B 完成：text_oracle 单条 success={succ}（多跑几条才看得出成功率量级）", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    section_a()
    if args.full:
        section_b()
    print("SMOKE_DONE", flush=True)
