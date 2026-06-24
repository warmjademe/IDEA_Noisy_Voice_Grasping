"""固定黑盒策略（OpenVLA-7b LIBERO 微调版）的加载 + 单条 episode rollout。

设计要点：
- 策略当黑盒只推理、不重训。
- 唯一改动：把喂给策略的语言指令换成"语音层"产出的（可能带 ASR 错误的）文字，
  其余复用 OpenVLA 官方 experiments.robot 的 LIBERO 评测工具，最省 bug。
- 不依赖 flash-attn：用 attn_implementation="sdpa"（4090 推理够用，绕开编译大坑）。

注意：下列 import 路径与 cfg 字段以 OpenVLA 仓库为准，冒烟测试时确认一次。
"""
from __future__ import annotations
import os
from types import SimpleNamespace
import numpy as np

import config  # 导入即把 openvla / LIBERO 仓库根加入 sys.path

OPENVLA_ROOT = config.OPENVLA_ROOT


def _ensure_path():
    # 路径已在 import config 时设好；保留函数兼容旧调用
    pass


def make_cfg(task_suite_name: str, checkpoint: str, load_in_4bit: bool = None):
    if load_in_4bit is None:
        load_in_4bit = config.OPENVLA_LOAD_4BIT
    return SimpleNamespace(
        pretrained_checkpoint=checkpoint,
        model_family="openvla",
        load_in_8bit=False,
        load_in_4bit=load_in_4bit,
        task_suite_name=task_suite_name,
        unnorm_key=task_suite_name,
        center_crop=True,        # OpenVLA LIBERO 微调用了 center crop
        num_steps_wait=10,       # 等仿真物理稳定再发第一个真动作
    )


def load_policy(cfg, attn_implementation="sdpa"):
    """加载 OpenVLA + processor。4bit 量化推理。"""
    _ensure_path()
    import torch
    from transformers import (AutoConfig, AutoImageProcessor, AutoProcessor,
                              AutoModelForVision2Seq)
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import (PrismaticImageProcessor,
                                                          PrismaticProcessor)
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    kwargs = dict(attn_implementation=attn_implementation,
                  torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                  trust_remote_code=True)
    if cfg.load_in_4bit or cfg.load_in_8bit:
        from transformers import BitsAndBytesConfig
        if cfg.load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        else:
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kwargs["device_map"] = {"": 0}              # 量化模型须经 device_map 放置，勿用 .to()
    vla = AutoModelForVision2Seq.from_pretrained(cfg.pretrained_checkpoint, **kwargs)
    if not (cfg.load_in_4bit or cfg.load_in_8bit):
        vla = vla.to("cuda")
    processor = AutoProcessor.from_pretrained(cfg.pretrained_checkpoint,
                                              trust_remote_code=True)
    # 修正 unnorm_key（有的 checkpoint 用 *_no_noops）
    if (cfg.unnorm_key not in vla.norm_stats
            and f"{cfg.unnorm_key}_no_noops" in vla.norm_stats):
        cfg.unnorm_key = f"{cfg.unnorm_key}_no_noops"
    return vla, processor


def make_env(cfg, task_id, resolution=256):
    """建 LIBERO 任务套件与环境，返回 (env, init_states, 任务原始指令)。"""
    _ensure_path()
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_env
    suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    task = suite.get_task(task_id)
    init_states = suite.get_task_init_states(task_id)
    env, task_description = get_libero_env(task, cfg.model_family, resolution=resolution)
    return env, init_states, task_description


def run_episode(cfg, model, processor, env, init_state, instruction: str,
                resize_size, max_steps: int) -> bool:
    """跑一条 episode。instruction = 语音层产出的文字（可能带错）。返回是否成功。"""
    _ensure_path()
    from experiments.robot.robot_utils import (get_action, normalize_gripper_action,
                                               invert_gripper_action)
    from experiments.robot.libero.libero_utils import (get_libero_image,
                                                       get_libero_dummy_action,
                                                       quat2axisangle)
    env.reset()
    obs = env.set_init_state(init_state)
    t, success = 0, False
    while t < max_steps + cfg.num_steps_wait:
        if t < cfg.num_steps_wait:                 # 先让物理稳定
            obs, _, done, _ = env.step(get_libero_dummy_action(cfg.model_family))
            t += 1
            continue
        img = get_libero_image(obs, resize_size)
        observation = {
            "full_image": img,
            "state": np.concatenate((obs["robot0_eef_pos"],
                                     quat2axisangle(obs["robot0_eef_quat"]),
                                     obs["robot0_gripper_qpos"])),
        }
        action = get_action(cfg, model, observation, instruction, processor=processor)
        action = normalize_gripper_action(action, binarize=True)
        action = invert_gripper_action(action)     # OpenVLA gripper 约定
        obs, _, done, _ = env.step(action.tolist())
        if done:
            success = True
            break
        t += 1
    return success
