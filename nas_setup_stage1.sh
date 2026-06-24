#!/usr/bin/env bash
# Stage-1 安装：torch + OpenVLA + LIBERO + robosuite/mujoco + faster-whisper + 音频分析库
# 在 NAS 专用 conda 环境 IDEA_Noisy_Voice_Grasping(py3.10) 内执行。detached 跑，日志 install_stage1.log。
set -uo pipefail
export HF_ENDPOINT=https://hf-mirror.com
export MUJOCO_GL=egl
export PIP_DEFAULT_TIMEOUT=120
PROJ=/home/qyb/TongBu/IDEA_Noisy_Voice_Grasping
cd "$PROJ"
source /home/qyb/miniconda3/etc/profile.d/conda.sh
conda activate IDEA_Noisy_Voice_Grasping
echo "python: $(python -V 2>&1)  which: $(which python)"

BARK="https://api.day.app/YOUR_BARK_KEY"
step(){ echo; echo "========== STEP: $* =========="; date "+%F %T"; }
pipi(){ pip install "$@" && echo ">>>OK $*" || echo "!!!FAILED pip install $*"; }

step "upgrade pip/setuptools/wheel"
python -m pip install --upgrade pip setuptools wheel

step "torch 2.2.0 + torchvision 0.17.0 (cu121)"
pipi torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121

step "clone + install OpenVLA (editable)"
[ -d openvla ] || git clone https://github.com/openvla/openvla.git
( cd openvla && pip install -e . && echo ">>>OK openvla" || echo "!!!FAILED openvla -e ." )

step "clone + install LIBERO (editable)"
[ -d LIBERO ] || git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
( cd LIBERO && pip install -e . && echo ">>>OK LIBERO" || echo "!!!FAILED LIBERO -e ." )

step "LIBERO requirements via OpenVLA (robosuite/mujoco/bddl pinned)"
if [ -f openvla/experiments/robot/libero/libero_requirements.txt ]; then
  pipi -r openvla/experiments/robot/libero/libero_requirements.txt
else
  echo "!!!MISSING libero_requirements.txt — 手动装核心"
  pipi robosuite==1.4.1 bddl easydict
fi

step "bitsandbytes (OpenVLA 4bit 推理)"
pipi bitsandbytes

step "音频分析栈 (ASR + 加噪 + WER + 画图)"
pipi faster-whisper jiwer librosa soundfile scipy pandas matplotlib seaborn tqdm pyyaml

step "快速 import 自检"
python - <<'PY'
mods = ["torch","transformers","robosuite","libero","mujoco","faster_whisper","jiwer","librosa","soundfile","numpy","scipy","pandas","matplotlib","bitsandbytes"]
import importlib
ok=[]; bad=[]
for m in mods:
    try:
        importlib.import_module(m); ok.append(m)
    except Exception as e:
        bad.append(f"{m}: {type(e).__name__}: {str(e)[:120]}")
import torch
print("OK_IMPORTS:", ok)
print("BAD_IMPORTS:", bad)
print("torch.cuda.is_available:", torch.cuda.is_available())
print("torch.version.cuda:", torch.version.cuda)
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
PY

step "DONE"
echo "INSTALL_STAGE1_COMPLETE"
curl -s "$BARK/NoisyVoice/stage1-install-finished-check-install_stage1.log/?group=research" >/dev/null 2>&1 || true
