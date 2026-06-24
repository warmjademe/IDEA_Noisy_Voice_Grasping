#!/usr/bin/env bash
# Stage-1b：用清华 PyPI 镜像 + 重试 重装（stage-1 因 download.pytorch.org 网络抖动 torch 失败）。
# torch 2.2.0 的 PyPI linux 轮子本身即 cu121 自带 CUDA 版，清华镜像同步且快。
set -uo pipefail
export HF_ENDPOINT=https://hf-mirror.com
export MUJOCO_GL=egl
TUNA=https://pypi.tuna.tsinghua.edu.cn/simple
PF="-i $TUNA --retries 10 --timeout 120"
PROJ=/home/qyb/TongBu/IDEA_Noisy_Voice_Grasping
cd "$PROJ"
source /home/qyb/miniconda3/etc/profile.d/conda.sh
conda activate IDEA_Noisy_Voice_Grasping
echo "python: $(python -V 2>&1)  which: $(which python)"

BARK="https://api.day.app/YOUR_BARK_KEY"
step(){ echo; echo "========== STEP: $* =========="; date "+%F %T"; }
pipi(){ pip install $PF "$@" && echo ">>>OK $*" || echo "!!!FAILED pip install $*"; }

step "upgrade pip"
pip install $PF --upgrade pip setuptools wheel

step "torch 2.2.0 + torchvision 0.17.0 (PyPI cu121 bundle via 清华)"
pipi torch==2.2.0 torchvision==0.17.0

step "verify torch+cuda 立刻确认地基稳了"
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda_build", torch.version.cuda, "avail", torch.cuda.is_available())
print("dev", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO-CUDA")
PY

step "OpenVLA editable"
[ -d openvla ] || git clone https://github.com/openvla/openvla.git
( cd openvla && pip install $PF -e . && echo ">>>OK openvla" || echo "!!!FAILED openvla" )

step "LIBERO editable (幂等)"
[ -d LIBERO ] || git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
( cd LIBERO && pip install $PF -e . && echo ">>>OK LIBERO" || echo "!!!FAILED LIBERO" )

step "LIBERO requirements (robosuite/mujoco/bddl)"
pipi -r openvla/experiments/robot/libero/libero_requirements.txt

step "bitsandbytes"
pipi bitsandbytes

step "音频分析栈"
pipi faster-whisper jiwer librosa soundfile scipy pandas matplotlib seaborn tqdm pyyaml

step "import 自检"
python - <<'PY'
import importlib
mods=["torch","transformers","robosuite","libero","mujoco","faster_whisper","jiwer","librosa","soundfile","bitsandbytes","numpy","scipy","pandas","matplotlib"]
ok=[];bad=[]
for m in mods:
    try: importlib.import_module(m); ok.append(m)
    except Exception as e: bad.append(f"{m}: {type(e).__name__}: {str(e)[:120]}")
print("OK_IMPORTS:",ok); print("BAD_IMPORTS:",bad)
PY

step "DONE"
echo "INSTALL_STAGE1B_COMPLETE"
curl -s "$BARK/NoisyVoice/stage1b-install-done-check-log/?group=research" >/dev/null 2>&1 || true
