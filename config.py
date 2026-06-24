"""全局配置：路径、SNR 网格、随机种子、模型版本。改这里不改各脚本。
导入本模块即把 OpenVLA / LIBERO 仓库根加入 sys.path（二者 editable 安装的 finder
不能在任意目录解析 import，显式加 path 最稳）。"""
import os
import sys

# --- 路径（NAS 上的项目根；本机副本结构相同） ---
PROJ = os.environ.get("NVG_PROJ", "/home/qyb/TongBu/IDEA_Noisy_Voice_Grasping")

# OpenVLA 的 experiments/ 不是已安装包、LIBERO 的 editable finder 不全局生效，显式入 path
OPENVLA_ROOT = os.environ.get("OPENVLA_ROOT", os.path.join(PROJ, "openvla"))
LIBERO_ROOT = os.environ.get("LIBERO_ROOT", os.path.join(PROJ, "LIBERO"))
for _p in (OPENVLA_ROOT, LIBERO_ROOT):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
DATA = os.path.join(PROJ, "data")
NOISE_DIR = os.path.join(DATA, "noise")          # NOISEX-92 / MUSAN wav
TTS_OUT = os.path.join(DATA, "tts")              # 合成的干净语音
RESULTS = os.path.join(PROJ, "results")
FIGS = os.path.join(PROJ, "figs")

# --- 实验网格 ---
# clean = 不加噪；拐点在 -10dB 附近(WER诊断) → 网格跨负 dB
SNR_GRID_DB = ["clean", 10, 5, 0, -5, -10, -15]
SEEDS = [0, 1, 2]                                # 多次运行报 mean±std
N_EPISODES_PER_TASK = 10                         # pilot 用；全量再调

# --- 模型版本（带快照便于复现） ---
_ASR_LOCAL = os.path.join(PROJ, "models", "faster-whisper-large-v3")
ASR_MODEL = _ASR_LOCAL if os.path.isfile(os.path.join(_ASR_LOCAL, "model.bin")) else "large-v3"
# RQ3 弱 ASR 对照
_ASR_BASE = os.path.join(PROJ, "models", "faster-whisper-base")
ASR_MODEL_BASE = _ASR_BASE if os.path.isfile(os.path.join(_ASR_BASE, "model.bin")) else "base"
# whisper 放 CPU(int8)：CTranslate2 在 GPU 上会吃 ~8.8G 非 PyTorch 显存，与 OpenVLA bf16(14.4G)
# 一起把 24G 挤爆。ASR 只转 2-4 秒短音频，CPU int8 几秒即可，把整块 GPU 留给策略。
ASR_DEVICE = "cpu"
ASR_COMPUTE = "int8"
ASR_BEAM = 5
ASR_LANG = "en"

# OpenVLA LIBERO 微调 checkpoint：本地目录(走代理并行下到 models/)优先，否则回退 hub id
_VLA_LOCAL = os.path.join(PROJ, "models")
_VLA_HUB = {
    "libero_spatial": "openvla/openvla-7b-finetuned-libero-spatial",
    "libero_object":  "openvla/openvla-7b-finetuned-libero-object",
    "libero_goal":    "openvla/openvla-7b-finetuned-libero-goal",
    "libero_10":      "openvla/openvla-7b-finetuned-libero-10",
}
_VLA_LOCAL_NAME = {"libero_spatial": "openvla-libero-spatial",
                   "libero_object": "openvla-libero-object",
                   "libero_goal": "openvla-libero-goal",
                   "libero_10": "openvla-libero-10"}


def _resolve_ckpt(suite):
    d = os.path.join(_VLA_LOCAL, _VLA_LOCAL_NAME.get(suite, ""))
    if _VLA_LOCAL_NAME.get(suite) and os.path.isfile(os.path.join(d, "config.json")):
        return d
    return _VLA_HUB[suite]


OPENVLA_CKPT = {s: _resolve_ckpt(s) for s in _VLA_HUB}
# bf16 全精度加载（≈15GB，24G 4090 放得下；与论文报告精度一致、不掉点；绕开 4bit 的 dispatch 坑）
OPENVLA_LOAD_4BIT = False

# RQ3 复述确认闸门用的 ollama 模型（判断指令是否清晰可执行）
OLLAMA_GATE_MODEL = "qwen2.5:7b"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

# --- HF 镜像（NAS 直连 HF 不通） ---
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("MUJOCO_GL", "egl")

for d in (DATA, NOISE_DIR, TTS_OUT, RESULTS, FIGS):
    os.makedirs(d, exist_ok=True)
