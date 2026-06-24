#!/usr/bin/env bash
# Stage-2：装 TTS(Piper) 并下英语多口音 voice + 合成自检。段B(OpenVLA)通过后再跑（避免与其并发 pip 同环境）。
set -uo pipefail
export HF_ENDPOINT=https://hf-mirror.com
T="-i https://pypi.tuna.tsinghua.edu.cn/simple --retries 10 --timeout 120"
PROJ=/home/qyb/TongBu/IDEA_Noisy_Voice_Grasping
cd "$PROJ"
source /home/qyb/miniconda3/etc/profile.d/conda.sh
conda activate IDEA_Noisy_Voice_Grasping
BARK="https://api.day.app/YOUR_BARK_KEY"

echo "== 装 piper-tts (固定 1.2.0，匹配 tts_layer 的 synthesize API) =="
pip install $T "piper-tts==1.2.0" && echo ">>>OK piper-tts" || echo "!!!FAILED piper-tts"

echo "== 下 voice + 合成自检 =="
python - <<'PY' 2>&1 | grep -vE "TF-TRT|cuda_|cpu_feature|To enable|NUMA"
import os, numpy as np
import config, tts_layer as T, audio_layer as AL
vp = T.download_voices(os.path.join(config.DATA, "piper_voices"))
print("voices:", list(vp))
tts = T.TTS(vp)
wav = tts.synth("pick up the black bowl and place it on the plate", list(vp)[0])
print("synth ok, samples=", len(wav), "sr=16000 dur≈%.2fs" % (len(wav)/16000))
# 顺带验加噪+(可选)走 ASR 形状对得上
nb = AL.NoiseBank(config.NOISE_DIR)
noisy = AL.add_noise_at_snr(wav, nb.get(nb.names()[0]), 5.0, np.random.default_rng(0))
print("noise mix ok, noisy samples=", len(noisy), "noise banks=", nb.names())
print("TTS_STAGE2_OK")
PY
curl -s "$BARK/NoisyVoice/stage2-TTS-done/?group=research" >/dev/null 2>&1 || true
