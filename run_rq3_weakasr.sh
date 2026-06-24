#!/usr/bin/env bash
# RQ3 缓解之二：弱 ASR 对照(whisper-base vs 主跑的 large-v3)。
# 缩规模：libero_object × factory1 × clean/snr0/snrm5/snrm10 × seed0，写同一 full.jsonl(asr=base 区分)。
# 主跑(run_full)完成后再跑(共用 GPU)。约 6h。
set -uo pipefail
export MUJOCO_GL=egl HF_ENDPOINT=https://hf-mirror.com
PROJ=/home/qyb/TongBu/IDEA_Noisy_Voice_Grasping
cd "$PROJ"
source /home/qyb/miniconda3/etc/profile.d/conda.sh
conda activate IDEA_Noisy_Voice_Grasping
BARK="https://api.day.app/YOUR_BARK_KEY"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python run_experiment.py --task_suite libero_object --tasks 0 1 2 3 4 5 6 7 8 9 \
  --n_episodes 5 --seeds 0 --asr base \
  --conditions clean_speech snr0 snrm5 snrm10 --noises factory1 --out results/full.jsonl
curl -s "$BARK/NoisyVoice/RQ3弱ASR跑完/?group=research" >/dev/null 2>&1 || true
echo "RQ3_WEAKASR_COMPLETE"
