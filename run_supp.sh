#!/usr/bin/env bash
# 补充真实数据(回应对抗审稿):①密化SNR网格定位拐点(加-3/-7);②object噪声补到n=50(原停在~29)。
# 两套件×factory1/babble×large-v3。写同一 full.jsonl,可续跑(去重含task_suite/noise/asr)。
set -uo pipefail
export MUJOCO_GL=egl HF_ENDPOINT=https://hf-mirror.com PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PROJ=/home/qyb/TongBu/IDEA_Noisy_Voice_Grasping
cd "$PROJ"; source /home/qyb/miniconda3/etc/profile.d/conda.sh; conda activate IDEA_Noisy_Voice_Grasping
BARK="https://api.day.app/YOUR_BARK_KEY"; OUT=results/full.jsonl; TASKS="0 1 2 3 4 5 6 7 8 9"

for suite in libero_spatial libero_object; do
  echo "===== $suite : 密化网格 -3/-7 + 补齐 0/-5/-10 到 n=50 ====="
  python run_experiment.py --task_suite $suite --tasks $TASKS --n_episodes 5 --seeds 0 \
    --conditions snr0 snrm3 snrm5 snrm7 snrm10 --noises factory1 babble --out $OUT
  curl -s "$BARK/NoisyVoice/supp-$suite-完成/?group=research" >/dev/null 2>&1 || true
done
python analyze.py $OUT >/dev/null 2>&1 || true
curl -s "$BARK/NoisyVoice/补充数据全跑完-看REPORT/?group=research" >/dev/null 2>&1 || true
echo "SUPP_RUN_COMPLETE"
