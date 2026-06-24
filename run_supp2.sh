#!/usr/bin/env bash
# 补充2(回应RQ3泛化质疑P9):弱ASR(base)扩到第二设置——Object/babble + Spatial/factory1。
# 与对应 large-v3 格按 task/episode/seed 配对。supp(large-v3细网格)跑完后再跑(共用GPU)。
set -uo pipefail
export MUJOCO_GL=egl HF_ENDPOINT=https://hf-mirror.com PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PROJ=/home/qyb/TongBu/IDEA_Noisy_Voice_Grasping
cd "$PROJ"; source /home/qyb/miniconda3/etc/profile.d/conda.sh; conda activate IDEA_Noisy_Voice_Grasping
BARK="https://api.day.app/YOUR_BARK_KEY"; OUT=results/full.jsonl; TASKS="0 1 2 3 4 5 6 7 8 9"

echo "===== base 弱ASR: Object/babble ====="
python run_experiment.py --task_suite libero_object --tasks $TASKS --n_episodes 5 --seeds 0 --asr base \
  --conditions clean_speech snr0 snrm5 snrm10 --noises babble --out $OUT
echo "===== base 弱ASR: Spatial/factory1 ====="
python run_experiment.py --task_suite libero_spatial --tasks $TASKS --n_episodes 5 --seeds 0 --asr base \
  --conditions clean_speech snr0 snrm5 snrm10 --noises factory1 --out $OUT
curl -s "$BARK/NoisyVoice/supp2-弱ASR第二设置跑完/?group=research" >/dev/null 2>&1 || true
echo "SUPP2_RUN_COMPLETE"
