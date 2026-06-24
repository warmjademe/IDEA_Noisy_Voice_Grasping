#!/usr/bin/env bash
# X1 失败模式 instrumented 全量重放(两套件×两噪声×SNR{0,-3,-5,-7,-10}+oracle/clean, n=5/任务≈50/格)。
# 不改策略不重训,只多记物体/抓取状态。写 results/x1.jsonl,可续跑。约8-12h。
set -uo pipefail
export MUJOCO_GL=egl HF_ENDPOINT=https://hf-mirror.com PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PROJ=/home/qyb/TongBu/IDEA_Noisy_Voice_Grasping
cd "$PROJ"; source /home/qyb/miniconda3/etc/profile.d/conda.sh; conda activate IDEA_Noisy_Voice_Grasping
BARK="https://api.day.app/YOUR_BARK_KEY"; TASKS="0 1 2 3 4 5 6 7 8 9"
for suite in libero_spatial libero_object; do
  echo "===== X1 $suite ====="
  python x1_instrument.py --task_suite $suite --tasks $TASKS --n_episodes 5 \
    --conditions text_oracle clean_speech snr0 snrm3 snrm5 snrm7 snrm10 --noises factory1 babble \
    --out results/x1.jsonl
  curl -s "$BARK/NoisyVoice/X1-$suite-失败模式完成/?group=research" >/dev/null 2>&1 || true
done
curl -s "$BARK/NoisyVoice/X1全失败模式跑完/?group=research" >/dev/null 2>&1 || true
echo "X1_ALL_COMPLETE"
