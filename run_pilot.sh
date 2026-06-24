#!/usr/bin/env bash
# Pilot 一键：段B(OpenVLA)+stage2(TTS) 通过后跑。先 micro(tasks0, n2) 验整链，再铺 pilot(tasks0-2, n10)。
# 跑法：bash run_pilot.sh micro   或   bash run_pilot.sh pilot
set -uo pipefail
export MUJOCO_GL=egl HF_ENDPOINT=https://hf-mirror.com
PROJ=/home/qyb/TongBu/IDEA_Noisy_Voice_Grasping
cd "$PROJ"
source /home/qyb/miniconda3/etc/profile.d/conda.sh
conda activate IDEA_Noisy_Voice_Grasping
BARK="https://api.day.app/YOUR_BARK_KEY"
MODE="${1:-micro}"
# 跨拐点的条件集：上界 text_oracle，clean语音地板，0→-15dB 主曲线(过拐点)，random/empty 下界
CONDS="text_oracle clean_speech snr0 snrm5 snrm10 snrm15 random_text empty"
NOISE=factory1   # 车间噪声(on-theme)

if [ "$MODE" = "micro" ]; then
  echo "== MICRO: tasks 0, n_episodes 2, 全条件 =="
  python run_experiment.py --task_suite libero_spatial --tasks 0 --n_episodes 2 --seeds 0 \
    --conditions $CONDS --noise_name $NOISE --out results/micro.jsonl
  python analyze.py results/micro.jsonl
  curl -s "$BARK/NoisyVoice/pilot-micro-done/?group=research" >/dev/null 2>&1 || true
else
  echo "== PILOT: tasks 0 1 2, n_episodes 10, 全条件 =="
  python run_experiment.py --task_suite libero_spatial --tasks 0 1 2 --n_episodes 10 --seeds 0 \
    --conditions $CONDS --noise_name $NOISE --out results/pilot.jsonl
  python analyze.py results/pilot.jsonl
  curl -s "$BARK/NoisyVoice/pilot-done-check-REPORT/?group=research" >/dev/null 2>&1 || true
fi
echo "PILOT_${MODE}_COMPLETE"
