#!/usr/bin/env bash
# 全量 RQ1/RQ2：双套件(spatial+object) × 10任务 × n10。
# 参考条件(oracle/clean/empty 确定性)只跑 seed0；噪声+random 跑 seed0/1/2 × factory1/babble。
# 全部写 results/full.jsonl，可续跑（去重键含 noise/asr）。约 2-3 晚。
set -uo pipefail
export MUJOCO_GL=egl HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # 抗显存碎片
PROJ=/home/qyb/TongBu/IDEA_Noisy_Voice_Grasping
cd "$PROJ"
source /home/qyb/miniconda3/etc/profile.d/conda.sh
conda activate IDEA_Noisy_Voice_Grasping
BARK="https://api.day.app/YOUR_BARK_KEY"
OUT=results/full.jsonl
TASKS="0 1 2 3 4 5 6 7 8 9"

for suite in libero_spatial libero_object; do
  echo "===== $suite : 参考条件(seed0) ====="
  python run_experiment.py --task_suite $suite --tasks $TASKS --n_episodes 10 --seeds 0 \
    --conditions text_oracle clean_speech empty --out $OUT
  curl -s "$BARK/NoisyVoice/full-$suite-refs完成/?group=research" >/dev/null 2>&1 || true

  echo "===== $suite : 噪声+random (seed0 × factory1/babble; n_ep=5→每格n=50已足够) ====="
  python run_experiment.py --task_suite $suite --tasks $TASKS --n_episodes 5 --seeds 0 \
    --conditions snr0 snrm5 snrm10 random_text --noises factory1 babble --out $OUT
  curl -s "$BARK/NoisyVoice/full-$suite-噪声完成/?group=research" >/dev/null 2>&1 || true
done

echo "===== 分析 ====="
python analyze.py $OUT
curl -s "$BARK/NoisyVoice/全量RQ1RQ2跑完-看REPORT/?group=research" >/dev/null 2>&1 || true
echo "FULL_RUN_COMPLETE"
