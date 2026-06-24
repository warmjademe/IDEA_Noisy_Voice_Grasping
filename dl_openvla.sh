#!/usr/bin/env bash
# 走代理并行下 OpenVLA-7b-finetuned-libero-spatial 到本地目录，断点续传到精确字节数为止。
# 期望大小来自 HF tree API（权威），写死避免 HEAD 解析不可靠。可反复跑、幂等。
set -uo pipefail
PROXY=http://127.0.0.1:7890
REPO=openvla/openvla-7b-finetuned-libero-spatial
BASE="https://huggingface.co/$REPO/resolve/main"
DST=/home/qyb/TongBu/IDEA_Noisy_Voice_Grasping/models/openvla-libero-spatial
BARK="https://api.day.app/YOUR_BARK_KEY"
mkdir -p "$DST"; cd "$DST"

declare -A SZ=(
  [model-00001-of-00004.safetensors]=4925122448
  [model-00002-of-00004.safetensors]=4947392496
  [model-00003-of-00004.safetensors]=4947417456
  [model-00004-of-00004.safetensors]=262668432
)

echo "== 小文件 =="
for f in config.json dataset_statistics.json generation_config.json model.safetensors.index.json \
         added_tokens.json preprocessor_config.json special_tokens_map.json tokenizer.json \
         tokenizer.model tokenizer_config.json; do
  curl -sL -x "$PROXY" -C - -o "$f" "$BASE/$f" >/dev/null 2>&1 && echo "  ok $f" || echo "  FAIL $f"
done

dl_one(){
  local f="$1" exp="${SZ[$1]}" have
  for try in $(seq 1 80); do
    have=$(stat -c%s "$f" 2>/dev/null || echo 0)
    if [ "$have" -ge "$exp" ]; then echo "SHARD_DONE $f ($have/$exp)"; return 0; fi
    curl -sL -x "$PROXY" -C - -o "$f" "$BASE/$f" || true
    sleep 2
  done
  echo "SHARD_GIVEUP $f ($(stat -c%s "$f" 2>/dev/null)/$exp)"; return 1
}

echo "== 4 分片并行(续传到精确字节) =="
for f in "${!SZ[@]}"; do dl_one "$f" & done
wait

echo "== 最终校验 =="
ok=1
for f in "${!SZ[@]}"; do
  have=$(stat -c%s "$f" 2>/dev/null || echo 0); exp="${SZ[$f]}"
  printf "  %s  %s/%s  %s\n" "$f" "$have" "$exp" "$([ "$have" -ge "$exp" ] && echo OK || echo SHORT)"
  [ "$have" -ge "$exp" ] || ok=0
done
if [ "$ok" = 1 ]; then echo "DL_OPENVLA_DONE"; curl -s "$BARK/NoisyVoice/openvla-ckpt-15GB下完整/?group=research" >/dev/null 2>&1 || true
else echo "DL_OPENVLA_INCOMPLETE"; curl -s "$BARK/NoisyVoice/openvla-ckpt-仍不全重试/?group=research" >/dev/null 2>&1 || true; fi
