#!/usr/bin/env bash
# 走代理预下 faster-whisper-large-v3 到本地目录。model.bin(3.09GB) 用 4 路 byte-range 并行加速。
set -uo pipefail
PROXY=http://127.0.0.1:7890
REPO=Systran/faster-whisper-large-v3
BASE="https://huggingface.co/$REPO/resolve/main"
DST=/home/qyb/TongBu/IDEA_Noisy_Voice_Grasping/models/faster-whisper-large-v3
BARK="https://api.day.app/YOUR_BARK_KEY"
mkdir -p "$DST"; cd "$DST"
BIN_SIZE=3087284237

echo "== 小文件 =="
for f in config.json preprocessor_config.json tokenizer.json vocabulary.json; do
  curl -sL -x "$PROXY" -C - -o "$f" "$BASE/$f" >/dev/null 2>&1 && echo "  ok $f" || echo "  FAIL $f"
done

echo "== model.bin 4 路 byte-range 并行 =="
PARTS=4; chunk=$((BIN_SIZE/PARTS))
for i in 0 1 2 3; do
  start=$((i*chunk)); end=$((start+chunk-1)); [ "$i" -eq 3 ] && end=$((BIN_SIZE-1))
  want=$((end-start+1))
  ( for try in $(seq 1 60); do
      have=$(stat -c%s "model.bin.part$i" 2>/dev/null || echo 0)
      [ "$have" -ge "$want" ] && { echo "PART$i DONE ($have/$want)"; break; }
      # 追加下载该 part 缺失的尾部
      curl -sL -x "$PROXY" --range $((start+have))-$end "$BASE/model.bin" >> "model.bin.part$i" 2>/dev/null || true
      sleep 2
    done ) &
done
wait

echo "== 合并 + 校验 =="
cat model.bin.part0 model.bin.part1 model.bin.part2 model.bin.part3 > model.bin
sz=$(stat -c%s model.bin 2>/dev/null || echo 0)
echo "model.bin 大小 $sz / $BIN_SIZE"
if [ "$sz" -eq "$BIN_SIZE" ]; then
  rm -f model.bin.part*; echo "DL_WHISPER_DONE"; curl -s "$BARK/NoisyVoice/whisper-下完整/?group=research" >/dev/null 2>&1 || true
else
  echo "DL_WHISPER_INCOMPLETE 需重跑"; curl -s "$BARK/NoisyVoice/whisper-不全/?group=research" >/dev/null 2>&1 || true
fi
