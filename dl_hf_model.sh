#!/usr/bin/env bash
# 通用 HF 模型下载器：走代理、从 tree API 取权威文件大小、大文件并行、断点续传到精确字节。
# 用法：bash dl_hf_model.sh <repo> <dest_dir>
set -uo pipefail
PROXY=http://127.0.0.1:7890
REPO="$1"; DST="$2"
BASE="https://huggingface.co/$REPO/resolve/main"
BARK="https://api.day.app/YOUR_BARK_KEY"
mkdir -p "$DST"; cd "$DST"

declare -A SZ
while read -r path size; do
  [ -n "$path" ] && [ -n "$size" ] && [ "$size" != "None" ] && SZ["$path"]=$size
done < <(curl -s --max-time 40 -x "$PROXY" "https://huggingface.co/api/models/$REPO/tree/main?recursive=1" \
  | python3 -c "import sys,json
d=json.load(sys.stdin)
for f in d:
    if f.get('type')=='file':
        print(f['path'], (f.get('lfs') or {}).get('size') or f.get('size'))")
[ "${#SZ[@]}" -gt 0 ] || { echo "NO_FILELIST for $REPO"; exit 1; }
echo "文件数 ${#SZ[@]}"

dl_one(){
  local f="$1" exp="$2" have
  mkdir -p "$(dirname "$f")"
  for t in $(seq 1 80); do
    have=$(stat -c%s "$f" 2>/dev/null || echo 0)
    [ "$have" -ge "$exp" ] && { echo "DONE $f ($have)"; return 0; }
    curl -sL -x "$PROXY" -C - -o "$f" "$BASE/$f" || true
    sleep 2
  done
  echo "GIVEUP $f ($(stat -c%s "$f" 2>/dev/null)/$exp)"; return 1
}

# 大文件(>500MB)并行，小文件顺序
for f in "${!SZ[@]}"; do
  if [ "${SZ[$f]}" -gt 500000000 ]; then dl_one "$f" "${SZ[$f]}" & else dl_one "$f" "${SZ[$f]}"; fi
done
wait

ok=1
for f in "${!SZ[@]}"; do
  have=$(stat -c%s "$f" 2>/dev/null || echo 0)
  [ "$have" -ge "${SZ[$f]}" ] || { echo "SHORT $f ($have/${SZ[$f]})"; ok=0; }
done
if [ "$ok" = 1 ]; then echo "DL_MODEL_DONE $REPO"; curl -s "$BARK/NoisyVoice/$(basename $DST)-下完整/?group=research" >/dev/null 2>&1 || true
else echo "DL_MODEL_INCOMPLETE $REPO"; curl -s "$BARK/NoisyVoice/$(basename $DST)-不全重试/?group=research" >/dev/null 2>&1 || true; fi
