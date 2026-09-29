#!/usr/bin/env bash
# Resumable transfer of the pinned 61,135-pair UltraFeedback train shard.
set -euo pipefail
root=/mnt/shared-storage-user/account/rsi/ai4ai-assets/ultrafeedback/data
file=train_prefs-00000-of-00001.parquet
expected=0f951ca4502001d31f3e4c70716ae51d20e4ce4f847d12b6a6695a40d4d353a8
url=https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/resolve/3949bf5f8c17c394422ccfab0c31ea9c20bdeb85/data/${file}
proxy=${AI4AI_HTTP_PROXY:-http://127.0.0.1:3129}
mkdir -p "$root"
if test -f "$root/$file" && echo "$expected  $root/$file" | sha256sum -c -; then
  exit 0
fi
curl --fail --location --continue-at - --retry 20 --retry-all-errors \
  --retry-delay 5 --connect-timeout 30 --max-time 3600 \
  --proxy "$proxy" --output "$root/$file.part" "$url"
echo "$expected  $root/$file.part" | sha256sum -c -
mv "$root/$file.part" "$root/$file"
