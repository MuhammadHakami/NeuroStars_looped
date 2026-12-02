#!/usr/bin/env bash
# ONE COMMAND to collect everything training needs (public sources, pinned revisions):
#   1. R2R-CE train episodes (Datawhale/VLNCE_data) -> paired with HA-R2R TRAIN texts
#      -> $W/repro/pairs_train.json  (checked against the file that trained the submitted adapter)
#   2. the frozen base LLM of the rewriter, Qwen2.5-3B-Instruct  -> $QWEN_DIR
#   3. the frozen navigator, PanoVLN                                -> $PANO_DIR (inference only)
# Usage: repro/collect_data.sh        (files already present with the right hash are kept)
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO"
fetch() {  # fetch REPO_TYPE_PREFIX REPO REV FILE DEST [SHA256]
  local url="https://huggingface.co/$1$2/resolve/$3/$4"
  if [ -s "$5" ] && { [ -z "${6:-}" ] || echo "$6  $5" | sha256sum -c --quiet - 2>/dev/null; }; then return; fi
  mkdir -p "$(dirname "$5")"; curl -sfL --retry 5 -o "$5.part" "$url"; mv "$5.part" "$5"
  [ -z "${6:-}" ] || echo "$6  $5" | sha256sum -c --quiet -
}
mkdir -p "$W/repro"
echo "[1/3] training pairs"
HA_TRAIN=$DATA_ROOT/HA-R2R/train/train.json.gz          # the challenge's HA-R2R TRAIN split
if ! echo "$HA_TRAIN_SHA256  $HA_TRAIN" | sha256sum -c --quiet - 2>/dev/null; then
  HA_TRAIN=$W/repro/ha_r2r_train.json.gz
  fetch datasets/ "$HA_REPO" "$HA_REV" HA-R2R/train/train.json.gz "$HA_TRAIN" "$HA_TRAIN_SHA256"
fi
fetch datasets/ "$R2R_REPO" "$R2R_REV" "$R2R_FILE" "$W/repro/r2r_train.json.gz" "$R2R_SHA256"
$PY scripts/collect_rewriter_pairs.py "$HA_TRAIN" "$W/repro/r2r_train.json.gz" "$W/repro/pairs_train.json"
echo "$PAIRS_SHA256  $W/repro/pairs_train.json" | sha256sum -c -

echo "[2/3] rewriter base model $QWEN_REPO@$QWEN_REV"
for f in config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json \
         model.safetensors.index.json; do fetch "" "$QWEN_REPO" "$QWEN_REV" $f "$QWEN_DIR/$f"; done
fetch "" "$QWEN_REPO" "$QWEN_REV" model-00001-of-00002.safetensors "$QWEN_DIR/model-00001-of-00002.safetensors" \
      67347b23fb4165b652eb6611f5e1f2a06dfcddba8e909df1b2b0b1857bee06c2
fetch "" "$QWEN_REPO" "$QWEN_REV" model-00002-of-00002.safetensors "$QWEN_DIR/model-00002-of-00002.safetensors" \
      a40d941d0e7e0b966ad8b62bb6d6b7c88cce1299197b599d9d0a4ce59aabfc1d

echo "[3/3] navigator $PANO_REPO@$PANO_REV"
for f in chat_template.jinja config.json generation_config.json processor_config.json tokenizer_config.json; do
  fetch "" "$PANO_REPO" "$PANO_REV" $f "$PANO_DIR/$f"; done
fetch "" "$PANO_REPO" "$PANO_REV" tokenizer.json "$PANO_DIR/tokenizer.json" \
      87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4
fetch "" "$PANO_REPO" "$PANO_REV" model.safetensors "$PANO_DIR/model.safetensors" \
      995b7c8252e6848588221cb37f84f1b5b63296326a2244efc905b236d257f7e6
[ -d "$W/src/PanoVLN/.git" ] || git clone -q "$PANO_SRC" "$W/src/PanoVLN"
git -C "$W/src/PanoVLN" checkout -q "$PANO_SRC_REV"
if [ ! -d "$HAVLN_SRC/agent/VLN-CE" ]; then          # upstream VLN-CE baseline modules used by the runner
  mkdir -p "$HAVLN_SRC"; curl -sfL "$HAVLN_SRC_REPO/archive/$HAVLN_SRC_REV.tar.gz" | tar -xz --strip-components=1 -C "$HAVLN_SRC"
fi
echo "collect_data: done"
