#!/bin/bash
# Batch size 1: acceptance length of full-weight TTS against the frozen
# speculator, with an update every round (stride 1).
#
#   experiments/tts/scripts/run_bs1_al.sh [model[:speculator] ...]
#   GPUS=0 PORT=31301 experiments/tts/scripts/run_bs1_al.sh qwen3-8b:eagle3
#
# Default: qwen3-4b, qwen3-8b and qwen3.5-122b, in that order, each with its
# default speculator from run_bs1.py (DFlash). Append :eagle3 or :dflash to
# pick the speculator. GPUS is one GPU id per TP rank (default 0..tp-1: one GPU
# for the Qwen3 models, eight for Qwen3.5-122B); set it only with models of one
# TP size. Requests already recorded are skipped, so the script can be
# restarted.
set -u
TTS_DIR=$(dirname "$(dirname "$(readlink -f "$0")")")
: "${PORT:=31301}"
: "${NUM_PROMPTS:=32}"          # first N problems of each benchmark
: "${ARMS:=baseline,tts_s1}"
: "${RUNS:=$TTS_DIR/runs/bs1_al}"
MODELS=${*:-qwen3-4b qwen3-8b qwen3.5-122b}
mkdir -p "$RUNS"

for ITEM in $MODELS; do
  MODEL=${ITEM%%:*}
  ARGS=(--model "$MODEL" --port "$PORT" --arms "$ARMS" --num-prompts "$NUM_PROMPTS" --out-dir "$RUNS")
  [ "$ITEM" != "$MODEL" ] && ARGS+=(--speculator "${ITEM#*:}")
  [ -n "${GPUS:-}" ] && ARGS+=(--gpus "$GPUS")
  python "$TTS_DIR/run_bs1.py" "${ARGS[@]}" >> "$RUNS/${ITEM/:/_}.driver.log" 2>&1
  python "$TTS_DIR/run_bs1.py" "${ARGS[@]}" --summary
done
