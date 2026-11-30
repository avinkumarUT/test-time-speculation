#!/bin/bash
# Batch size 1: throughput and acceptance length of full-weight TTS across
# update strides, against the frozen speculator. Qwen3.5-122B-A10B with
# DFlash on 8 GPUs by default.
#
#   experiments/tts/scripts/run_bs1_throughput.sh [benchmark ...]
#   MODEL=qwen3-8b SPECULATOR=eagle3 GPUS=0 experiments/tts/scripts/run_bs1_throughput.sh
#
# MODEL and SPECULATOR select a row of the model table in run_bs1.py
# (SPECULATOR defaults to the model's default). GPUS is one GPU id per TP rank
# (default 0..tp-1). Each arm runs all benchmarks on one server. Requests
# already recorded are skipped, so the script can be restarted.
set -u
TTS_DIR=$(dirname "$(dirname "$(readlink -f "$0")")")
: "${MODEL:=qwen3.5-122b}"
: "${PORT:=31301}"
: "${NUM_PROMPTS:=32}"          # first N problems of each benchmark
: "${ARMS:=baseline,tts_s20,tts_s10,tts_s5,tts_s2,tts_s1}"
: "${RUNS:=$TTS_DIR/runs/bs1_throughput}"
BENCHES=${*:-aime2024 aime2025 gpqa_diamond lcb_hard math500_hard olympiadbench_math olympiadbench_physics theoremqa}
mkdir -p "$RUNS"

ARGS=(--model "$MODEL" --port "$PORT" --arms "$ARMS" --num-prompts "$NUM_PROMPTS" --out-dir "$RUNS"
      --benchmarks "${BENCHES// /,}")
[ -n "${SPECULATOR:-}" ] && ARGS+=(--speculator "$SPECULATOR")
[ -n "${GPUS:-}" ] && ARGS+=(--gpus "$GPUS")
python "$TTS_DIR/run_bs1.py" "${ARGS[@]}" >> "$RUNS/${MODEL}${SPECULATOR:+_$SPECULATOR}.driver.log" 2>&1
python "$TTS_DIR/run_bs1.py" "${ARGS[@]}" --summary
