# Reproducing the results

This directory holds the evaluation scripts for TTS:

- [One request at a time (batch size 1)](#one-request-at-a-time-batch-size-1):
  acceptance length and throughput of full-weight TTS against the frozen
  speculator.
- [Batched serving](#batched-serving): the benchmark harness for per-request
  LoRA adapters, the raw per-cell results behind the paper's batched-serving
  tables, and the script that turns those results into the tables.

Both use the same eight benchmarks and prompts. Render the prompts once per
target model (GPQA is gated: request access on the Hub and
`huggingface-cli login` first). Files go to `experiments/tts/prompts/`:

```bash
python experiments/tts/render_prompts.py                # every model below
python experiments/tts/render_prompts.py qwen3-8b       # one model
```

Benchmark keys: `aime2024`, `aime2025`, `gpqa_diamond`, `lcb_hard`,
`math500_hard`, `theoremqa`, `olympiadbench_math`, `olympiadbench_physics`.
The problem-set filters (for example MATH-500 level 5 only, LiveCodeBench hard
only, text-only OlympiadBench) are in `benchmarks.py`.

## One request at a time (batch size 1)

`run_bs1.py` serves the first 32 problems of each benchmark (all 30 for AIME)
one request at a time, once with the frozen speculator (`baseline`) and once
per TTS update stride (`tts_s<K>`: one update every `K` rounds). Full-weight
TTS restores the pretrained speculator when each request starts, so requests
are independent. Each arm gets its own server.

Its model table (`MODELS`) gives each target model a default speculator and
the drafts available for it:

| Model key | Target model | DFlash speculator | EAGLE-3 speculator | GPUs |
|---|---|---|---|---|
| `qwen3-4b` | `Qwen/Qwen3-4B` | `z-lab/Qwen3-4B-DFlash-b16` (default) | | 1 |
| `qwen3-8b` | `Qwen/Qwen3-8B` | `z-lab/Qwen3-8B-DFlash-b16` (default) | `AngelSlim/Qwen3-8B_eagle3` | 1 |
| `qwen3.5-122b` | `Qwen/Qwen3.5-122B-A10B` | `z-lab/Qwen3.5-122B-A10B-DFlash` (default) | | 8 |

`--speculator dflash|eagle3` picks the speculator, `--draft` points at any
other draft of that type (an EAGLE-3 draft must be one SGLang v0.5.12 can
load), and `--target`, `--tp` and `--gpus` override the rest. DFlash drafts a
16-token block; EAGLE-3 drafts a chain of 9 tokens (top-k 1).

```bash
# Acceptance length: frozen speculator vs TTS with an update every round,
# on Qwen3-4B, Qwen3-8B (1 GPU each) and Qwen3.5-122B-A10B (8 GPUs).
experiments/tts/scripts/run_bs1_al.sh
experiments/tts/scripts/run_bs1_al.sh qwen3-8b:eagle3            # EAGLE-3
GPUS=3 PORT=31302 experiments/tts/scripts/run_bs1_al.sh qwen3-4b  # another GPU

# Throughput across update strides 20, 10, 5, 2 and 1 on Qwen3.5-122B-A10B.
experiments/tts/scripts/run_bs1_throughput.sh
experiments/tts/scripts/run_bs1_throughput.sh aime2024 lcb_hard   # some benchmarks
MODEL=qwen3-8b SPECULATOR=eagle3 GPUS=0 experiments/tts/scripts/run_bs1_throughput.sh

# The table of a run (also printed when a script finishes).
python experiments/tts/run_bs1.py --model qwen3-8b \
    --out-dir experiments/tts/runs/bs1_al --summary
```

Results go to `runs/bs1_al/` and `runs/bs1_throughput/`, one directory per
model and speculator with one JSONL file per benchmark and arm. Every request
is recorded as soon as it finishes (completion tokens, verify rounds,
acceptance length, latency, throughput, finish reason) or fails (the error),
and a restart skips the requests already recorded; delete a failed request's
line to retry it. The summary counts requests per cell and reports failures.
`ARMS`, `NUM_PROMPTS` and `PORT` override the scripts' defaults; set `GPUS`
only for models of one TP size.

Protocol:

- **Decoding:** temperature 0, up to 32,768 new tokens, natural stopping,
  thinking enabled in the chat template.
- **TTS:** full-weight updates, learning rate 1e-5, the `lk` loss
  (`--tts-loss kl` for the KL loss), one Adam step per update. The optimizer
  state is FP32 while the served weights stay BF16.
- **Acceptance length** is completion tokens per verify round (the bonus token
  included), averaged over requests. **Throughput** is completion tokens over
  wall time, summed over requests; it includes prefill.
- **Serving:** the radix cache is off, and both arms use the same memory
  fraction so that the KV pool is the same (DFlash 0.75, leaving room for the
  speculator's optimizer state; EAGLE-3 0.6). DFlash runs with
  `--enable-deterministic-inference`; Qwen3.5-122B-A10B also uses
  `--mamba-ssm-dtype bfloat16`. The settings per speculator are in
  `SPECULATORS` in `run_bs1.py`, matching `examples/tts/launch_*.sh`.

## Batched serving

| Suite | Target model | Speculator | TTS stride |
|---|---|---|---|
| `dflash_qwen3.6-27b` | `Qwen/Qwen3.6-27B` | `z-lab/Qwen3.6-27B-DFlash` | 24 |
| `dflash_qwen3.5-122b` | `Qwen/Qwen3.5-122B-A10B` | `z-lab/Qwen3.5-122B-A10B-DFlash` | 10 |

Each suite is 8 benchmarks × 4 batch sizes (8, 16, 32, 64) × 2 arms (the
frozen speculator, and the speculator with per-request LoRA TTS): 64 cells
per suite, 128 in total.

### Rebuild the tables from the shipped results

No GPU needed:

```bash
python experiments/tts/make_tables.py                    # throughput, Markdown
python experiments/tts/make_tables.py --metric al        # acceptance length
python experiments/tts/make_tables.py --format latex --suite dflash_qwen3.6-27b
```

`results/<suite>/<benchmark>.jsonl` has one JSON record per cell with the
aggregate numbers (`agg_tok_s`, `mean_al`, wall time, token counts, memory
fraction) and a `per_request` list (completion tokens, verify rounds,
acceptance length and finish reason for every request). No prompts or model
outputs are stored.

### Protocol

- **Serving:** tensor parallelism over 4 GPUs, deterministic inference
  (`--enable-deterministic-inference`) for both arms.
- **Load:** a cell runs N = max(2 × batch size, 32) requests (32, 32, 64, 128)
  with `batch size` requests in flight. Prompts are cycled when a benchmark
  has fewer than N problems.
- **Decoding:** temperature 0, up to 32,768 new tokens, natural stopping.
  Thinking / high reasoning effort is enabled in the chat template.
- **Throughput** is completed tokens divided by the wall time of the load.
  **Acceptance length** is completion tokens per verify round, averaged over
  requests.
- **Loss:** `kl` with lambda 0.9. The server's default is `lk`, so the harness
  passes `--speculative-tts-loss kl` (`run_dflash_cells.py --tts-loss`).
- **TTS:** rank-16 LoRA adapters (alpha 32) on the DFlash speculator's
  attention query/output and MLP projections, learning rate 1e-4, one adapter
  slot per in-flight request, 16-token block. Updates run asynchronously on a
  side CUDA stream every `S` rounds with delayed adapter publication; `S = 24`
  for the 27B target and `S = 10` for the 122B target.

### Run it yourself

The paper runs used a node with 8× NVIDIA RTX PRO 6000 Blackwell (96 GB), so
two 4-GPU lanes can run side by side. On that hardware one benchmark (all
eight cells) takes 3 to 10 hours on a 4-GPU lane, and a full suite takes
about 40 hours (27B) or 52 hours (122B), not counting model download and the
first, cold model load.

```bash
# 1. Install this repository (from the repo root).
pip install -e "python[all]"

# 2. One-time: enlarge FlashInfer's plan workspace (needed for bs=64 DFlash).
python experiments/tts/scripts/patch_flashinfer.py

# 3. Render and freeze the prompts (GPQA is gated: request access on the Hub
#    and `huggingface-cli login` first). Writes experiments/tts/prompts/.
python experiments/tts/render_prompts.py

# 4. Run a suite. Each script takes an optional list of benchmarks and can be
#    restarted; finished cells are skipped. Output goes to experiments/tts/runs/.
GPUS=0,1,2,3 PORT=31201 experiments/tts/scripts/run_qwen27b_dflash.sh aime2024
GPUS=4,5,6,7 PORT=31202 experiments/tts/scripts/run_qwen122b_dflash.sh aime2024

# 5. Tabulate your runs.
python experiments/tts/make_tables.py --results experiments/tts/runs
```

### Notes on the shipped results

- **Wall-capped cells.** Two baseline cells (Qwen3.5-122B at batch size 64 on
  LiveCodeBench and OlympiadBench-Math) hit the 2.5-hour per-cell cap before
  all 128 requests finished. They are recorded with `"status": "partial"`;
  throughput and acceptance length are computed over the requests that
  completed. `make_tables.py` marks them with `*`.
- **Memory fraction.** `--mem-fraction-static` is 0.86 by default. Cells that
  ran out of memory at startup were retried at a lower fraction, which only
  shrinks the KV-cache pool; the value each cell ran with is in its record
  (`mem_fraction`).
- **Batch-size-64 settings on the 122B target.** The TTS cells at batch size
  64 additionally use `--chunked-prefill-size 4096`, a 2 GB FlashInfer
  workspace and one request per update replay chunk
  (`scripts/run_qwen122b_dflash.sh`). The baseline cells at that batch size
  ran with the default settings. Prompts here are shorter than 4,096 tokens,
  so the chunk size does not split any single prompt.
- **Outputs are not bit-reproducible.** Because of floating-point
  non-determinism the same prompt can produce different text across runs and
  across the two arms (see the note in the top-level README), so the tables
  compare aggregates over the same prompt set.
- **Rounding.** Tables are built from the recorded two-decimal throughput,
  rounded half up to one decimal.

## Files

| File | Purpose |
|---|---|
| `benchmarks.py` | Dataset loaders and prompt wording for the eight benchmarks. |
| `render_prompts.py` | Renders prompts once per target model and freezes them to JSON. |
| `run_bs1.py` | Batch size 1: frozen speculator and full-weight TTS arms (one server per arm), with the model table. |
| `scripts/run_bs1_al.sh`, `scripts/run_bs1_throughput.sh` | Batch size 1: acceptance length, and throughput across update strides. |
| `run_dflash_cells.py` | Batched serving: a grid of DFlash cells (one server per cell, HTTP load). |
| `scripts/run_qwen*_dflash.sh` | Batched serving: the exact grids and settings used for each suite. |
| `scripts/patch_flashinfer.py` | The FlashInfer workspace fix described above. |
| `make_tables.py` | Builds the paper's batched-serving tables from result records. |
| `results/` | The raw results behind the paper's batched-serving tables. |
