"""Single-request (batch size 1) benchmark for full-weight TTS.

Serves the first N problems of each benchmark one request at a time, with the
frozen speculator and with full-weight TTS, and records acceptance length and
throughput per request. TTS updates the speculator's own weights while a
response is generated and restores the pretrained weights when the next
request starts, so requests are independent.

One server per arm:

    launch server -> wait until healthy -> warm up -> requests -> kill -> drain GPUs

Arms:
  baseline   the frozen speculator.
  tts_s<K>   full-weight TTS with update stride K (one update every K rounds).

Decoding is greedy with a 32768-token cap and natural stopping. Every request
is appended to <out-dir>/<model>_<speculator>/<benchmark>__<arm>.jsonl as soon
as it finishes, or fails; a restart skips the requests already recorded (delete
a failed request's line to retry it).

Example (acceptance length on Qwen3-8B with its default speculator, DFlash):

    python experiments/tts/run_bs1.py --model qwen3-8b --gpus 0 --port 31301 \
        --arms baseline,tts_s1 --out-dir experiments/tts/runs/bs1_al

The same with the EAGLE-3 speculator:

    python experiments/tts/run_bs1.py --model qwen3-8b --speculator eagle3 \
        --gpus 0 --port 31301 --arms baseline,tts_s1 \
        --out-dir experiments/tts/runs/bs1_al

Print the table of a finished run without launching anything:

    python experiments/tts/run_bs1.py --model qwen3-8b \
        --out-dir experiments/tts/runs/bs1_al --summary

See experiments/tts/README.md for the recipes.
"""
import argparse
import json
import os
import random
import signal
import string
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
BENCHMARKS = [
    "aime2024", "aime2025", "gpqa_diamond", "lcb_hard",
    "math500_hard", "olympiadbench_math", "olympiadbench_physics", "theoremqa",
]

# Target models. `speculators` maps a speculator type to its draft model;
# `default` is the one used when --speculator is not given.
MODELS = {
    "qwen3-4b": {
        "target": "Qwen/Qwen3-4B",
        "tp": 1,
        "speculators": {"dflash": "z-lab/Qwen3-4B-DFlash-b16"},
        "default": "dflash",
    },
    "qwen3-8b": {
        "target": "Qwen/Qwen3-8B",
        "tp": 1,
        "speculators": {
            "dflash": "z-lab/Qwen3-8B-DFlash-b16",
            "eagle3": "AngelSlim/Qwen3-8B_eagle3",
        },
        "default": "dflash",
    },
    "qwen3.5-122b": {
        "target": "Qwen/Qwen3.5-122B-A10B",
        "tp": 8,
        "speculators": {"dflash": "z-lab/Qwen3.5-122B-A10B-DFlash"},
        "default": "dflash",
        # A hybrid (attention + state-space) target: BF16 recurrent state.
        "server_args": ["--mamba-ssm-dtype", "bfloat16"],
    },
}

# Speculator settings, as in examples/tts/launch_*.sh.
SPECULATORS = {
    "dflash": {
        "server_args": ["--speculative-algorithm", "DFLASH",
                        "--enable-deterministic-inference"],
        # The speculator's optimizer state lives outside the KV cache pool.
        "mem_fraction": 0.75,
        "tts_args": ["--speculative-dflash-tts-enable"],
        "lr_flag": "--speculative-dflash-tts-lr",
        "freq_flag": "--speculative-dflash-tts-freq",
    },
    "eagle3": {
        "server_args": ["--speculative-algorithm", "EAGLE3",
                        "--speculative-num-steps", "9",
                        "--speculative-eagle-topk", "1",
                        "--speculative-num-draft-tokens", "10"],
        "mem_fraction": 0.6,
        "tts_args": ["--speculative-eagle-tts-enable",
                     "--speculative-eagle-tts-mode", "full"],
        "lr_flag": "--speculative-eagle-tts-lr",
        "freq_flag": "--speculative-eagle-tts-freq",
    },
}

STARTUP_TIMEOUT = 45 * 60
DRAIN_MB = 2000


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def arm_stride(arm):
    """TTS update stride for an arm name: 'tts_s<K>' -> K, 'baseline' -> None."""
    if arm == "baseline":
        return None
    if arm.startswith("tts_s") and arm[len("tts_s"):].isdigit():
        return int(arm[len("tts_s"):])
    raise ValueError(f"unknown arm {arm!r}; use 'baseline' or 'tts_s<K>'")


def http_json(url, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gpu_used_mb(gpu_ids):
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=60).stdout
    used = dict(tuple(int(x) for x in line.split(","))
                for line in out.strip().splitlines())
    return [used.get(g, 0) for g in gpu_ids]


def results_path(args, bench, arm):
    return os.path.join(args.run_dir, f"{bench}__{arm}.jsonl")


def read_records(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_prompts(args, bench):
    path = os.path.join(args.prompts_dir, f"{bench}__{args.model}.json")
    if not os.path.exists(path):
        raise SystemExit(
            f"{path} not found. Render it first: "
            f"python experiments/tts/render_prompts.py {args.model}")
    with open(path) as f:
        return json.load(f)[: args.num_prompts]


class Server:
    def __init__(self, args, arm):
        self.args = args
        self.arm = arm
        os.makedirs(os.path.join(args.run_dir, "logs"), exist_ok=True)
        self.log_path = os.path.join(args.run_dir, "logs", f"server_{arm}.log")
        self.proc = None

    def cmd(self):
        a, spec = self.args, SPECULATORS[self.args.speculator]
        cmd = [
            sys.executable, "-m", "sglang.launch_server",
            "--model-path", a.target,
            "--speculative-draft-model-path", a.draft,
            "--tp", str(a.tp), "--port", str(a.port),
            "--max-running-requests", "1",
            "--mem-fraction-static", f"{a.mem_fraction:g}",
            "--context-length", "40960",
            "--disable-radix-cache", "--trust-remote-code",
            *spec["server_args"],
            *MODELS[a.model].get("server_args", []),
        ]
        stride = arm_stride(self.arm)
        if stride is not None:
            cmd += [*spec["tts_args"],
                    spec["lr_flag"], f"{a.tts_lr:g}",
                    spec["freq_flag"], str(stride),
                    "--speculative-tts-loss", a.tts_loss]
        return cmd + a.extra_server_args.split()

    def start(self):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, self.args.gpu_ids))
        # Deterministic inference uses a batch-invariant matmul, which can call
        # DeepGEMM. DeepGEMM has no kernels for some recent GPU architectures
        # (for example SM120); the Triton fallback is batch-invariant as well.
        env.setdefault("SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM", "0")
        self.log_f = open(self.log_path, "a")
        try:
            self.proc = subprocess.Popen(
                self.cmd(), stdout=self.log_f, stderr=subprocess.STDOUT,
                env=env, cwd=REPO, start_new_session=True)
        except Exception:
            self.log_f.close()
            raise
        log(f"{self.arm}: server pid {self.proc.pid}, log {self.log_path}")
        t0 = time.time()
        url = f"http://127.0.0.1:{self.args.port}/health_generate"
        while time.time() - t0 < STARTUP_TIMEOUT:
            if self.proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(url, timeout=20) as r:
                    if r.status == 200:
                        log(f"{self.arm}: server ready in {time.time() - t0:.0f}s")
                        return True
            except Exception:
                pass
            time.sleep(5)
        return False

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        """SIGTERM, then SIGKILL, this server's process group; wait for GPUs."""
        if self.proc is None:
            return
        def killpg(sig):
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                pass

        killpg(signal.SIGTERM)
        t0 = time.time()
        while time.time() - t0 < 30 and self.proc.poll() is None:
            time.sleep(1)
        # The scheduler and TP workers are in the launcher's process group and
        # may outlive it.
        killpg(signal.SIGKILL)
        self.log_f.close()
        for _ in range(2):
            t0 = time.time()
            while time.time() - t0 < 300:
                if all(u < DRAIN_MB for u in gpu_used_mb(self.args.gpu_ids)):
                    return
                time.sleep(5)
            killpg(signal.SIGKILL)
        log(f"WARNING: GPUs not drained: {gpu_used_mb(self.args.gpu_ids)} MiB")


def generate(args, text, rid, max_new_tokens):
    t0 = time.time()
    out = http_json(
        f"http://127.0.0.1:{args.port}/generate",
        {"text": text, "rid": rid,
         "sampling_params": {"temperature": 0.0,
                             "max_new_tokens": max_new_tokens}},
        timeout=6 * 3600)
    latency = time.time() - t0
    mi = out["meta_info"]
    comp, verify_ct = mi["completion_tokens"], mi.get("spec_verify_ct")
    return {
        "completion_tokens": comp,
        "spec_verify_ct": verify_ct,
        "al": round(comp / verify_ct, 4) if verify_ct else None,
        "latency_s": round(latency, 2),
        "tok_s": round(comp / latency, 2),
        "finish_reason": (mi.get("finish_reason") or {}).get("type"),
    }


def run_arm(args, arm, todo):
    """Serve every (benchmark, prompt) in `todo` with one server."""
    server = Server(args, arm)
    try:
        if not server.start():
            log(f"{arm}: server failed to start; see {server.log_path}")
            return False
        # One short request, not recorded, so that the first measured request
        # does not pay for one-time setup (including the first TTS update).
        try:
            generate(args, todo[0][1]["formatted"], f"warmup-{arm}", 256)
        except Exception as e:
            log(f"{arm}: warm-up failed: {type(e).__name__}: {e}; "
                f"see {server.log_path}")
            return False
        for bench, p in todo:
            suffix = "".join(random.choices(string.ascii_lowercase, k=6))
            rid = f"{arm}-{bench}-{p['_idx']:04d}-{suffix}"
            rec = {"benchmark": bench, "prompt_idx": p["_idx"],
                   "problem_id": p.get("problem_id")}
            try:
                rec.update(generate(args, p["formatted"], rid, args.max_new_tokens))
                msg = (f"{rec['completion_tokens']} tokens, AL {rec['al']}, "
                       f"{rec['tok_s']} tok/s")
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
                msg = rec["error"]
                if not server.alive():
                    log(f"{arm} {bench} #{p['_idx']}: {msg}")
                    log(f"{arm}: server died; see {server.log_path}")
                    return False
                try:  # a timed-out request would otherwise keep running
                    http_json(f"http://127.0.0.1:{args.port}/abort_request",
                              {"rid": rid})
                except Exception:
                    pass
            with open(results_path(args, bench, arm), "a") as f:
                f.write(json.dumps(rec) + "\n")
            log(f"{arm} {bench} #{p['_idx']}: {msg}")
        return True
    finally:
        server.stop()


def summarize(args):
    """Markdown table: mean acceptance length and throughput per benchmark."""
    rows = []
    for bench in args.benchmarks:
        cells = []
        for arm in args.arms:
            recs = [r for r in read_records(results_path(args, bench, arm))
                    if r["prompt_idx"] < args.num_prompts]
            ok = [r for r in recs if r.get("al") is not None]
            if not ok:
                cells.append("-")
                continue
            al = sum(r["al"] for r in ok) / len(ok)
            tok_s = (sum(r["completion_tokens"] for r in ok)
                     / sum(r["latency_s"] for r in ok))
            n_err = len(recs) - len(ok)
            err = f", {n_err} failed" if n_err else ""
            cells.append(f"{al:.2f} / {tok_s:.1f} ({len(ok)}{err})")
        rows.append(f"| {bench} | " + " | ".join(cells) + " |")
    print(f"\n{args.target} with {args.speculator} ({args.draft}), batch size 1")
    print("Mean acceptance length / throughput (tokens/s) (requests)\n")
    print("| Benchmark | " + " | ".join(args.arms) + " |")
    print("|---|" + "---|" * len(args.arms))
    print("\n".join(rows))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS),
                    help="Target model; it also names the prompt files.")
    ap.add_argument("--speculator", choices=list(SPECULATORS), default=None,
                    help="Speculator type (default: the model's default in MODELS).")
    ap.add_argument("--draft", default=None,
                    help="Draft model path or id (default: the one in MODELS "
                         "for the chosen speculator).")
    ap.add_argument("--target", default=None,
                    help="Target model path or id (default: the one in MODELS).")
    ap.add_argument("--tp", type=int, default=None,
                    help="Tensor parallel size (default: the one in MODELS).")
    ap.add_argument("--gpus", default=None,
                    help="Comma list of GPU ids, one per TP rank (default: 0..tp-1).")
    ap.add_argument("--port", type=int, default=31301)
    ap.add_argument("--arms", default="baseline,tts_s1",
                    help="Comma list of 'baseline' and 'tts_s<K>' arms, run in order.")
    ap.add_argument("--benchmarks", default=",".join(BENCHMARKS),
                    help="Comma list of benchmark keys.")
    ap.add_argument("--num-prompts", type=int, default=32,
                    help="First N problems of each benchmark.")
    ap.add_argument("--max-new-tokens", type=int, default=32768)
    ap.add_argument("--tts-lr", type=float, default=1e-5,
                    help="Learning rate of the full-weight update.")
    ap.add_argument("--tts-loss", choices=["lk", "kl"], default="lk",
                    help="TTS loss (--speculative-tts-loss).")
    ap.add_argument("--mem-fraction", type=float, default=None,
                    help="--mem-fraction-static (default: per speculator).")
    ap.add_argument("--extra-server-args", default="",
                    help="Space-separated extra launch_server args. Use the "
                         "--extra-server-args=\"...\" form.")
    ap.add_argument("--prompts-dir", default=os.path.join(HERE, "prompts"),
                    help="Prompt JSON written by render_prompts.py.")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "runs", "bs1"),
                    help="Results go to <out-dir>/<model>_<speculator>/.")
    ap.add_argument("--summary", action="store_true",
                    help="Only print the table of the recorded results.")
    args = ap.parse_args()

    model = MODELS[args.model]
    args.speculator = args.speculator or model["default"]
    if args.draft is None:
        if args.speculator not in model["speculators"]:
            ap.error(f"{args.model} has no default {args.speculator} draft; "
                     "pass --draft")
        args.draft = model["speculators"][args.speculator]
    args.target = args.target or model["target"]
    args.tp = args.tp or model["tp"]
    args.gpu_ids = ([int(g) for g in args.gpus.split(",")] if args.gpus
                    else list(range(args.tp)))
    if len(args.gpu_ids) != args.tp:
        ap.error(f"--gpus lists {len(args.gpu_ids)} GPUs for --tp {args.tp}")
    if args.mem_fraction is None:
        args.mem_fraction = SPECULATORS[args.speculator]["mem_fraction"]
    args.arms = args.arms.split(",")
    for arm in args.arms:
        try:
            arm_stride(arm)
        except ValueError as e:
            ap.error(str(e))
    args.benchmarks = args.benchmarks.split(",")
    unknown = [b for b in args.benchmarks if b not in BENCHMARKS]
    if unknown:
        ap.error(f"unknown benchmark(s) {unknown}; choose from {BENCHMARKS}")
    args.run_dir = os.path.join(
        os.path.abspath(args.out_dir), f"{args.model}_{args.speculator}")
    os.makedirs(args.run_dir, exist_ok=True)

    if not args.summary:
        log(f"{args.target} + {args.speculator} ({args.draft}), tp {args.tp}, "
            f"gpus {args.gpu_ids}, arms {args.arms}, out {args.run_dir}")
        prompts = {b: load_prompts(args, b) for b in args.benchmarks}
        for arm in args.arms:
            todo = []
            for bench in args.benchmarks:
                done = {r["prompt_idx"]  # failed requests included
                        for r in read_records(results_path(args, bench, arm))}
                for i, p in enumerate(prompts[bench]):
                    if i not in done:
                        todo.append((bench, {**p, "_idx": i}))
            if not todo:
                log(f"{arm}: all requests recorded, skipping")
                continue
            log(f"{arm}: {len(todo)} requests to run")
            run_arm(args, arm, todo)
    summarize(args)


if __name__ == "__main__":
    main()
