"""Run one OpenEvolve agent search (one mode, one seed) and record everything we report about it.

    python agent/run_agent.py --mode seeded --seed 1                 # a real run: 20 iterations
    python agent/run_agent.py --mode seeded --seed 0 --iterations 3 --test   # a short test run

Modes:
  full    the agent starts from our naive kernel (agent/seed_naive.py, = human v0)
  seeded  the agent starts from our tuned kernel (agent/seed_human.py, = human v2 default)

Each iteration is ONE Gemini call and produces at most one timed candidate, so 20 iterations match
the autotuner's random search over 20 configs (the equal-budget rule).

Needs: GEMINI_API_KEY and FIB_DATASET_PATH in the environment (notebook Cells 2 and 3), a GPU.
This script never touches the GPU itself: each candidate is scored in its own process.

Writes:
  agent_runs/<mode>_seed<N>/                       OpenEvolve's own output (checkpoints, logs; not committed)
  results/<gpu>/agent/<mode>_seed<N>.json          the run summary (score, wall clock, calls, tokens)
  results/<gpu>/agent/<mode>_seed<N>_candidates.jsonl   every candidate's score, error and code
  kernels/ai/<mode>_seed<N>.py                     the best kernel found (benchmarked later by run_all.py)
With --test, results go to results/<gpu>/agent_test/ and nothing is copied into kernels/ai/.
"""

import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = {"full": "agent/seed_naive.py", "seeded": "agent/seed_human.py"}
STOP_AFTER_CONSECUTIVE_LLM_FAILURES = 3

# Parent-process log lines from OpenEvolve 0.4.1 that we read while it runs.
RE_USAGE = re.compile(r"LLM Token Usage \((?P<model>[^)]*)\): prompt_tokens=(?P<p>\d+), completion_tokens=(?P<c>\d+)")
RE_TOTAL = re.compile(r"Total LLM Token Usage \((?P<n>\d+) calls\).*prompt_tokens=(?P<p>\d+), completion_tokens=(?P<c>\d+)")
RE_ITER_ERROR = re.compile(r"Iteration (?P<it>\d+) error[^:]*: (?P<msg>.*)")
RE_ITER_OK = re.compile(r"Iteration \d+: Program \S+ \(parent: ")
QUOTA_WORDS = ("429", "resource_exhausted", "quota")


def gpu_info():
    """GPU name and folder tag WITHOUT initializing CUDA in this process (uses nvidia-smi)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        name = out[0].strip() if out else "cpu"
    except Exception:
        name = "cpu"
    return name, re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def platform_name():
    if os.path.isdir("/kaggle/working"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or os.path.isdir("/content"):
        return "colab"
    return "other"


def move_aside(path):
    """Never delete an earlier run's output: rename it with a timestamp instead."""
    if os.path.exists(path):
        stem, ext = os.path.splitext(path) if os.path.isfile(path) else (path, "")
        new = f"{stem}_prev{time.strftime('%Y%m%d_%H%M%S')}{ext}"
        os.rename(path, new)
        print(f"[run_agent] an earlier output existed; moved it to {os.path.relpath(new, REPO)}")


def write_run_config(base_cfg, out_dir, seed, iterations, model):
    import yaml

    with open(base_cfg) as f:
        cfg = yaml.safe_load(f)
    cfg["random_seed"] = seed
    cfg["max_iterations"] = iterations
    cfg["llm"]["models"] = [{"name": model, "weight": 1.0}]
    path = os.path.join(out_dir, "run_config.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True, width=120)
    return path


def estimate_tokens_from_checkpoints(out_dir):
    """Fallback only: ~4 characters per token over the prompts/responses OpenEvolve logged."""
    ckpts = sorted(glob.glob(os.path.join(out_dir, "checkpoints", "checkpoint_*")),
                   key=lambda p: int(p.rsplit("_", 1)[-1]))
    if not ckpts:
        return None, None
    p_chars = c_chars = 0
    for fp in glob.glob(os.path.join(ckpts[-1], "programs", "*.json")):
        with open(fp) as f:
            prompts = json.load(f).get("prompts") or {}
        for entry in prompts.values():
            p_chars += len(entry.get("system", "")) + len(entry.get("user", ""))
            c_chars += sum(len(r) for r in entry.get("responses", []))
    return p_chars // 4, c_chars // 4


def read_candidates(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=sorted(SEEDS), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--config", default="agent/config_flashlite.yaml")
    ap.add_argument("--test", action="store_true", help="short test run: don't copy into kernels/ai/")
    args = ap.parse_args()

    # ---- checks before spending any LLM calls
    problems = []
    if not os.environ.get("GEMINI_API_KEY"):
        problems.append("GEMINI_API_KEY is not set (run notebook Cell 3, or set os.environ['GEMINI_API_KEY'])")
    if not os.path.isdir(os.environ.get("FIB_DATASET_PATH", "")):
        problems.append("FIB_DATASET_PATH is not set to the dataset folder (run notebook Cell 2)")
    try:
        import openevolve  # noqa: F401
        import yaml  # noqa: F401
    except ImportError:
        problems.append("openevolve is not installed (pip install -r requirements.txt)")
    gpu, tag = gpu_info()
    if gpu == "cpu":
        problems.append("no NVIDIA GPU found (nvidia-smi failed)")
    if problems:
        sys.exit("[run_agent] cannot start:\n  - " + "\n  - ".join(problems))

    run_name = f"{args.mode}_seed{args.seed}"
    out_dir = os.path.join(REPO, "agent_runs", ("test_" if args.test else "") + run_name)
    res_dir = os.path.join(REPO, "results", tag, "agent_test" if args.test else "agent")
    cand_log = os.path.join(res_dir, f"{run_name}_candidates.jsonl")
    summary_path = os.path.join(res_dir, f"{run_name}.json")
    for p in (out_dir, cand_log, summary_path):
        move_aside(p)
    os.makedirs(out_dir)
    os.makedirs(res_dir, exist_ok=True)

    run_cfg = write_run_config(os.path.join(REPO, args.config), out_dir, args.seed, args.iterations, args.model)
    cmd = [sys.executable, "-m", "openevolve.cli", os.path.join(REPO, SEEDS[args.mode]),
           os.path.join(REPO, "agent", "evaluator.py"), "--config", run_cfg, "--output", out_dir,
           "--iterations", str(args.iterations)]
    env = dict(os.environ, GDN_AGENT_LOG=cand_log, PYTHONUNBUFFERED="1")

    print(f"[run_agent] {run_name}: {args.iterations} iterations of {args.model} on {gpu} ({platform_name()})")
    print(f"[run_agent] this uses up to {args.iterations} Gemini calls (plus retries if a call fails)")
    calls = failures = consecutive = 0
    p_tok = c_tok = 0
    total_line = None
    iter_errors = []
    aborted = None
    t0 = time.time()
    with open(os.path.join(out_dir, "openevolve_stdout.log"), "w") as logf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                cwd=REPO, env=env)
        for line in proc.stdout:
            sys.stdout.write(line)
            logf.write(line)
            if "Total LLM Token Usage" in line:
                m = RE_TOTAL.search(line)
                if m:
                    total_line = (int(m["n"]), int(m["p"]), int(m["c"]))
            elif "LLM Token Usage (" in line:
                calls += 1
                consecutive = 0
                m = RE_USAGE.search(line)
                if m:
                    p_tok += int(m["p"])
                    c_tok += int(m["c"])
            if RE_ITER_OK.search(line):
                consecutive = 0
            m = RE_ITER_ERROR.search(line)
            if m:
                iter_errors.append({"iteration": int(m["it"]), "error": m["msg"][:300]})
                if "LLM generation failed" not in m["msg"]:
                    consecutive = 0  # the call itself worked (e.g. the diff didn't apply)
                else:
                    failures += 1
                    consecutive += 1
                    is_quota = any(w in m["msg"].lower() for w in QUOTA_WORDS)
                    if (is_quota or consecutive >= STOP_AFTER_CONSECUTIVE_LLM_FAILURES) and aborted is None:
                        aborted = ("Gemini quota/rate limit reached" if is_quota else
                                   f"{consecutive} LLM calls in a row failed") + f": {m['msg'][:200]}"
                        print(f"\n[run_agent] STOPPING: {aborted}\n[run_agent] keeping the best kernel so far")
                        proc.send_signal(signal.SIGTERM)  # OpenEvolve shuts down gracefully on SIGTERM
        try:
            proc.wait(timeout=300)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    wall_s = time.time() - t0

    # ---- results from our own candidate log (same scores the agent saw)
    cands = read_candidates(cand_log)
    seed_entry, children = (cands[0], cands[1:]) if cands else (None, [])
    best_idx, best = None, None
    for i, c in enumerate(cands):
        if c.get("correct") and (best is None or c["combined_score"] > best["combined_score"]):
            best_idx, best = i, c
    progress, running = [], 0.0
    for c in cands:
        running = max(running, c["combined_score"] if c.get("correct") else 0.0)
        progress.append(round(running, 4))

    tokens_source = "measured (Gemini API usage field, per call)"
    if total_line:  # OpenEvolve's own end-of-run total covers every call
        calls, p_tok, c_tok = total_line
        tokens_source = "measured (Gemini API usage field, OpenEvolve run total)"
    elif calls == 0:
        p_est, c_est = estimate_tokens_from_checkpoints(out_dir)
        p_tok, c_tok = p_est or 0, c_est or 0
        tokens_source = "estimated (characters / 4 from logged prompts)" if p_est is not None else "unknown"

    kernel_path = None
    if best is not None and not args.test:
        os.makedirs(os.path.join(REPO, "kernels", "ai"), exist_ok=True)
        kernel_path = os.path.join(REPO, "kernels", "ai", f"{run_name}.py")
        move_aside(kernel_path)
        header = (f"# AI-generated kernel: OpenEvolve + {args.model}, mode={args.mode}, seed={args.seed}.\n"
                  f"# Best of {len(children)} candidates (candidate #{best_idx}, 0 = the seed program), "
                  f"combined_score={best['combined_score']:.4f} on {gpu}, {time.strftime('%Y-%m-%d')}.\n"
                  f"# Written by agent/run_agent.py; do not edit by hand.\n")
        with open(kernel_path, "w") as f:
            f.write(header + best["code"])

    summary = {
        "mode": args.mode, "seed": args.seed, "model": args.model, "iterations": args.iterations,
        "test_run": args.test, "gpu": gpu, "platform": platform_name(), "date": time.strftime("%Y-%m-%d %H:%M"),
        "wall_s": round(wall_s, 1), "aborted": aborted, "openevolve_exit_code": proc.returncode,
        "llm_calls": calls, "llm_failed_iterations": failures,
        "n_candidates": len(children), "n_correct": sum(1 for c in children if c.get("correct")),
        "candidate_stages": {s: sum(1 for c in children if c.get("stage") == s)
                             for s in sorted({c.get("stage") for c in children})},
        "seed_score": seed_entry["combined_score"] if seed_entry else None,
        "best_score": best["combined_score"] if best else 0.0, "best_candidate": best_idx,
        "improved_over_seed": bool(best and seed_entry and best_idx and best["combined_score"] > seed_entry["combined_score"]),
        "best_result": best["result"] if best else None,
        "prompt_tokens": p_tok, "completion_tokens": c_tok, "tokens_source": tokens_source,
        "progress_best_score": progress, "iteration_errors": iter_errors,
        "kernel_path": os.path.relpath(kernel_path, REPO) if kernel_path else None,
        "candidates_log": os.path.relpath(cand_log, REPO),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print(f"[run_agent] {run_name} done in {wall_s / 60:.1f} min" + (f"  (STOPPED EARLY: {aborted})" if aborted else ""))
    print(f"  LLM calls: {calls} ok, {failures} failed iterations   tokens: {p_tok} prompt + {c_tok} completion ({tokens_source})")
    print(f"  candidates: {summary['n_candidates']} evaluated, {summary['n_correct']} correct   stages: {summary['candidate_stages']}")
    print(f"  seed score: {summary['seed_score']}   best score: {summary['best_score']:.4f} (candidate #{best_idx})")
    print(f"  summary: {os.path.relpath(summary_path, REPO)}")
    if kernel_path:
        print(f"  best kernel: {os.path.relpath(kernel_path, REPO)}")
    elif args.test:
        print("  (test run: nothing copied into kernels/ai/)")
    else:
        print("  WARNING: no correct candidate at all; nothing copied into kernels/ai/")


if __name__ == "__main__":
    main()
