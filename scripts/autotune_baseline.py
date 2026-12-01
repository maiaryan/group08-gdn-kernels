"""Non-ML search baseline: tune human v2's knobs with the SAME scorer and budget as the AI agent.

    python scripts/autotune_baseline.py                  # grid (all 40 configs) + random search 20 x seeds 1 2 3
    python scripts/autotune_baseline.py --fresh          # ignore earlier grid results and re-measure

  grid    every one of the 40 configs of kernels/human_v2_tuned.py (WARPS x ROWS x STREAMING).
          The best of these is the "oracle" in this search space, reported but not equal-budget.
  random  for each seed: random.Random(seed).sample(ALL_CONFIGS, budget) and keep the best.
          budget = 20 = the agent's 20 iterations, so this IS the equal-budget competitor.
          Each sampled config's score is taken from the grid measurement (no need to time it twice),
          and its cost is the sum of those configs' measured wall-clock times.

Every config is scored by scripts/eval_candidate.py in its own process, exactly like an agent candidate.
Writes results/<gpu>/autotune_grid.csv (saved after every config, so a disconnect loses little) and
results/<gpu>/autotune_best.json (read by scripts/run_all.py to benchmark the winners).
Takes roughly 15-25 minutes on a T4.
"""

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from gdn.bench import results_dir  # noqa: E402
from gdn.cuda_runner import load_module  # noqa: E402

KERNEL = os.path.join(REPO, "kernels", "human_v2_tuned.py")
EVAL = os.path.join(REPO, "scripts", "eval_candidate.py")
TIMEOUT_S = 180  # same limit as an agent candidate


def cfg_key(cfg: dict) -> str:
    return ",".join(f"{k}={cfg[k]}" for k in sorted(cfg))


def score_config(cfg: dict) -> dict:
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, EVAL, KERNEL, "--cfg", json.dumps(cfg)], capture_output=True,
                           text=True, timeout=TIMEOUT_S, cwd=REPO)
        lines = [l for l in p.stdout.strip().splitlines() if l.strip()]
        res = json.loads(lines[-1]) if lines else {"combined_score": 0.0, "correct": False, "stage": "crash",
                                                   "error": p.stderr[-500:]}
    except subprocess.TimeoutExpired:
        res = {"combined_score": 0.0, "correct": False, "stage": "timeout", "error": f"timeout > {TIMEOUT_S} s"}
    row = {**cfg, "key": cfg_key(cfg), "combined_score": res.get("combined_score", 0.0),
           "correct": bool(res.get("correct")), "stage": res.get("stage", ""), "error": res.get("error", "")[:300],
           "wall_s": round(time.time() - t0, 2)}
    for name in ("speedup_per_workload", "latency_us", "pct_peak"):
        for b, v in (res.get(name) or {}).items():
            row[f"{name.replace('_per_workload', '')}_B{b}"] = v
    return row


def write_rows(rows: list, path: str):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_rows(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["combined_score"] = float(r["combined_score"])
        r["correct"] = r["correct"] == "True"
        r["wall_s"] = float(r["wall_s"])
    return {r["key"]: r for r in rows}


def best_of(rows: list):
    ok = [r for r in rows if r["correct"]]
    return max(ok, key=lambda r: r["combined_score"]) if ok else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget", type=int, default=20, help="configs per random-search run (= agent iterations)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--fresh", action="store_true", help="re-measure every config even if a grid CSV exists")
    args = ap.parse_args()

    if not os.path.isdir(os.environ.get("FIB_DATASET_PATH", "")):
        sys.exit("FIB_DATASET_PATH is not set to the dataset folder (run notebook Cell 2 first)")

    configs = load_module(KERNEL).ALL_CONFIGS
    out = results_dir()
    grid_csv = os.path.join(out, "autotune_grid.csv")
    done = {} if args.fresh else read_rows(grid_csv)
    if done:
        print(f"Reusing {len(done)} configs already measured in {os.path.relpath(grid_csv, REPO)} (--fresh to redo)")

    # ---- grid: measure every config once
    rows = []
    for i, cfg in enumerate(configs):
        key = cfg_key(cfg)
        row = done.get(key) or score_config(cfg)
        rows.append(row)
        write_rows(rows, grid_csv)
        status = f"{row['combined_score']:.3f}" if row["correct"] else f"FAILED ({row['stage']}: {row['error'][:60]})"
        print(f"[{i + 1:2d}/{len(configs)}] {key:28s} score {status}   ({row['wall_s']:.0f} s)", flush=True)

    by_key = {r["key"]: r for r in rows}
    g = best_of(rows)
    summary = {"budget": args.budget, "n_configs": len(configs),
               "grid": {"cfg": {k: int(g[k]) for k in ("WARPS", "ROWS", "STREAMING")} if g else None,
                        "score": g["combined_score"] if g else 0.0,
                        "wall_s": round(sum(r["wall_s"] for r in rows), 1),
                        "n_correct": sum(r["correct"] for r in rows)},
               "random": {}}

    # ---- random search: same budget as one agent run
    for seed in args.seeds:
        sample = random.Random(seed).sample(configs, min(args.budget, len(configs)))
        picked = [by_key[cfg_key(c)] for c in sample]
        b = best_of(picked)
        progress, running = [], 0.0
        for r in picked:
            running = max(running, r["combined_score"] if r["correct"] else 0.0)
            progress.append(round(running, 4))
        summary["random"][str(seed)] = {
            "cfg": {k: int(b[k]) for k in ("WARPS", "ROWS", "STREAMING")} if b else None,
            "score": b["combined_score"] if b else 0.0,
            "wall_s": round(sum(r["wall_s"] for r in picked), 1),
            "timed_candidates": len(picked),
            "found_at": picked.index(b) + 1 if b else None,
            "progress_best_score": progress,
        }

    best_json = os.path.join(out, "autotune_best.json")
    with open(best_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nGrid ({len(configs)} configs, oracle): best {summary['grid']['cfg']} score "
          f"{summary['grid']['score']:.3f}   ({summary['grid']['n_correct']} correct)")
    for seed, r in summary["random"].items():
        print(f"Random seed {seed} ({r['timed_candidates']} configs): best {r['cfg']} score {r['score']:.3f} "
              f"(found at #{r['found_at']}, {r['wall_s'] / 60:.1f} min)")
    print(f"\nWrote {os.path.relpath(grid_csv, REPO)} and {os.path.relpath(best_json, REPO)}")


if __name__ == "__main__":
    main()
