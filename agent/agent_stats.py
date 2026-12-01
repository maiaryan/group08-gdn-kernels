"""Summarize all agent runs (Table 6 inputs): score, pass rate, wall clock, LLM calls, tokens, cost.

    python agent/agent_stats.py

Reads every results/<gpu>/agent/<mode>_seed<N>.json written by agent/run_agent.py and writes, next to them:
  results/<gpu>/agent_runs.csv      one row per run
  results/<gpu>/agent_summary.csv   one row per mode: median and min-max across seeds
Runs anywhere (no GPU or torch needed).

Cost: the actual cost is $0 (free Gemini tier). The "paid-equivalent" cost is what the same tokens
would cost on the paid tier, using the prices below.
"""

import csv
import glob
import json
import os
import statistics

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# TODO: fill in from Google's pricing page (https://ai.google.dev/gemini-api/docs/pricing), paid tier,
# for the model we used (gemini-3.5-flash-lite), in US$ per 1M tokens. Leave as None until checked:
# the cost columns then say "TODO" instead of a made-up number.
PRICE_PER_1M_INPUT = None
PRICE_PER_1M_OUTPUT = None


def paid_equivalent(prompt_tokens, completion_tokens):
    if PRICE_PER_1M_INPUT is None or PRICE_PER_1M_OUTPUT is None:
        return "TODO"
    return round(prompt_tokens / 1e6 * PRICE_PER_1M_INPUT + completion_tokens / 1e6 * PRICE_PER_1M_OUTPUT, 4)


def spread(values):
    """(median, min, max) of the numbers, or blanks if there are none."""
    vals = [v for v in values if isinstance(v, (int, float))]
    if not vals:
        return "", "", ""
    return round(statistics.median(vals), 4), round(min(vals), 4), round(max(vals), 4)


def write_csv(rows, path):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def summarize(agent_dir):
    runs = []
    for path in sorted(glob.glob(os.path.join(agent_dir, "*.json"))):
        with open(path) as f:
            s = json.load(f)
        runs.append({
            "mode": s["mode"], "seed": s["seed"], "model": s["model"], "gpu": s.get("gpu"), "platform": s.get("platform"),
            "iterations": s["iterations"], "llm_calls": s["llm_calls"], "llm_failed_iterations": s["llm_failed_iterations"],
            "n_candidates": s["n_candidates"], "n_correct": s["n_correct"],
            "pass_rate": round(s["n_correct"] / s["n_candidates"], 3) if s["n_candidates"] else 0.0,
            "seed_score": s["seed_score"], "best_score": s["best_score"], "best_candidate": s["best_candidate"],
            "improved_over_seed": s["improved_over_seed"], "wall_s": s["wall_s"],
            "prompt_tokens": s["prompt_tokens"], "completion_tokens": s["completion_tokens"],
            "tokens_source": s["tokens_source"], "actual_cost_usd": 0.0,
            "paid_equivalent_usd": paid_equivalent(s["prompt_tokens"], s["completion_tokens"]),
            "aborted": s.get("aborted") or "",
        })
    if not runs:
        return None
    results_gpu_dir = os.path.dirname(agent_dir)
    write_csv(runs, os.path.join(results_gpu_dir, "agent_runs.csv"))

    summary = []
    for mode in sorted({r["mode"] for r in runs}):
        rs = [r for r in runs if r["mode"] == mode]
        row = {"mode": mode, "n_runs": len(rs), "seeds": " ".join(str(r["seed"]) for r in rs)}
        for col in ("best_score", "pass_rate", "wall_s", "llm_calls", "prompt_tokens", "completion_tokens"):
            row[f"{col}_median"], row[f"{col}_min"], row[f"{col}_max"] = spread([r[col] for r in rs])
        row["runs_improved_over_seed"] = sum(1 for r in rs if r["improved_over_seed"])
        row["runs_stopped_early"] = sum(1 for r in rs if r["aborted"])
        row["total_llm_calls"] = sum(r["llm_calls"] for r in rs)
        row["actual_cost_usd"] = 0.0
        costs = [r["paid_equivalent_usd"] for r in rs]
        row["paid_equivalent_usd_total"] = "TODO" if "TODO" in costs else round(sum(costs), 4)
        summary.append(row)
    write_csv(summary, os.path.join(results_gpu_dir, "agent_summary.csv"))
    return runs, summary


def main():
    dirs = sorted(glob.glob(os.path.join(REPO, "results", "*", "agent")))
    if not dirs:
        print("No results/<gpu>/agent/ folders yet: run agent/run_agent.py first.")
        return
    for d in dirs:
        out = summarize(d)
        if not out:
            continue
        runs, summary = out
        print(f"\n{os.path.relpath(d, REPO)}: {len(runs)} runs")
        print(f"{'mode':8s} {'runs':>4s} {'best score (median, min-max)':>30s} {'pass rate':>10s} {'wall min':>9s} {'calls':>6s}")
        for s in summary:
            print(f"{s['mode']:8s} {s['n_runs']:4d} {s['best_score_median']:>12} ({s['best_score_min']}-{s['best_score_max']})"
                  f"{'':6s} {s['pass_rate_median']:>10} {float(s['wall_s_median']) / 60:9.1f} {s['total_llm_calls']:6d}")
        print(f"Wrote {os.path.relpath(os.path.join(os.path.dirname(d), 'agent_summary.csv'), REPO)} and agent_runs.csv")


if __name__ == "__main__":
    main()
