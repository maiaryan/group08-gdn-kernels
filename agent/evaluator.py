"""OpenEvolve evaluator: scores one candidate kernel program for the AI agent.

OpenEvolve writes each candidate the LLM produces to a temporary .py file and calls
evaluate(program_path). We score it by running scripts/eval_candidate.py in a SEPARATE process,
because a crashing kernel would otherwise break the CUDA context of the whole agent run.
This module must never import torch or touch the GPU itself.

The score is the same `combined_score` the autotuner gets (gdn/scoring.py), so the comparison
is fair. Error messages (e.g. the NVRTC compile log) are returned as "artifacts", which
OpenEvolve shows to the LLM in the next prompt so it can fix its mistakes.

Every result is also appended to the JSONL file named by $GDN_AGENT_LOG (one line per candidate,
including its code), which agent/run_agent.py uses for pass rates, progress plots and to recover
the best kernel if a run is stopped early.
"""

import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_SCRIPT = os.path.join(REPO, "scripts", "eval_candidate.py")
TIMEOUT_S = 180  # must stay below evaluator.timeout in the OpenEvolve config (400 s)

try:
    from openevolve.evaluation_result import EvaluationResult
except Exception:  # running without OpenEvolve installed (e.g. a manual test): return plain dicts
    EvaluationResult = None


def _log(record: dict):
    path = os.environ.get("GDN_AGENT_LOG")
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def _metrics(res: dict) -> dict:
    """Numbers only (OpenEvolve keeps metrics numeric). combined_score is what it maximizes."""
    m = {"combined_score": float(res.get("combined_score", 0.0) or 0.0),
         "correct": 1.0 if res.get("correct") else 0.0}
    for b, v in (res.get("speedup_per_workload") or {}).items():
        m[f"speedup_B{b}"] = float(v)
    for b, v in (res.get("latency_us") or {}).items():
        m[f"latency_us_B{b}"] = float(v)
    for b, v in (res.get("pct_peak") or {}).items():
        m[f"pct_peak_B{b}"] = float(v)
    return m


def _feedback(res: dict) -> str:
    """A short human-readable summary for the LLM's next prompt."""
    if not res.get("correct"):
        return f"REJECTED at stage '{res.get('stage')}': {res.get('error', '')}"
    parts = [f"B={b}: {res['latency_us'][b]:.1f} us, {res['pct_peak'][b]:.1f}% of peak bandwidth, "
             f"{res['speedup_per_workload'][b]:.2f}x vs PyTorch" for b in res.get("latency_us", {})]
    return "Correct. " + "; ".join(parts)


def evaluate(program_path: str):
    t0 = time.time()
    stderr_tail = ""
    try:
        proc = subprocess.run([sys.executable, EVAL_SCRIPT, program_path], capture_output=True, text=True,
                              timeout=TIMEOUT_S, cwd=REPO, env=os.environ.copy())
        stderr_tail = proc.stderr[-1500:]
        lines = [l for l in proc.stdout.strip().splitlines() if l.strip()]
        res = json.loads(lines[-1]) if lines else {}
        if not lines:
            res = {"combined_score": 0.0, "correct": False, "stage": "crash",
                   "error": f"evaluator printed nothing (exit code {proc.returncode})"}
    except subprocess.TimeoutExpired:
        res = {"combined_score": 0.0, "correct": False, "stage": "timeout",
               "error": f"timeout: evaluation took more than {TIMEOUT_S} s (infinite loop or very slow kernel?)"}
    except Exception as e:  # bad JSON etc.
        res = {"combined_score": 0.0, "correct": False, "stage": "crash", "error": f"{type(e).__name__}: {e}"}

    try:
        with open(program_path) as f:
            code = f.read()
    except Exception:
        code = ""
    _log({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "eval_s": round(time.time() - t0, 2),
          "combined_score": res.get("combined_score", 0.0), "correct": bool(res.get("correct")),
          "stage": res.get("stage"), "error": res.get("error", ""), "result": res, "code": code})

    metrics = _metrics(res)
    artifacts = {"feedback": _feedback(res)}
    if res.get("error"):
        artifacts["error"] = res["error"]
    if stderr_tail.strip() and not res.get("correct"):
        artifacts["stderr_tail"] = stderr_tail
    if EvaluationResult is None:
        return metrics
    return EvaluationResult(metrics=metrics, artifacts=artifacts)
