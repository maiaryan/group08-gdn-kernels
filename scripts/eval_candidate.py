"""Score ONE kernel file in its own process and print the result as a single JSON line (always last).

    python scripts/eval_candidate.py kernels/ai/full_seed1.py
    python scripts/eval_candidate.py kernels/human_v2_tuned.py --cfg '{"WARPS": 8, "ROWS": 2, "STREAMING": 1}'

Why a separate process: a kernel that crashes (e.g. illegal memory access) breaks the CUDA context
for the rest of the process. Running each candidate in a fresh process keeps one bad candidate from
spoiling the next. The AI agent's evaluator and the autotuner both call this script, so both are
scored by the exact same code (gdn/scoring.py).

It always exits 0 and its last stdout line is JSON with: combined_score, correct, stage, error,
speedup_per_workload, latency_us, baseline_us, pct_peak, wall_s.
  stage = "static" | "load" | "compile" | "score" | "ok"  (where it stopped)
"""

import argparse
import ast
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MAX_ERR_CHARS = 1500  # compiler logs can be long; the LLM only needs the first errors

# A light check on the Python part of a candidate before we run it. NOT a sandbox: it only stops
# obvious ways for generated code to touch files, processes or our timing code.
ALLOWED_IMPORTS = {"math", "itertools"}
BANNED_CALLS = {"eval", "exec", "open", "compile", "__import__", "globals", "locals", "vars",
                "getattr", "setattr", "delattr", "input", "breakpoint", "exit", "quit"}


def static_check(path: str) -> str:
    """Return "" if the file looks like a plain kernel module, else the reason it doesn't."""
    try:
        with open(path) as f:
            tree = ast.parse(f.read(), filename=os.path.basename(path))
    except SyntaxError as e:
        return f"Python syntax error: {e}"
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names |= {t.id for t in targets if isinstance(t, ast.Name)}
        elif isinstance(node, ast.FunctionDef):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            pass  # checked in the walk below
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            pass  # docstring / bare string
        else:
            return f"top-level `{type(node).__name__}` statements are not allowed (only assignments, defs, imports)"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if a.name.split(".")[0] not in ALLOWED_IMPORTS]
            if bad:
                return f"import of {bad} is not allowed (allowed: {sorted(ALLOWED_IMPORTS)})"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return f"import from {node.module!r} is not allowed (allowed: {sorted(ALLOWED_IMPORTS)})"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            return f"calling {node.func.id}() is not allowed"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"dunder attribute access ({node.attr}) is not allowed"
    if "CUDA_SRC" not in names and "build_source" not in names:
        return "the module must define CUDA_SRC (a string with the CUDA source)"
    if "launch_config" not in names:
        return "the module must define launch_config(B) -> (grid, block)"
    return ""


def run(path: str, cfg: dict) -> dict:
    out = {"combined_score": 0.0, "correct": False, "stage": "setup", "error": ""}
    if not os.path.isdir(os.environ.get("FIB_DATASET_PATH", "")):
        # Without the dataset the workloads silently fall back to synthetic ones: refuse instead.
        out["error"] = "FIB_DATASET_PATH is not set to the contest dataset folder (run notebook Cell 2)"
        return out
    out["stage"] = "static"
    msg = static_check(path)
    if msg:
        out["error"] = msg
        return out

    out["stage"] = "load"
    from gdn import baselines  # imported late so a static failure costs no torch import time
    from gdn.scoring import score_method

    try:
        from cupy.cuda.compiler import CompileException
    except Exception:  # CuPy missing: cuda_kernel() will report it
        CompileException = ()
    try:
        method = baselines.cuda_kernel(path, "candidate", "agent", cfg=cfg)
    except CompileException as e:
        out["stage"] = "compile"
        out["error"] = f"NVRTC compile error:\n{e}"
        return out
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        if "--debug" in sys.argv:
            traceback.print_exc()
        return out

    out["stage"] = "score"
    res = score_method(method)
    out.update(res)
    if res["correct"]:
        out["stage"] = "ok"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("program", help="kernel .py file (defines CUDA_SRC and launch_config)")
    ap.add_argument("--cfg", default=None, help="JSON dict of knobs, for build_source(cfg) kernels")
    ap.add_argument("--debug", action="store_true", help="print tracebacks to stderr")
    args = ap.parse_args()

    t0 = time.time()
    try:
        cfg = json.loads(args.cfg) if args.cfg else None
        out = run(os.path.abspath(args.program), cfg)
    except BaseException as e:  # noqa: BLE001  we must always print a result line
        out = {"combined_score": 0.0, "correct": False, "stage": "crash",
               "error": f"{type(e).__name__}: {e}"}
        if args.debug:
            traceback.print_exc()
    out["error"] = str(out.get("error", ""))[:MAX_ERR_CHARS]
    out["wall_s_total"] = round(time.time() - t0, 2)
    sys.stderr.flush()
    print(json.dumps(out), flush=True)
    os._exit(0)  # skip interpreter cleanup: after a kernel crash, CUDA teardown can hang


if __name__ == "__main__":
    main()
