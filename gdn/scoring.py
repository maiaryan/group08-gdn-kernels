"""One scoring rule for every searched kernel: the AI agent's candidates AND the autotuner's configs.

Using the exact same function for both is what makes the equal-budget comparison fair.

    combined_score = geometric mean over the tuning workloads of  T(torch_batched) / T(candidate)
                     (0 if the candidate is wrong on ANY checked workload)

Only the "tune" workloads (one contest workload each at B = 8, 16, 32) plus two edge cases are
used here. Every other workload stays hidden from the search, for the transfer test later.
"""

import math
import time

import torch

from .baselines import torch_batched
from .bench import evaluate, reference_outputs
from .correctness import check
from .workloads import edge_workloads, make_inputs, make_outputs, tuning_workloads

# Correctness-only edge cases the search must also pass: an odd batch size and a gate wide open.
SCORING_EDGE_IDS = ["edge-B3", "edge-gate_open"]


def scoring_edge_workloads() -> list:
    return [w for w in edge_workloads() if w.uuid in SCORING_EDGE_IDS]


def _recheck_fresh(method, x, ref) -> str:
    """Run once more into output buffers filled with NaN, and check again.

    Why: timing reuses the same output buffers, so a kernel that only does real work on its
    first launch (e.g. via a global "already ran" flag) would look correct AND fast. A fresh
    run into poisoned buffers catches that. Returns "" if fine, else an error message.
    """
    o = make_outputs(x["q"].shape[0])
    o["output"].fill_(float("nan"))
    o["new_state"].fill_(float("nan"))
    got = method.run(x, o)
    torch.cuda.synchronize()
    res = check(got, ref)
    return "" if res.ok else f"wrong on a repeated launch: {res.detail}"


def score_method(method, workloads=None, iters: int = 20, trials: int = 2) -> dict:
    """Score one method. Never raises: problems become correct=False, combined_score=0.

    Returns: combined_score, correct, speedup_per_workload, latency_us, baseline_us, pct_peak,
             error, wall_s. Per-workload dicts are keyed by batch size (as a string, for JSON).
    """
    t0 = time.time()
    tune = workloads if workloads is not None else tuning_workloads()
    result = {"combined_score": 0.0, "correct": False, "speedup_per_workload": {}, "latency_us": {},
              "baseline_us": {}, "pct_peak": {}, "error": ""}

    def fail(msg):
        result["error"] = msg
        result["wall_s"] = round(time.time() - t0, 2)
        return result

    # 1) Edge cases first: cheap, and they catch indexing bugs for odd batch sizes early.
    for w in scoring_edge_workloads():
        r = evaluate(method, w, do_time=False)
        if r["status"] != "ok":
            return fail(f"{w.label}: {r['status']}: {r['error']}")

    # 2) Tuning workloads: check, time the candidate, time the torch_batched baseline.
    base = torch_batched()
    speedups = []
    for w in tune:
        key = str(w.batch_size)
        try:
            x = make_inputs(w)
            ref = reference_outputs(x)
        except Exception as e:  # dataset problem, not the candidate's fault, but we can't score
            return fail(f"{w.label}: could not build inputs: {type(e).__name__}: {e}")
        r = evaluate(method, w, x=x, ref=ref, iters=iters, trials=trials)
        if r["status"] != "ok":
            return fail(f"{w.label}: {r['status']}: {r['error']}")
        try:
            msg = _recheck_fresh(method, x, ref)
        except Exception as e:
            msg = f"repeated launch failed: {type(e).__name__}: {str(e)[:300]}"
        if msg:
            return fail(f"{w.label}: {msg}")
        rb = evaluate(base, w, x=x, ref=ref, iters=iters, trials=trials)
        if rb["status"] != "ok":
            return fail(f"{w.label}: baseline torch_batched failed: {rb['error']}")
        s = rb["median_us"] / r["median_us"]
        speedups.append(s)
        result["speedup_per_workload"][key] = s
        result["latency_us"][key] = r["median_us"]
        result["baseline_us"][key] = rb["median_us"]
        result["pct_peak"][key] = r["pct_peak"]
        del x, ref

    result["correct"] = True
    result["combined_score"] = math.exp(sum(math.log(s) for s in speedups) / len(speedups)) if speedups else 0.0
    result["wall_s"] = round(time.time() - t0, 2)
    return result
