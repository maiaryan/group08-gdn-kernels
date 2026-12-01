"""Run one method on one workload: check it against the reference, then time it.

Shared by scripts/test_correctness.py, scripts/run_all.py, scripts/autotune_baseline.py and
the AI agent's evaluator, so every number in the project is measured the same way.
"""

import traceback

import torch

from . import hw
from .correctness import check
from .reference import gdn_decode_reference
from .timing import time_fn
from .workloads import input_args, make_inputs, make_outputs


def reference_outputs(x: dict) -> dict:
    out, ns = gdn_decode_reference(*input_args(x))
    return {"output": out, "new_state": ns}


def evaluate(method, workload, x=None, ref=None, do_time=True, iters=30, trials=3) -> dict:
    """Returns one result row (a dict) for the CSV. Never raises: errors become status='error'."""
    row = {
        "method": method.name, "group": method.group, "workload": workload.uuid,
        "batch_size": workload.batch_size, "split": workload.split, "variant": workload.variant,
        "status": "ok", "correct": None, "max_abs_err": None, "max_rel_err": None, "error": "",
    }
    try:
        x = x if x is not None else make_inputs(workload)
        o = make_outputs(workload.batch_size)
        got = method.run(x, o)
        torch.cuda.synchronize()
        if method.check:
            ref = ref if ref is not None else reference_outputs(x)
            res = check(got, ref)
            row.update(correct=res.ok, max_abs_err=res.max_abs_err, max_rel_err=res.max_rel_err,
                       error=res.detail)
            if not res.ok:
                row["status"] = "incorrect"
        if do_time and row["status"] == "ok":
            slow = getattr(method, "slow", False)
            t = time_fn(method.bind(x, o), warmup=1 if slow else 5, iters=3 if slow else iters,
                        trials=1 if slow else trials)
            gbs = hw.bytes_moved(workload.batch_size) / (t.median_us * 1e-6) / 1e9
            peak, _ = hw.peak_bandwidth_gbs()
            row.update(n=t.n, median_us=t.median_us, p25_us=t.p25_us, p75_us=t.p75_us,
                       min_us=t.min_us, gbs=gbs, pct_peak=100.0 * gbs / peak)
    except Exception as e:
        row.update(status="error", error=f"{type(e).__name__}: {str(e)[:300]}")
        if "--debug" in __import__("sys").argv:
            traceback.print_exc()
        try:
            torch.cuda.synchronize()
        except Exception:
            pass  # a crashed kernel can leave the GPU unusable; later rows will show errors too
    return row


def results_dir(sub: str = "") -> str:
    """results/<gpu_tag>/ (e.g. results/tesla_t4/), created if needed."""
    import os

    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", hw.gpu_tag(), sub)
    os.makedirs(d, exist_ok=True)
    return d


def write_csv(rows: list, path: str):
    import csv

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
