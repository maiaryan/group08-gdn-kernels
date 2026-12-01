"""Batch-2 smoke test: does every method build, pass correctness, and give a sane time?

    python scripts/smoke_test.py

Runs on 3 contest workloads (smallest, a tuning size, largest). Takes about 1-2 minutes on a T4.
Methods that can't run on this GPU are reported as UNAVAILABLE with the reason; that is
expected for FlashInfer on a T4 and is itself a result we report.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gdn import baselines  # noqa: E402
from gdn.bench import evaluate, reference_outputs  # noqa: E402
from gdn.workloads import get_workloads, make_inputs  # noqa: E402


def main():
    wls = get_workloads(include_extra=False)
    sizes = sorted({w.batch_size for w in wls})
    tune = [w for w in wls if w.split == "tune"]
    picks = [next(w for w in wls if w.batch_size == sizes[0]),
             tune[len(tune) // 2] if tune else wls[len(wls) // 2],
             next(w for w in wls if w.batch_size == sizes[-1])]

    methods, unavailable = [], []
    for name in baselines.BASELINE_METHODS + baselines.HUMAN_METHODS + baselines.ai_kernel_paths():
        try:
            methods.append(baselines.build(name))
        except baselines.Unavailable as e:
            unavailable.append((name, str(e)))
        except Exception as e:
            unavailable.append((name, f"BUILD ERROR {type(e).__name__}: {e}"))

    print(f"{'method':22s} {'workload':22s} {'status':10s} {'max_err':>9s} {'median_us':>10s} {'%peak':>6s}")
    print("-" * 84)
    n_fail = 0
    for w in picks:
        x = make_inputs(w)
        ref = reference_outputs(x)
        for m in methods:
            r = evaluate(m, w, x=x, ref=ref, iters=20, trials=2)
            err = "" if r["max_abs_err"] is None else f"{r['max_abs_err']:.1e}"
            t = f"{r['median_us']:.1f}" if "median_us" in r else ""
            pk = f"{r['pct_peak']:.1f}" if "pct_peak" in r else ""
            print(f"{m.name:22s} {w.label:22s} {r['status']:10s} {err:>9s} {t:>10s} {pk:>6s}")
            if r["status"] != "ok":
                n_fail += m.group in ("human", "agent", "default")
                print(f"    -> {r['error']}")
    print()
    for name, why in unavailable:
        print(f"UNAVAILABLE {name}: {why}")
    print("\nSmoke test done." + (f"  {n_fail} failures in our own methods; paste this output to Claude."
                                  if n_fail else "  All our methods passed."))


if __name__ == "__main__":
    main()
