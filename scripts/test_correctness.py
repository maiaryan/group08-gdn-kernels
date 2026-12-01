"""Full correctness suite (answers "where does it fail?" for correctness).

    python scripts/test_correctness.py                       # every method we have
    python scripts/test_correctness.py --methods human_v2_tuned kernels/ai/full_seed1.py

Checks each method on: all contest workloads, the extra batch sizes (3, 33, 100, 768), and the
edge cases (odd batch sizes, gates near 0 and 1, zero state, very large state).
Tolerance: atol = rtol = 0.01 on both outputs (FlashInfer-Bench's default).
Writes results/<gpu>/correctness.csv and prints a pass count per method.
"""

import argparse
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from gdn import baselines  # noqa: E402
from gdn.bench import evaluate, reference_outputs, results_dir, write_csv  # noqa: E402
from gdn.workloads import edge_workloads, get_workloads, make_inputs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=None,
                    help="method names or kernel file paths (default: all)")
    ap.add_argument("--quick", action="store_true", help="one workload per batch size only")
    args = ap.parse_args()

    names = args.methods or ([n for n in baselines.BASELINE_METHODS if n not in ("copy_bound", "torch_reference")]
                             + baselines.HUMAN_METHODS + baselines.ai_kernel_paths())
    methods = []
    for n in names:
        try:
            methods.append(baselines.build(n))
        except baselines.Unavailable as e:
            print(f"UNAVAILABLE {n}: {e}")
        except Exception as e:  # e.g. a kernel that fails to compile: report it, keep testing the rest
            print(f"UNAVAILABLE {n}: BUILD ERROR {type(e).__name__}: {e}")

    wls = get_workloads(include_extra=True) + edge_workloads()
    if args.quick:
        seen, quick = set(), []
        for w in wls:
            key = (w.batch_size, w.variant)
            if key not in seen:
                seen.add(key)
                quick.append(w)
        wls = quick

    rows = []
    for i, w in enumerate(wls):
        x = make_inputs(w)
        ref = reference_outputs(x)
        for m in methods:
            rows.append(evaluate(m, w, x=x, ref=ref, do_time=False))
        del x, ref
        torch.cuda.empty_cache()
        print(f"\r  checked {i + 1}/{len(wls)} workloads", end="", flush=True)
    print()

    path = os.path.join(results_dir(), "correctness.csv")
    write_csv(rows, path)

    summary = defaultdict(lambda: [0, 0, []])
    for r in rows:
        s = summary[r["method"]]
        s[1] += 1
        if r["status"] == "ok":
            s[0] += 1
        else:
            s[2].append(f"{r['batch_size']}/{r['variant']}: {r['status']} {r['error'][:80]}")
    print(f"\n{'method':28s} passed")
    for name, (ok, total, fails) in summary.items():
        print(f"{name:28s} {ok}/{total}")
        for f in fails[:5]:
            print(f"    FAIL {f}")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
