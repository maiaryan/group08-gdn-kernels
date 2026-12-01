"""Batch-1 check: run this on the Colab T4 after committing the harness.

    python scripts/check_env.py

It checks, in order:
  1. which GPU we have and its peak bandwidth
  2. that the contest workloads load (or says it fell back to synthetic sizes)
  3. that CuPy can compile and launch a kernel with our exact 12-argument signature
  4. that the batched PyTorch version matches the contest reference
  5. that cold-cache timing works
"""

import json
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from gdn import hw  # noqa: E402
from gdn.correctness import check  # noqa: E402
from gdn.reference import gdn_decode_reference, gdn_decode_torch  # noqa: E402
from gdn.timing import time_fn  # noqa: E402
from gdn.workloads import get_workloads, input_args, make_inputs, make_outputs  # noqa: E402

# A trivial kernel with the real signature: out = v, new_state = state.
# If arguments were passed in the wrong order or with the wrong types, this test fails.
COPY_KERNEL = types.SimpleNamespace(
    __name__="copy_test",
    CUDA_SRC=r"""
extern "C" __global__ void gdn_decode(
    const unsigned short* q, const unsigned short* k, const unsigned short* v,
    const float* state, const float* A_log, const unsigned short* a, const float* dt_bias,
    const unsigned short* b, float scale, unsigned short* out, float* new_state, int B)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n_state = (long long)B * 8 * 128 * 128;
    if (i < n_state) new_state[i] = state[i];
    if (i < (long long)B * 8 * 128) out[i] = v[i];
}
""",
    launch_config=lambda B: (((B * 8 * 128 * 128 + 255) // 256,), (256,)),
)


def main():
    print("== 1. GPU ==")
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found. In Colab: Runtime -> Change runtime type -> T4 GPU.")
    print(json.dumps(hw.env_info(), indent=2))

    print("\n== 2. Workloads ==")
    wls = get_workloads()
    for w in wls:
        print(f"  {w.label:28s} uuid={w.uuid[:12]}")
    print(f"  {len(wls)} workloads; tuning set = {[w.batch_size for w in wls if w.split == 'tune']}")

    print("\n== 3. CuPy compile + launch ==")
    from gdn.cuda_runner import CudaKernel

    kern = CudaKernel(COPY_KERNEL, name="copy_test")
    w = next(w for w in wls if w.batch_size >= 4)
    x = make_inputs(w)
    o = make_outputs(w.batch_size)
    kern(*input_args(x), o["output"], o["new_state"])
    torch.cuda.synchronize()
    ok = torch.equal(o["new_state"], x["state"]) and torch.equal(o["output"], x["v"])
    print(f"  copy kernel on {w.label}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        sys.exit("Kernel launch path is broken; paste this output to Claude.")

    print("\n== 4. PyTorch batched version vs contest reference ==")
    ref_out, ref_state = gdn_decode_reference(*input_args(x))
    vec_out, vec_state = gdn_decode_torch(*input_args(x))
    res = check({"output": vec_out, "new_state": vec_state}, {"output": ref_out, "new_state": ref_state})
    print(f"  {w.label}: {'PASS' if res.ok else 'FAIL'}  max_abs_err={res.max_abs_err:.2e}  {res.detail}")

    print("\n== 5. Timing (cold L2) ==")
    t_vec = time_fn(lambda: gdn_decode_torch(*input_args(x)))
    t_copy = time_fn(lambda: kern(*input_args(x), o["output"], o["new_state"]))
    gb = hw.bytes_moved(w.batch_size) / 1e9
    peak, _ = hw.peak_bandwidth_gbs()
    for name, t in [("PyTorch batched", t_vec), ("copy kernel", t_copy)]:
        bw = gb / (t.median_us * 1e-6)
        print(f"  {name:16s} median {t.median_us:9.1f} us  IQR {t.iqr_us:7.1f}  n={t.n}  "
              f"{bw:7.1f} GB/s = {100 * bw / peak:5.1f}% of peak")
    print("\nAll Batch-1 checks done.")


if __name__ == "__main__":
    main()
