"""CPU-only math checks (no GPU needed; runs on a laptop too).

    python tests/test_math_cpu.py

1. The batched PyTorch version matches the contest reference.
2. The per-row formula our CUDA kernels use matches the reference. In the k-last layout,
   each row j of a head's state S[j, :] (length K) updates on its own:
       s      = g * S[j, :]
       old_v  = dot(s, k)
       s_new  = s + beta * (v[j] - old_v) * k
       out[j] = scale * dot(s_new, q)
3. Our float -> bf16 rounding trick (round to nearest even on the raw bits) matches PyTorch.
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from gdn.correctness import check  # noqa: E402
from gdn.reference import gdn_decode_reference, gdn_decode_torch  # noqa: E402
from gdn.workloads import Workload, edge_workloads, input_args, make_inputs  # noqa: E402


def rowwise(q, k, v, state, A_log, a, dt_bias, b, scale):
    B, _, HQ, K = q.shape
    HV = v.shape[2]
    out = torch.zeros(B, 1, HV, K)
    new = torch.zeros_like(state)
    for bb in range(B):
        for h in range(HV):
            x = a[bb, 0, h].float() + dt_bias[h]
            sp = x if x > 20 else math.log1p(math.exp(x))
            g = math.exp(-math.exp(A_log[h].item()) * sp)
            beta = 1.0 / (1.0 + math.exp(-b[bb, 0, h].float().item()))
            hq = h // (HV // HQ)
            qv, kv = q[bb, 0, hq].float(), k[bb, 0, hq].float()
            for j in range(v.shape[3]):
                s = g * state[bb, h, j]
                old_v = torch.dot(s, kv)
                s = s + beta * (v[bb, 0, h, j].float() - old_v) * kv
                new[bb, h, j] = s
                out[bb, 0, h, j] = scale * torch.dot(s, qv)
    return out.to(torch.bfloat16), new


def f2bf_bits(f: torch.Tensor) -> torch.Tensor:
    """The same integer trick the CUDA kernels use."""
    u = f.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16) & 0xFFFF


def main():
    torch.manual_seed(0)
    cases = [Workload("cpu-B3", 3)] + [w for w in edge_workloads() if w.batch_size <= 8]
    for w in cases:
        x = make_inputs(w, device="cpu")
        ref = dict(zip(["output", "new_state"], gdn_decode_reference(*input_args(x))))
        vec = dict(zip(["output", "new_state"], gdn_decode_torch(*input_args(x))))
        r1 = check(vec, ref)
        print(f"[batched vs reference] {w.label:30s} {'PASS' if r1.ok else 'FAIL ' + r1.detail}")
        assert r1.ok
        if w.batch_size <= 3 or w.variant != "default":
            x2 = {n: (t[:2] if isinstance(t, torch.Tensor) and t.dim() > 1 else t) for n, t in x.items()}
            ref2 = dict(zip(["output", "new_state"], gdn_decode_reference(*input_args(x2))))
            row = dict(zip(["output", "new_state"], rowwise(*input_args(x2))))
            r2 = check(row, ref2)
            print(f"[row formula vs ref ] {w.label:30s} {'PASS' if r2.ok else 'FAIL ' + r2.detail}")
            assert r2.ok

    f = torch.randn(100000) * 10
    f = torch.cat([f, torch.tensor([0.0, -0.0, 1e-40, 3.0e38, 1.00390625, 1.01171875])])
    ours = f2bf_bits(f)
    theirs = f.to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF
    print(f"[float->bf16 bits   ] {'PASS' if torch.equal(ours, theirs) else 'FAIL'}")
    assert torch.equal(ours, theirs)
    print("All CPU math checks passed.")


if __name__ == "__main__":
    main()
