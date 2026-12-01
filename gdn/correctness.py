"""Correctness check against the contest reference.

Rule (FlashInfer-Bench default): every element must satisfy |x - ref| <= atol + rtol * |ref|,
with atol = rtol = 1e-2. We check both outputs: `output` (bf16) and `new_state` (fp32).
"""

from dataclasses import asdict, dataclass

import torch

from . import ATOL, RTOL


@dataclass
class CheckResult:
    ok: bool
    max_abs_err: float
    max_rel_err: float
    bad_fraction: float  # share of elements outside tolerance
    detail: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def _compare(x: torch.Tensor, ref: torch.Tensor, atol: float, rtol: float):
    x, ref = x.float(), ref.float()
    if x.shape != ref.shape:
        return None, f"shape {tuple(x.shape)} != expected {tuple(ref.shape)}"
    if not torch.isfinite(x).all():
        return None, "contains NaN or Inf"
    diff = (x - ref).abs()
    bad = diff > (atol + rtol * ref.abs())
    rel = diff / ref.abs().clamp_min(1e-6)
    return (diff.max().item(), rel.max().item(), bad.float().mean().item()), ""


def check(outputs: dict, expected: dict, atol: float = ATOL, rtol: float = RTOL) -> CheckResult:
    """outputs / expected: {"output": tensor, "new_state": tensor}."""
    worst_abs = worst_rel = worst_bad = 0.0
    msgs = []
    for name in ["output", "new_state"]:
        stats, err = _compare(outputs[name], expected[name], atol, rtol)
        if stats is None:
            return CheckResult(False, float("inf"), float("inf"), 1.0, f"{name}: {err}")
        a, r, bad = stats
        worst_abs, worst_rel, worst_bad = max(worst_abs, a), max(worst_rel, r), max(worst_bad, bad)
        if bad > 0:
            msgs.append(f"{name}: {bad:.2%} of elements out of tolerance (max abs err {a:.3g})")
    return CheckResult(worst_bad == 0.0, worst_abs, worst_rel, worst_bad, "; ".join(msgs))
