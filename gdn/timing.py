"""Cold-cache GPU timing, the same method FlashInfer-Bench uses (median over runs, cold L2).

Before every timed call we overwrite a 256 MB buffer, which evicts the state from the L2
cache. In real serving the state of one layer is never still in cache when that layer runs
again, so a warm-cache number would be too optimistic.

The flush also hides Python launch overhead: the CPU queues the kernel while the GPU is
still busy with the flush, so the CUDA events measure (almost) pure GPU time.
"""

import statistics
from dataclasses import asdict, dataclass

import torch

FLUSH_BYTES = 256 * 1024 * 1024
_flush_buf = None


@dataclass
class TimingResult:
    n: int  # number of timed calls
    median_us: float
    p25_us: float
    p75_us: float
    min_us: float
    max_us: float

    @property
    def iqr_us(self) -> float:
        return self.p75_us - self.p25_us

    def as_dict(self) -> dict:
        return asdict(self)


def _quantile(sorted_vals, q):
    i = q * (len(sorted_vals) - 1)
    lo, hi = int(i), min(int(i) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (i - lo)


def time_fn(fn, warmup: int = 5, iters: int = 30, trials: int = 3, flush: bool = True) -> TimingResult:
    """Time `fn()` (no arguments) on the GPU. Returns stats over trials x iters calls, in microseconds."""
    global _flush_buf
    if flush and _flush_buf is None:
        _flush_buf = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda")

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    times = []
    for _ in range(trials):
        for i in range(iters):
            if flush:
                _flush_buf.zero_()
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize()
        times += [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)]  # ms -> us

    times.sort()
    return TimingResult(
        n=len(times),
        median_us=statistics.median(times),
        p25_us=_quantile(times, 0.25),
        p75_us=_quantile(times, 0.75),
        min_us=times[0],
        max_us=times[-1],
    )
