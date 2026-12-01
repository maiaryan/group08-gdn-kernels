"""GPU facts: name, peak memory bandwidth, and how many bytes one decode step must move.

GDN decode is memory-bound, so the fairest single number for any kernel is
"achieved bandwidth as a percent of the GPU's peak". That number also carries over
between GPUs, which is how we relate T4 results to a B200 (projection only).
"""

import json
import platform
import re
import sys

import torch

from . import HEAD_SIZE, NUM_K_HEADS, NUM_Q_HEADS, NUM_V_HEADS

# Peak DRAM bandwidth from NVIDIA spec sheets, in GB/s.
PEAK_BW_GBS = {
    "B200": 8000,
    "H100 80GB HBM3": 3350,  # H100 SXM
    "H100 PCIe": 2000,
    "H100": 3350,
    "A100-SXM4-80GB": 2039,
    "A100 80GB PCIe": 1935,
    "A100": 1555,  # 40 GB
    "L40S": 864,
    "L4": 300,
    "A10G": 600,
    "V100": 900,
    "T4": 320,
    "P100": 732,
}


def gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def gpu_tag() -> str:
    """Short folder-friendly name, e.g. 'Tesla T4' -> 'tesla_t4'."""
    return re.sub(r"[^a-z0-9]+", "_", gpu_name().lower()).strip("_")


def peak_bandwidth_gbs() -> tuple:
    """(GB/s, where the number came from). Spec-sheet table first, then the driver's numbers."""
    name = gpu_name()
    for key, bw in PEAK_BW_GBS.items():  # longest, most specific keys are listed first
        if key.lower() in name.lower():
            return float(bw), f"spec sheet ({key})"
    try:
        import cupy as cp

        attrs = cp.cuda.Device(0).attributes
        clock_khz = attrs["MemoryClockRate"]
        bus_bits = attrs["GlobalMemoryBusWidth"]
        return 2.0 * clock_khz * 1e3 * bus_bits / 8 / 1e9, "driver (2 x clock x bus width)"
    except Exception:
        return float("nan"), "unknown"


def bytes_moved(batch_size: int) -> int:
    """Minimum DRAM traffic for one decode step: read every input once, write every output once."""
    B, HQ, HK, HV, D = batch_size, NUM_Q_HEADS, NUM_K_HEADS, NUM_V_HEADS, HEAD_SIZE
    state = B * HV * D * D * 4  # fp32
    return (
        2 * state  # read state, write new_state
        + B * (HQ + HK) * D * 2  # q, k (bf16)
        + 2 * B * HV * D * 2  # v in, output out (bf16)
        + 2 * B * HV * 2  # a, b (bf16)
        + 2 * HV * 4  # A_log, dt_bias (fp32)
    )


def env_info() -> dict:
    """Everything Table 2 (experimental setup) needs."""
    info = {
        "gpu": gpu_name(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime_torch": torch.version.cuda,
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(
            compute_capability=f"{p.major}.{p.minor}",
            sm_count=p.multi_processor_count,
            memory_gb=round(p.total_memory / 1e9, 1),
            l2_cache_mb=round(getattr(p, "L2_cache_size", 0) / 2**20, 1),
        )
        bw, src = peak_bandwidth_gbs()
        info.update(peak_bandwidth_gbs=bw, peak_bandwidth_source=src)
    for mod in ["cupy", "triton", "fla", "flashinfer", "openevolve"]:
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "installed")
        except Exception:
            info[mod] = "not installed"
    return info


if __name__ == "__main__":
    print(json.dumps(env_info(), indent=2))
