"""Contest workloads for gdn_decode_qk4_v8_d128_k_last, and the input tensors for each one.

The contest dataset (https://huggingface.co/datasets/flashinfer-ai/mlsys26-contest) stores
workloads as JSONL lines under `workloads/`. Each line names a batch size and says how to make
each input: "random" (we generate it), "scalar" (a fixed number, e.g. scale) or
"safetensors" (a real tensor saved from Qwen3-Next serving traces).

Random inputs follow FlashInfer's own generator for this kernel (`_gdn_decode_init`):
k is L2-normalized, A_log / dt_bias / a are scaled by 0.1, and the state is full randn.

Splits (so we can test transfer later):
  * "tune"    - a few contest workloads the AI agent and the autotuner are allowed to see
  * "contest" - every other contest workload (never seen while searching)
  * "extra"   - batch sizes that are not in the contest set at all
"""

import glob
import json
import math
import os
import zlib
from dataclasses import dataclass, field

import torch

from . import DEFINITION, HEAD_SIZE, NUM_K_HEADS, NUM_Q_HEADS, NUM_V_HEADS

# Order of inputs and outputs in the contest definition (destination-passing style).
INPUT_NAMES = ["q", "k", "v", "state", "A_log", "a", "dt_bias", "b", "scale"]
OUTPUT_NAMES = ["output", "new_state"]

# Used only when the contest dataset is missing (e.g. on a laptop).
SYNTHETIC_BATCH_SIZES = [1, 4, 16, 32, 64, 128, 256]
# Batch sizes that are not in the contest set, for the "unseen inputs" transfer test.
EXTRA_BATCH_SIZES = [3, 33, 100, 768]
# Edge cases for the correctness suite.
EDGE_VARIANTS = ["zero_state", "big_state", "gate_closed", "gate_open"]


@dataclass
class Workload:
    uuid: str
    batch_size: int
    split: str = "contest"  # "tune", "contest", "extra", "synthetic" or "edge"
    variant: str = "default"  # an EDGE_VARIANTS entry for edge cases
    specs: dict = field(default_factory=dict)  # raw input specs from the dataset
    root: str = ""  # dataset root, for safetensors paths

    @property
    def label(self) -> str:
        v = "" if self.variant == "default" else f"/{self.variant}"
        return f"B={self.batch_size}{v} ({self.split})"


def dataset_path() -> str:
    return os.environ.get("FIB_DATASET_PATH", "")


def load_contest_workloads(path: str = "") -> list:
    """Read every workload line for our definition. Returns [] if the dataset is missing."""
    path = path or dataset_path()
    if not path or not os.path.isdir(path):
        return []
    files = glob.glob(os.path.join(path, "workloads", "**", "*.jsonl"), recursive=True)
    files = [f for f in files if "gdn" in f.lower()]
    found = {}
    for f in sorted(files):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                wl = obj.get("workload", obj)
                definition = obj.get("definition", wl.get("definition", DEFINITION))
                if definition != DEFINITION:
                    continue
                uuid = wl.get("uuid") or f"line{len(found)}"
                found[uuid] = Workload(
                    uuid=uuid,
                    batch_size=int(wl["axes"]["batch_size"]),
                    specs=wl.get("inputs", {}),
                    root=path,
                )
    return sorted(found.values(), key=lambda w: (w.batch_size, w.uuid))


def assign_splits(workloads: list, n_tune: int = 3) -> list:
    """Mark a few middle-sized contest workloads as "tune"; the smallest and largest stay hidden."""
    for w in workloads:
        w.split = "contest"
    sizes = sorted({w.batch_size for w in workloads})
    middle = sizes[1:-1] if len(sizes) > 2 else sizes
    if not middle:
        return workloads
    picks = []
    for frac in [0.25, 0.5, 0.75][:n_tune]:
        s = middle[min(len(middle) - 1, int(frac * len(middle)))]
        if s not in picks:
            picks.append(s)
    for s in picks:  # one workload per picked size
        next(w for w in workloads if w.batch_size == s).split = "tune"
    return workloads


def get_workloads(include_extra: bool = True) -> list:
    """All workloads for the main benchmark: contest (with splits) + extra sizes."""
    wls = load_contest_workloads()
    if wls:
        assign_splits(wls)
    else:
        print("[workloads] FIB_DATASET_PATH not set or empty -> using SYNTHETIC batch sizes")
        wls = [Workload(f"synthetic-B{b}", b, split="synthetic") for b in SYNTHETIC_BATCH_SIZES]
        for w in wls[2:5]:
            w.split = "tune"
    if include_extra:
        have = {w.batch_size for w in wls}
        wls += [Workload(f"extra-B{b}", b, split="extra") for b in EXTRA_BATCH_SIZES if b not in have]
    return wls


def tuning_workloads() -> list:
    """The only workloads the agent and the autotuner see while searching."""
    return [w for w in get_workloads(include_extra=False) if w.split == "tune"]


def edge_workloads() -> list:
    """Correctness-only cases: odd batch sizes and extreme gates/states."""
    wls = [Workload(f"edge-B{b}", b, split="edge") for b in [1, 3, 7, 100]]
    wls += [Workload(f"edge-{v}", 8, split="edge", variant=v) for v in EDGE_VARIANTS]
    return wls


def _seed_for(uuid: str) -> int:
    return zlib.crc32(uuid.encode()) & 0x7FFFFFFF


def _load_safetensors(root: str, spec: dict) -> torch.Tensor:
    from safetensors.torch import load_file

    return load_file(os.path.join(root, spec["path"]))[spec["tensor_key"]]


def make_inputs(w: Workload, device: str = "cuda") -> dict:
    """Build the 9 inputs for one workload, reproducibly (seeded by the workload's uuid)."""
    B, HQ, HK, HV, D = w.batch_size, NUM_Q_HEADS, NUM_K_HEADS, NUM_V_HEADS, HEAD_SIZE
    g = torch.Generator(device="cpu").manual_seed(_seed_for(w.uuid))
    bf16, f32 = torch.bfloat16, torch.float32

    def randn(*shape, dtype=f32):
        return torch.randn(*shape, generator=g, dtype=f32).to(dtype)

    k = torch.nn.functional.normalize(randn(B, 1, HK, D), p=2.0, dim=-1).to(bf16)
    x = {
        "q": randn(B, 1, HQ, D, dtype=bf16),
        "k": k,
        "v": randn(B, 1, HV, D, dtype=bf16),
        "state": randn(B, HV, D, D),
        "A_log": randn(HV) * 0.1,
        "a": (randn(B, 1, HV) * 0.1).to(bf16),
        "dt_bias": randn(HV) * 0.1,
        "b": randn(B, 1, HV, dtype=bf16),
        "scale": 1.0 / math.sqrt(D),
    }
    # Real tensors / fixed scalars from the dataset override the random ones.
    for name, spec in (w.specs or {}).items():
        kind = spec.get("type")
        if kind == "scalar":
            x[name] = float(spec["value"])
        elif kind == "safetensors":
            t = _load_safetensors(w.root, spec)
            x[name] = t.to(x[name].dtype) if isinstance(x.get(name), torch.Tensor) else t
    if not x["scale"]:  # the reference treats 0 / None as "use 1/sqrt(K)"
        x["scale"] = 1.0 / math.sqrt(D)

    # Edge-case variants
    if w.variant == "zero_state":
        x["state"].zero_()
    elif w.variant == "big_state":
        x["state"] *= 100.0
    elif w.variant == "gate_closed":  # g -> ~0 (forget everything), beta -> ~0 (write nothing)
        x["a"] = torch.full_like(x["a"], 10.0)
        x["b"] = torch.full_like(x["b"], -10.0)
    elif w.variant == "gate_open":  # g -> ~1 (keep everything), beta -> ~1 (full overwrite)
        x["a"] = torch.full_like(x["a"], -10.0)
        x["b"] = torch.full_like(x["b"], 10.0)

    return {n: (t.to(device).contiguous() if isinstance(t, torch.Tensor) else t) for n, t in x.items()}


def make_outputs(batch_size: int, device: str = "cuda") -> dict:
    B, HV, D = batch_size, NUM_V_HEADS, HEAD_SIZE
    return {
        "output": torch.zeros(B, 1, HV, D, dtype=torch.bfloat16, device=device),
        "new_state": torch.zeros(B, HV, D, D, dtype=torch.float32, device=device),
    }


def input_args(x: dict) -> list:
    """Inputs as a positional list, in contest order."""
    return [x[n] for n in INPUT_NAMES]
