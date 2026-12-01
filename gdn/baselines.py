"""Every method we benchmark, behind one interface.

A Method can be called two ways:
  * DPS (destination-passing style, like the contest): fn(*inputs, output, new_state)
  * returning:                                           output, new_state = fn(*inputs)

Groups (used in the tables):
  default  - plain PyTorch: the contest reference loop, and the same math batched
  library  - open-source kernels written by experts: FLA (Triton), FlashInfer (Hopper only)
  human    - our human-directed CUDA kernels v0, v1, v2
  autotune - v2 with knobs picked by random / grid search (filled in by scripts/autotune_baseline.py)
  agent    - kernels produced by OpenEvolve + Gemini (kernels/ai/*.py)
  bound    - not a real method: the time to just copy the state once (a lower bound on time)

If a method cannot run on this GPU, building it raises `Unavailable` with the reason, which
we record in the results instead of hiding it (e.g. FlashInfer on a T4).
"""

import glob
import importlib.util
import json
import os
import sys
import tempfile
from dataclasses import dataclass, field

import torch

from .reference import gdn_decode_reference, gdn_decode_torch
from .workloads import dataset_path, input_args

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KERNEL_DIR = os.path.join(REPO, "kernels")

HUMAN_KERNELS = {
    "human_v0_naive": "human_v0_naive.py",
    "human_v1_warp": "human_v1_warp.py",
    "human_v2_tuned": "human_v2_tuned.py",
}


class Unavailable(Exception):
    """This method cannot run here; the message says why."""


@dataclass
class Method:
    name: str
    group: str
    fn: object
    dps: bool
    slow: bool = False  # time with fewer iterations (the Python-loop reference)
    check: bool = True  # False for the copy bound, which does not compute the right answer
    note: str = ""
    cfg: dict = field(default_factory=dict)

    def run(self, x: dict, o: dict) -> dict:
        """Run once and return {"output", "new_state"}."""
        if self.dps:
            self.fn(*input_args(x), o["output"], o["new_state"])
            return o
        out, ns = self.fn(*input_args(x))
        return {"output": out, "new_state": ns}

    def bind(self, x: dict, o: dict):
        """A zero-argument callable for the timer (arguments bound once, outside the timed region)."""
        args = input_args(x)
        if self.dps:
            out, ns = o["output"], o["new_state"]
            return lambda: self.fn(*args, out, ns)
        return lambda: self.fn(*args)


# ---------------------------------------------------------------- default (PyTorch)

def torch_reference() -> Method:
    return Method("torch_reference", "default", gdn_decode_reference, dps=False, slow=True,
                  note="contest reference: Python loop over batch x heads")


def torch_batched() -> Method:
    return Method("torch_batched", "default", gdn_decode_torch, dps=False,
                  note="same math as batched PyTorch ops (eager)")


# ---------------------------------------------------------------- bound

def copy_bound() -> Method:
    def fn(q, k, v, state, A_log, a, dt_bias, b, scale, output, new_state):
        new_state.copy_(state)

    return Method("copy_bound", "bound", fn, dps=True, check=False,
                  note="just copies the state: no kernel can move less data")


# ---------------------------------------------------------------- our CUDA kernels

def cuda_kernel(path: str, name: str, group: str, cfg: dict = None, note: str = "") -> Method:
    from .cuda_runner import CudaKernel

    try:
        k = CudaKernel(path, cfg=cfg, name=name)
    except ImportError as e:
        raise Unavailable(f"CuPy is not installed: {e}")
    return Method(name, group, k, dps=True, note=note, cfg=dict(k.cfg))


def human(name: str, cfg: dict = None) -> Method:
    label = name if cfg is None else f"{name}[{_cfg_str(cfg)}]"
    return cuda_kernel(os.path.join(KERNEL_DIR, HUMAN_KERNELS[name]), label, "human", cfg)


def _cfg_str(cfg: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(cfg.items()))


# ---------------------------------------------------------------- library: FLA (Triton)

def fla_triton() -> Method:
    """flash-linear-attention's fused recurrent kernel: written by the FLA authors, used by
    vLLM / SGLang for Qwen3-Next. Same math: gate computed in-kernel from A_log/dt_bias/a,
    beta = sigmoid(b), state in k-last ("v first") layout."""
    try:
        from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd
    except Exception as e:
        raise Unavailable(f"fla-core not importable: {type(e).__name__}: {e}")

    def fn(q, k, v, state, A_log, a, dt_bias, b, scale):
        return fused_recurrent_gated_delta_rule_fwd(
            q=q, k=k, v=v, g=a, beta=b, A_log=A_log, dt_bias=dt_bias, scale=scale,
            initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=False,
            use_beta_sigmoid_in_kernel=True, state_v_first=True)

    return Method("fla_triton", "library", fn, dps=False,
                  note="flash-linear-attention fused_recurrent_gated_delta_rule (Triton, open source)")


# ---------------------------------------------------------------- library: FlashInfer

def flashinfer_baseline() -> Method:
    """The contest's own FlashInfer baseline wrapper, loaded from the dataset's solutions/ folder."""
    major, minor = torch.cuda.get_device_capability(0)
    hits = glob.glob(os.path.join(dataset_path(), "solutions", "**", "*gdn_decode_qk4_v8_d128_k_last*", "*.json"),
                     recursive=True)
    if not hits:
        raise Unavailable("baseline solution JSON not found in the dataset (set FIB_DATASET_PATH)")
    with open(hits[0]) as f:
        sol = json.load(f)
    spec = sol.get("spec", {})
    file_name, func_name = spec["entry_point"].split("::")
    tmp = tempfile.mkdtemp(prefix="fi_baseline_")
    for src in sol.get("sources", []):
        p = os.path.join(tmp, src["path"])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as fh:
            fh.write(src["content"])
    sys.path.insert(0, tmp)
    try:
        modspec = importlib.util.spec_from_file_location("fi_baseline", os.path.join(tmp, file_name))
        mod = importlib.util.module_from_spec(modspec)
        modspec.loader.exec_module(mod)
        fn = getattr(mod, func_name)
    except Exception as e:
        raise Unavailable(f"could not import FlashInfer wrapper ({type(e).__name__}: {str(e)[:200]}); "
                          f"FlashInfer's GDN decode requires SM90 (Hopper), this GPU is SM{major}{minor}")
    dps = bool(spec.get("destination_passing_style", True))
    note = f"contest baseline {sol.get('name', '')}; needs SM90+, this GPU is SM{major}{minor}"
    return Method("flashinfer", "library", fn, dps=dps, note=note)


# ---------------------------------------------------------------- registry

def build(name: str) -> Method:
    """Build a method by name. Raises Unavailable if it can't run here."""
    if name == "torch_reference":
        return torch_reference()
    if name == "torch_batched":
        return torch_batched()
    if name == "copy_bound":
        return copy_bound()
    if name == "fla_triton":
        return fla_triton()
    if name == "flashinfer":
        return flashinfer_baseline()
    if name in HUMAN_KERNELS:
        return human(name)
    if os.path.exists(name):  # a kernel file path, e.g. kernels/ai/full_seed1.py
        stem = os.path.splitext(os.path.basename(name))[0]
        group = "agent" if os.sep + "ai" + os.sep in os.path.abspath(name) else "human"
        return cuda_kernel(name, stem, group)
    raise ValueError(f"unknown method {name!r}")


BASELINE_METHODS = ["torch_reference", "torch_batched", "fla_triton", "flashinfer", "copy_bound"]
HUMAN_METHODS = list(HUMAN_KERNELS)


def ai_kernel_paths() -> list:
    return sorted(glob.glob(os.path.join(KERNEL_DIR, "ai", "*.py")))

