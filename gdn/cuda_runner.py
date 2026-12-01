"""Compile and launch our CUDA kernels (human-written and AI-generated) from Python.

Every kernel file in kernels/ is a small Python module that provides:
    CUDA_SRC                 a string of CUDA C code, OR build_source(cfg) -> string
    launch_config(B[, cfg])  -> (grid, block) or (grid, block, shared_mem_bytes)
    DEFAULT_CONFIG           (optional) dict of tuning knobs for build_source / launch_config

The CUDA code must define this exact function (bf16 values are passed as raw 16-bit integers,
so the code needs no headers and compiles on any GPU, including the T4 and P100):

    extern "C" __global__ void gdn_decode(
        const unsigned short* q,      // bf16 [B, 1, 4, 128]
        const unsigned short* k,      // bf16 [B, 1, 4, 128]
        const unsigned short* v,      // bf16 [B, 1, 8, 128]
        const float* state,           // fp32 [B, 8, 128 (V), 128 (K)]   k-last layout
        const float* A_log,           // fp32 [8]
        const unsigned short* a,      // bf16 [B, 1, 8]
        const float* dt_bias,         // fp32 [8]
        const unsigned short* b,      // bf16 [B, 1, 8]
        float scale,
        unsigned short* out,          // bf16 [B, 1, 8, 128]   (written)
        float* new_state,             // fp32 [B, 8, 128, 128] (written)
        int B)

We compile with CuPy's runtime compiler (NVRTC). It takes well under a second per kernel and
needs no nvcc/ninja, which keeps every AI-agent iteration fast. CuPy is preinstalled on Colab.
"""

import hashlib
import importlib.util
import inspect
import os
import warnings

import numpy as np
import torch

KERNEL_NAME = "gdn_decode"
warnings.filterwarnings("ignore", message=".*ExternalStream is deprecated.*")


def load_module(path: str):
    """Import a kernel file by path (each path gets its own module name)."""
    path = os.path.abspath(path)
    name = "kernel_" + hashlib.md5(path.encode()).hexdigest()[:10]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def get_source(mod, cfg: dict) -> str:
    if hasattr(mod, "build_source"):
        return mod.build_source(cfg)
    return mod.CUDA_SRC


def get_launch(mod, batch_size: int, cfg: dict):
    fn = mod.launch_config
    n_params = len(inspect.signature(fn).parameters)
    res = fn(batch_size, cfg) if n_params >= 2 else fn(batch_size)
    grid, block = res[0], res[1]
    smem = int(res[2]) if len(res) > 2 else 0
    grid = tuple(int(g) for g in (grid if isinstance(grid, (tuple, list)) else (grid,)))
    block = tuple(int(b) for b in (block if isinstance(block, (tuple, list)) else (block,)))
    if int(np.prod(block)) > 1024:
        raise ValueError(f"block {block} has more than 1024 threads")
    if min(grid) < 1 or min(block) < 1:
        raise ValueError(f"bad launch config grid={grid} block={block}")
    return grid, block, smem


def _ptr(t: torch.Tensor):
    return np.uint64(t.data_ptr())


EXPECTED_DTYPES = {
    "q": torch.bfloat16, "k": torch.bfloat16, "v": torch.bfloat16, "state": torch.float32,
    "A_log": torch.float32, "a": torch.bfloat16, "dt_bias": torch.float32, "b": torch.bfloat16,
    "output": torch.bfloat16, "new_state": torch.float32,
}


class CudaKernel:
    """A compiled kernel you call like the contest's DPS function:
    kernel(q, k, v, state, A_log, a, dt_bias, b, scale, output, new_state)
    """

    dps = True  # destination-passing style: writes into output / new_state

    def __init__(self, path_or_module, cfg: dict = None, name: str = None):
        import cupy as cp  # imported here so CPU-only machines can still import this file

        self._cp = cp
        mod = load_module(path_or_module) if isinstance(path_or_module, str) else path_or_module
        self.mod = mod
        self.cfg = dict(cfg) if cfg is not None else dict(getattr(mod, "DEFAULT_CONFIG", {}) or {})
        self.name = name or getattr(mod, "__name__", "kernel")
        self.source = get_source(mod, self.cfg)
        # Compiles now. A bad kernel raises cupy.cuda.compiler.CompileException with the NVRTC log.
        self._module = cp.RawModule(code=self.source, options=("-std=c++14",))
        self._fn = self._module.get_function(KERNEL_NAME)
        self._streams = {}
        self._checked = False

    def _validate(self, tensors: dict):
        for n, t in tensors.items():
            if not t.is_cuda or not t.is_contiguous():
                raise ValueError(f"{n} must be a contiguous CUDA tensor")
            if t.dtype != EXPECTED_DTYPES[n]:
                raise ValueError(f"{n} has dtype {t.dtype}, expected {EXPECTED_DTYPES[n]}")
        self._checked = True

    def __call__(self, q, k, v, state, A_log, a, dt_bias, b, scale, output, new_state):
        if not self._checked:
            self._validate(dict(q=q, k=k, v=v, state=state, A_log=A_log, a=a, dt_bias=dt_bias,
                                b=b, output=output, new_state=new_state))
        B = q.shape[0]
        grid, block, smem = get_launch(self.mod, B, self.cfg)
        s = torch.cuda.current_stream().cuda_stream
        stream = self._streams.get(s)
        if stream is None:
            stream = self._streams[s] = self._cp.cuda.ExternalStream(s)
        args = (_ptr(q), _ptr(k), _ptr(v), _ptr(state), _ptr(A_log), _ptr(a), _ptr(dt_bias), _ptr(b),
                np.float32(scale), _ptr(output), _ptr(new_state), np.int32(B))
        with stream:
            self._fn(grid, block, args, shared_mem=smem)
