# Batch 2 check run (Kaggle T4, 2026-12-01)

First GPU run of the human kernels (v0, v1, v2) and the baselines, at commit `1dfec50`.
Run on Kaggle (GPU T4 x2, scripts use GPU 0) because Colab's free GPU limit was reached.

**These are sanity checks, not final results.** The final latency tables come from `scripts/run_all.py` (Batch 4).

| File | What it is |
|---|---|
| `check_env.txt` | Notebook Cell 4: CPU math checks + environment (torch 2.11.0+cu130, cupy 14.0.1, triton 3.6.0, fla-core 0.6.0) |
| `smoke_test.txt` | Cell 5: every method on B = 1, 16, 64; correctness + timing (2 trials x 20 calls) |
| `correctness_quick.txt` | Cell 6: pass count per method over 16 workloads |
| `correctness.csv` | Cell 6: one row per (method, workload), with max abs/rel error |

What it showed:
- v0, v1, v2, torch_batched and FLA pass all 16 correctness workloads (contest sizes, extra sizes 3/33/100/768, edge cases).
- FlashInfer can't run on a T4 (needs SM90 / Hopper); recorded as UNAVAILABLE.
- FLA's Triton kernel runs on the T4 (sm_75) with triton 3.6.0.
- In this run, v1 was faster than v2 with its hand-picked default config at B = 16 and 64; v2 was fastest at B = 1. v2 is not autotuned yet.
- v1 was slightly faster than `copy_bound` at B = 16 and 64, so `copy_bound` (PyTorch's own `copy_`) is a reference point, not a strict lower bound on time.

A `max_rel_err` above 0.01 can still pass: the check is |x - ref| <= 0.01 + 0.01·|ref| per element, and large
relative errors only occur where the reference value is near zero.
