# Tables: Tesla T4 (kaggle), 2026-12-02 02:42, commit 9c83c15

Timing: 3 trials x 30 calls (n = 90), cold L2, median. Correctness: atol = rtol = 0.01 on both outputs.

## Table 3: Main result (contest workloads)

Speedup = geometric mean over the 54 contest workloads of T(torch_batched) / T(method). Win rate = share of contest workloads where the method beats the best *other* non-ML method (human kernels, autotuned v2, FLA). Rows with several runs show median [min–max] across seeds. N = timed calls per workload × workloads.

| Method | Group | Speedup vs PyTorch | Win rate vs best non-ML | Median % of peak BW | N | Search budget |
|---|---|---|---|---|---|---|
| torch_reference | default | 0.01 | 0% | 0.1 | 3 × 54 | — |
| torch_batched | default | 1.00 | 0% | 15.7 | 90 × 54 | — |
| fla_triton | library | 4.82 | 0% | 67.8 | 90 × 54 | — |
| flashinfer | library | unavailable: could not import FlashInfer wrapper (ModuleNotFoundError: No module named 'flashinfer'); FlashInfer's GDN decode requires SM90 (Hopper), this GPU is SM75 | | | | — |
| human_v0_naive | human | 0.49 | 0% | 7.2 | 90 × 54 | hand-written |
| human_v1_warp | human | 4.94 | 0% | 71.4 | 90 × 54 | hand-written |
| human_v2_tuned | human | 4.86 | 15% | 66.5 | 90 × 54 | hand-written |
| autotune grid best [ROWS=1,STREAMING=0,WARPS=8] | autotune | 5.08 | 37% | 72.4 | 90 × 54 | 40 configs, 2.0 min (oracle) |
| autotune random search (3 runs) | autotune | 5.08 [5.08–5.11] | 37 [33–37]% | 72.4 [72.3–72.4] | 90 × 54 each | 20 configs, 1.0 min (median) |
| AI agent, seeded (from v2) (3 runs) | agent | 4.78 [4.76–4.87] | 0 [0–6]% | 66.3 [66.2–66.4] | 90 × 54 each | 20 Gemini calls, 1.8 min (median) |
| AI agent, full (from v0) (3 runs) | agent | 1.72 [1.69–2.53] | 0 [0–0]% | 23.0 [22.9–35.9] | 90 × 54 each | 20 Gemini calls, 2.2 min (median) |
| state copy only (PyTorch copy_, reference point) | bound | 4.92 | 4% | 69.6 | 90 × 54 | — |

**Per run** (search score = what the search saw on the 3 tuning workloads, 2 × 20 calls; final = this table's measurement, 90 calls):

| Run | Search score (seed → best) | Final speedup, tuning workloads | Final speedup, all contest | Win rate | Correct candidates |
|---|---|---|---|---|---|
| agent full_seed1 | 0.485 → 2.403 | 2.33 | 2.53 | 0% | 20/20 |
| agent full_seed2 | 0.439 → 1.582 | 1.50 | 1.72 | 0% | 15/17 |
| agent full_seed3 | 0.477 → 1.600 | 1.47 | 1.69 | 0% | 16/19 |
| agent seeded_seed1 | 4.905 → 5.156 | 4.31 | 4.78 | 0% | 19/20 |
| agent seeded_seed2 | 4.816 → 5.035 | 4.33 | 4.76 | 0% | 19/19 |
| agent seeded_seed3 | 4.535 → 5.042 | 4.30 | 4.87 | 6% | 18/18 |
| autotune random seed 1 | → 5.307 | 4.64 | 5.08 | 37% | 20 configs |
| autotune random seed 2 | → 5.147 | 4.64 | 5.11 | 33% | 20 configs |
| autotune random seed 3 | → 5.307 | 4.64 | 5.08 | 37% | 20 configs |

## Table 4: Ablation (human kernel steps): % of peak memory bandwidth by batch size

Median over the contest workloads at each batch size. Higher is better.

| Step | B=1 | B=4 | B=8 | B=16 | B=32 | B=48 | B=64 | Speedup vs PyTorch |
|---|---|---|---|---|---|---|---|---|
| v0 naive (one thread per row) | 7.6 | 17.3 | 16.9 | 7.2 | 3.5 | 2.5 | 2.4 | 0.49 |
| v1 warp per row | 36.4 | 59.7 | 67.3 | 71.4 | 73.6 | 74.6 | 75.2 | 4.94 |
| v2 default (W4 R4 S1) | 38.7 | 66.5 | 64.4 | 66.2 | 68.7 | 70.2 | 70.8 | 4.86 |
| v2 random-search best, seed(s) 1,3 [ROWS=1,STREAMING=0,WARPS=8] | 39.7 | 62.7 | 67.8 | 72.4 | 74.6 | 75.6 | 75.9 | 5.08 |
| v2 random-search best, seed(s) 2 [ROWS=1,STREAMING=0,WARPS=4] | 39.9 | 62.9 | 68.1 | 72.4 | 74.6 | 75.5 | 75.9 | 5.11 |
| v2 grid best [ROWS=1,STREAMING=0,WARPS=8] | 39.7 | 62.7 | 67.8 | 72.4 | 74.6 | 75.6 | 75.9 | 5.08 |
| grid best with STREAMING flipped [ROWS=1,STREAMING=1,WARPS=8] | 39.0 | 61.7 | 67.8 | 71.5 | 73.3 | 73.7 | 74.1 | 4.99 |

## Table 5: Transfer to unseen inputs, and failures

### 5a. Speedup vs PyTorch by split (the search only saw the 3 tuning workloads)

| Method | Tuning (seen) | Held-out contest | Extra sizes 3/33/100/768 |
|---|---|---|---|
| fla_triton | 4.38 | 4.85 | 4.34 |
| human_v2_tuned | 4.30 | 4.89 | 4.34 |
| autotune grid [ROWS=1,STREAMING=0,WARPS=8] | 4.64 | 5.10 | 4.46 |
| full_seed1 | 2.33 | 2.54 | 2.20 |
| full_seed2 | 1.50 | 1.73 | 1.49 |
| full_seed3 | 1.47 | 1.70 | 1.48 |
| seeded_seed1 | 4.31 | 4.81 | 4.26 |
| seeded_seed2 | 4.33 | 4.79 | 4.30 |
| seeded_seed3 | 4.30 | 4.91 | 4.33 |

### 5b. Speedup vs PyTorch by batch size (geometric mean over workloads of that size)

| Method | B=1 | B=3 | B=4 | B=8 | B=16 | B=32 | B=33 | B=48 | B=64 | B=100 | B=768 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fla_triton | 7.35 | 5.62 | 5.14 | 4.75 | 4.32 | 4.11 | 4.12 | 4.04 | 4.00 | 3.94 | 3.89 |
| human_v2_tuned | 7.83 | 5.59 | 5.30 | 4.65 | 4.22 | 4.05 | 4.07 | 4.02 | 3.99 | 3.95 | 3.96 |
| autotune grid [ROWS=1,STREAMING=0,WARPS=8] | 7.98 | 5.05 | 5.00 | 4.90 | 4.61 | 4.41 | 4.40 | 4.33 | 4.28 | 4.22 | 4.21 |
| full_seed1 | 3.56 | 2.61 | 2.87 | 2.72 | 2.22 | 2.10 | 2.19 | 2.12 | 2.09 | 2.03 | 2.03 |
| full_seed2 | 2.91 | 1.79 | 1.83 | 1.63 | 1.47 | 1.41 | 1.42 | 1.40 | 1.40 | 1.40 | 1.38 |
| full_seed3 | 2.89 | 2.31 | 2.05 | 1.63 | 1.46 | 1.33 | 1.34 | 1.31 | 1.29 | 1.28 | 1.22 |
| seeded_seed1 | 7.41 | 5.47 | 5.18 | 4.77 | 4.22 | 4.00 | 4.01 | 3.95 | 3.92 | 3.89 | 3.87 |
| seeded_seed2 | 7.12 | 5.46 | 5.14 | 4.80 | 4.23 | 4.03 | 4.06 | 3.99 | 3.96 | 3.94 | 3.93 |
| seeded_seed3 | 7.98 | 5.57 | 5.29 | 4.65 | 4.21 | 4.05 | 4.07 | 4.02 | 3.99 | 3.95 | 3.94 |

### 5c. Worst case of each AI kernel vs the best non-ML method

| AI kernel | Worst workload | T(best non-ML) / T(AI) | Median over all workloads |
|---|---|---|---|
| full_seed1 | B=1 (contest) | 0.31 | 0.49 |
| full_seed2 | B=1 (contest) | 0.28 | 0.33 |
| full_seed3 | B=1 (contest) | 0.29 | 0.32 |
| seeded_seed1 | B=1 (contest) | 0.80 | 0.91 |
| seeded_seed2 | B=1 (contest) | 0.75 | 0.92 |
| seeded_seed3 | B=16 (contest) | 0.91 | 0.93 |

### 5d. Correctness failures

No correctness failures: 928 method × workload checks in latency.csv and 726 in correctness.csv all passed (atol = rtol = 0.01).

Methods that could not run here: **flashinfer**: unavailable: could not import FlashInfer wrapper (ModuleNotFoundError: No module named 'flashinfer'); FlashInfer's GDN decode requires SM90 (Hopper), this GPU is SM75

## Table 6: Cost of each search, and break-even N*

Actual cost is $0 (free Gemini tier, free GPU). Paid-equivalent = measured tokens × paid-tier price (agent/agent_stats.py). Saved/call = mean over contest workloads of the time saved per kernel call. N* = search wall clock ÷ saved/call (how many calls until the search pays for itself); 'never' = not faster on average. †Second comparison: for the AI agent, the best *other* non-ML method on each workload (the fair test); for the autotuner, v2's hand-picked default config (what tuning improves on).

| Search | Calls / configs | Tokens (prompt + completion) | Wall clock | Paid-equivalent $ | Saved/call vs PyTorch | N* vs PyTorch | Saved/call vs reference† | N* vs reference† |
|---|---|---|---|---|---|---|---|---|
| agent full_seed1 | 20 calls | 224,961 + 17,854 | 2.5 min | TODO (price) | 255.6 µs | 588,105 | -110.7 µs | never |
| agent full_seed2 | 20 calls | 233,239 + 28,128 | 2.2 min | TODO (price) | 147.6 µs | 884,287 | -218.7 µs | never |
| agent full_seed3 | 20 calls | 261,283 + 26,116 | 2.2 min | TODO (price) | 127.9 µs | 1,013,652 | -238.4 µs | never |
| agent seeded_seed1 | 20 calls | 286,028 + 12,859 | 2.3 min | TODO (price) | 356.7 µs | 385,183 | -9.6 µs | never |
| agent seeded_seed2 | 20 calls | 271,993 + 11,393 | 1.8 min | TODO (price) | 357.6 µs | 294,186 | -8.7 µs | never |
| agent seeded_seed3 | 20 calls | 292,298 + 15,917 | 1.8 min | TODO (price) | 358.3 µs | 303,912 | -7.9 µs | never |
| autotune grid (oracle) | 40 configs | — | 2.0 min | 0 | 366.0 µs | 332,782 | 7.7 µs | 15,900,474 |
| autotune random seed 1 | 20 configs | — | 1.0 min | 0 | 366.0 µs | 166,391 | 7.7 µs | 7,950,237 |
| autotune random seed 2 | 20 configs | — | 1.0 min | 0 | 366.0 µs | 165,837 | 7.7 µs | 7,908,220 |
| autotune random seed 3 | 20 configs | — | 1.0 min | 0 | 366.0 µs | 167,211 | 7.7 µs | 7,989,401 |

Agent wall clock includes Gemini response time; autotune wall clock is measurement time only (no LLM). Tokens are measured from the Gemini API's usage field.
