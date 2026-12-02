# Results on Tesla T4

Search results for Batch 3 (autotuner + AI agent), 2026-12-01, code at commit `2ba8ed6` or later, openevolve 0.4.1,
model `gemini-3.5-flash-lite`. Autotune and seed 1 (Maia) ran on **Kaggle, GPU T4 x2** (scripts use GPU 0); seed 2 (Cindy)
and seed 3 (Malak) ran on **Colab's T4**. Each run's `platform` field records which.

`combined_score` = geometric mean over the tuning workloads (B = 8, 16, 32) of the speedup over PyTorch
(`torch_batched`); 0 if wrong. Same scorer for the agent and the autotuner (`gdn/scoring.py`). Each score is
measured once (2 trials x 20 calls), and the same code re-measured varies by about 3-5%, so smaller differences
are within noise. Final latencies (n = 90, all workloads) come from `scripts/run_all.py` (Batch 4).

| File | What it is |
|---|---|
| `autotune_grid.csv` | All 40 configs of human v2 (WARPS x ROWS x STREAMING): score, per-B speedup / latency / % of peak |
| `autotune_best.json` | Grid best (oracle) + random search (20 configs = agent budget) for seeds 1, 2, 3 |
| `agent/<mode>_seed<N>.json` | One agent run: score, wall clock, Gemini calls, measured tokens, progress curve |
| `agent/<mode>_seed<N>_candidates.jsonl` | Every candidate of that run: score, stage, error, and its full code |
| `agent_test/` | The 3-iteration test run (seed 0). A pipeline check only, **not** a result |
| `agent_failed_attempts/` | Cindy's first seed-2 try, rejected by the API (invalid key, 0 successful calls). Not a run; see its README |

The best kernel of each real agent run is in `kernels/ai/<mode>_seed<N>.py`.

All runs (Maia = seed 1, Cindy = seed 2, Malak = seed 3). Search-time scores; the final numbers come from `run_all.py`:

| Search | Budget | Best score | Notes |
|---|---|---|---|
| Autotune grid (oracle) | 40 configs | 5.307 (W8 R1 S0) | all 40 correct, 2.0 min measured |
| Autotune random, seeds 1 / 2 / 3 | 20 configs each | 5.307 / 5.147 / 5.307 | ~1.0 min each |
| Agent `full` (from v0), seed 1 | 20 Gemini calls | 2.403 (seed 0.485) | 20/20 correct, 2.5 min |
| Agent `full` (from v0), seed 2 | 20 Gemini calls | 1.582 (seed 0.439) | 15/17 correct (1 compile error, 1 wrong at B=3), 2.2 min |
| Agent `full` (from v0), seed 3 | 20 Gemini calls | 1.600 (seed 0.477) | 16/19 correct (3 compile errors), 2.2 min |
| Agent `seeded` (from v2 default), seed 1 | 20 Gemini calls | 5.157 (seed 4.905) | 19/20 correct, 2.3 min |
| Agent `seeded` (from v2 default), seed 2 | 20 Gemini calls | 5.035 (seed 4.816) | 19/19 correct, 1.8 min |
| Agent `seeded` (from v2 default), seed 3 | 20 Gemini calls | 5.042 (seed 4.535) | 18/18 correct, 1.8 min |
