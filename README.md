# group08-gdn-kernels

**Human vs. AI-generated CUDA kernels for Gated DeltaNet decode**. CIS 4930 *ML for Computer Systems*, Group 8:
Maia Ryan, Cindy Castañon, Malak Taha.

## The question, and the answer

For the Gated DeltaNet (GDN) **decode** kernel (MLSys 2026 FlashInfer contest definition
`gdn_decode_qk4_v8_d128_k_last`), how does a kernel written by an **autonomous AI agent** (OpenEvolve + Gemini)
compare with a **human-directed** one, when the AI search and a plain **autotuner** get the **same budget**
(20 timed candidates) and the **same scorer**, on a free **Tesla T4**, against non-ML baselines?

**Headline:** at equal budget, the AI agent **did not beat plain search**. On a Tesla T4 (54 contest workloads,
n = 90 timed calls each, `results/tesla_t4/tables.md`), speedup over batched PyTorch (geometric mean):

| Method | Speedup vs PyTorch | Median % of peak bandwidth |
|---|---|---|
| Human v2, **autotuned** (grid best; random search with 20 configs found the same or equal) | **5.08×** (random: 5.08–5.11×) | 72.4% |
| Human v2, hand-picked default config | 4.86× | 66.5% |
| AI agent seeded from human v2 (3 seeds × 20 Gemini calls) | 4.78× [4.76–4.87] | 66.3% |
| FLA Triton kernel (open source) | 4.82× | 67.8% |
| AI agent from the naive kernel (3 seeds × 20 Gemini calls) | 1.72× [1.69–2.53] (naive v0: 0.49×) | 23.0% |
| FlashInfer | can't run on a T4 (its GDN decode needs SM90 / Hopper) | n/a |

- The seeded agent's search-time gains over its starting kernel (+5–11%) did not hold up when re-measured on all workloads. It beat the best non-ML
  method on 0–6% of workloads, so its search never pays for itself (break-even N* = never).
- Every kernel (human, autotuned, AI) passed all correctness checks: 928 benchmark checks plus 726 on contest, unseen and
  edge-case workloads.

What the searches found during search (search-time scores, `results/tesla_t4/`): `combined_score` is the geometric-mean
speedup over PyTorch on the 3 tuning workloads, measured with 2 × 20 calls, and re-measuring the same code moves it by
about 3–5%.

| Search (budget) | Runs | Best score: median [min–max] |
|---|---|---|
| Autotune grid over human v2's 40 configs (oracle) | 1 | 5.307 |
| Autotune random search, 20 configs | 3 seeds | 5.307 [5.147–5.307] |
| AI agent, *seeded* from human v2, 20 Gemini calls | 3 seeds | 5.042 [5.035–5.157] (seeds scored 4.535–4.905) |
| AI agent, *full* (from naive v0), 20 Gemini calls | 3 seeds | 1.600 [1.582–2.403] (seeds scored 0.439–0.485) |

Final latencies (n = 90 calls per method and workload; all 54 contest workloads, i.e. 3 tuning + 51 held-out, plus 4 unseen batch sizes) are in
`results/tesla_t4/tables.md` and the figures next to it.

## Reproduce the main table: one command

On a machine with an NVIDIA GPU (we used a free **Colab or Kaggle Tesla T4**), after the setup below:

```bash
python scripts/run_all.py
```

This benchmarks every method on every workload and writes `results/<gpu>/latency.csv`, `env.json`,
**`tables.md`** (report Tables 3–6) and **`fig_latency.png`, `fig_pct_peak.png`, `fig_agent_progress.png`**.
Each method runs in its own process. Methods already measured are skipped on a re-run (`--fresh` re-measures them).
Use `--quick` for a fast pipeline check (written to `results/<gpu>_quick/`), and `--tag NAME` to write to
`results/NAME/` (e.g. a second run on another platform). Tables and figures can be rebuilt without a GPU:
`python scripts/make_tables.py --results results/tesla_t4` and `python scripts/make_figures.py --results results/tesla_t4`.

## Setup (Colab or Kaggle)

Easiest: open **`notebooks/group08_gdn_runner.ipynb`**. On Colab use the "Open in Colab" badge; on Kaggle use File →
Import Notebook → GitHub. Run the cells in order; the notebook detects Colab or Kaggle by itself.

1. **GPU:** Colab → Runtime → Change runtime type → **T4 GPU**. Kaggle → Accelerator **GPU T4 x2** and **Internet On**.
2. **Code + packages** (Cell 1): `git clone https://github.com/maiaryan/group08-gdn-kernels.git && cd group08-gdn-kernels && pip install -r requirements.txt`.
   Colab already has torch, numpy, safetensors and CuPy.
3. **Exactly one CuPy build** (Cell 1b): it must match torch's CUDA version (Colab: `cupy-cuda13x`). If a second build
   such as `cupy-cuda12x` is installed, remove it:
   `pip uninstall -y cupy-cuda12x && pip install -q --force-reinstall --no-deps cupy-cuda13x`.
   Kaggle has no CuPy: install the build matching `torch.version.cuda`. Cell 1b does all of this automatically.
4. **Contest dataset** (Cell 2). Use `huggingface_hub.snapshot_download`, **not** `git clone`, since `git lfs` is missing on Colab:
   ```python
   from huggingface_hub import snapshot_download
   snapshot_download("flashinfer-ai/mlsys26-contest", repo_type="dataset", local_dir="/content/mlsys26-contest",
                     allow_patterns=["*gdn_decode_qk4_v8_d128_k_last*"])
   ```
   and set `FIB_DATASET_PATH=/content/mlsys26-contest`. Without it, the scripts refuse to score instead of silently
   using synthetic workloads.
5. **Gemini key** (only for the AI agent): add `GEMINI_API_KEY` to Colab Secrets or Kaggle Add-ons → Secrets
   (on Kaggle, tick its checkbox). Keys never go in code.

Checks: `python tests/test_math_cpu.py` (CPU math), `python scripts/check_env.py` (GPU, CuPy launch, timing),
`python scripts/smoke_test.py` (every method on 3 workloads), `python scripts/test_correctness.py [--quick]`
(all methods on contest, extra and edge-case workloads → `results/<gpu>/correctness.csv`).

## The searches (already run; results committed)

```bash
# Autotuner baseline: all 40 configs of human v2 + random search (20 configs x seeds 1 2 3). No LLM. ~2 min on a T4.
python scripts/autotune_baseline.py

# AI agent: one OpenEvolve run = 20 iterations = 20 Gemini calls (gemini-3.5-flash-lite, free tier: 50 calls/day/key).
python agent/run_agent.py --mode full   --seed 1      # starts from our naive kernel (v0)
python agent/run_agent.py --mode seeded --seed 1      # starts from our tuned kernel (v2 default config)
python agent/run_agent.py --mode seeded --seed 0 --iterations 3 --test   # short test, nothing copied to kernels/ai/

# Score any kernel file with the shared scorer, in its own process (prints one JSON line)
python scripts/eval_candidate.py agent/seed_human.py

# Summarize all agent runs (calls, measured tokens, wall clock, cost)
python agent/agent_stats.py
```

Each search is scored by the **same** function (`gdn/scoring.py`): the candidate must be correct
(|x − ref| ≤ 0.01 + 0.01·|ref| on both outputs) on the 3 tuning workloads (B = 8, 16, 32) and two edge cases (B = 3; gates
fully open), including a repeated launch into fresh buffers. Then `combined_score` = geometric mean of
T(PyTorch) / T(candidate). Wrong, crashing or non-compiling candidates score 0. Every candidate is compiled and timed in
a separate process, after a check that its Python part only imports `math`/`itertools` and doesn't touch files.
The searches never see the held-out contest workloads or the extra batch sizes (3, 33, 100, 768), which are used for the
transfer test.

## Methods compared

| Method | Group | What it is |
|---|---|---|
| `torch_reference` | default | The contest's PyTorch reference (Python loop over batch × heads) |
| `torch_batched` | default | The same math as batched PyTorch ops (the speedup baseline) |
| `fla_triton` | library | flash-linear-attention's `fused_recurrent_gated_delta_rule` (Triton), open-source expert kernel |
| `flashinfer` | library | The contest's FlashInfer baseline. Its GDN decode needs SM90 (Hopper); on a T4 it is recorded as unavailable |
| `human_v0_naive` → `human_v1_warp` → `human_v2_tuned` | human | Our CUDA kernels: one thread per row → one warp per row → vectorized, q/k reuse, several rows per warp, tunable |
| `human_v2_tuned[...]` | autotune | v2 with the configs picked by grid / random search |
| `full_seed<N>`, `seeded_seed<N>` | agent | Best kernel of each OpenEvolve run (`kernels/ai/`) |
| `copy_bound` | bound | Just `new_state.copy_(state)`: a reference point for moving the state once |

All our kernels are CUDA C compiled at run time with CuPy NVRTC (under a second per compile; the T4 has compute capability
7.5 and no native bf16, so bf16 values are passed as raw 16-bit integers). Timing uses CUDA events with a 256 MB L2 flush
before every call (cold cache), and reports the median, p25 and p75. The kernel is memory-bound, so we also report achieved
bandwidth as % of the T4's 320 GB/s peak.

## Repository layout

```
gdn/                    harness
  reference.py          contest reference + batched PyTorch version
  workloads.py          contest workloads (dataset), splits (tune / held-out / extra), edge cases, inputs
  cuda_runner.py        compile + launch a kernel module with CuPy NVRTC
  timing.py, hw.py      cold-L2 timer; GPU info, bytes moved, % of peak
  correctness.py        tolerance check (atol = rtol = 0.01)
  baselines.py          every method behind one interface
  bench.py              evaluate one method on one workload (check + time)
  scoring.py            the shared search scorer (agent and autotuner)
kernels/                human_v0_naive.py, human_v1_warp.py, human_v2_tuned.py;  ai/ = best AI kernels
agent/                  OpenEvolve config + prompt, seed programs, evaluator, run_agent.py, agent_stats.py
scripts/                run_all.py (the one command), make_tables.py, make_figures.py, autotune_baseline.py,
                        eval_candidate.py, test_correctness.py, smoke_test.py, check_env.py
results/                tesla_t4/ (main results), batch2_kaggle_t4/ (first GPU checks)
notebooks/              group08_gdn_runner.ipynb (Colab + Kaggle); group08_gdn_runner_kaggle_run.ipynb = the final run, with outputs
tests/                  test_math_cpu.py
```

## Reading `results/`

- `results/tesla_t4/tables.md`: report Tables 3–6 (main result, ablation, transfer and failures, cost and break-even N*)
- `results/tesla_t4/latency.csv`: one row per method × workload (median/p25/p75 µs, n, GB/s, % of peak, correct)
- `results/tesla_t4/env.json`: GPU, platform, software versions, git commit
- `results/tesla_t4/autotune_grid.csv`, `autotune_best.json`: all 40 v2 configs and the grid/random winners
- `results/tesla_t4/agent/<mode>_seed<N>.json`: one agent run (calls, measured tokens, wall clock, progress);
  `*_candidates.jsonl` has every candidate with its score, error and code
- `results/tesla_t4/agent_test/`, `agent_failed_attempts/`: a 3-iteration test run and an attempt rejected by the API,
  kept for the record and not counted
- See `results/tesla_t4/README.md` for details.

## Cost

$0: free Colab/Kaggle T4 GPUs and the free Gemini API tier. Each agent run used 20 Gemini calls; tokens are measured from
the API's usage field (`results/tesla_t4/agent/*.json`).

## Credits

- **Contest definition, reference implementation, workloads and FlashInfer baseline:** MLSys 2026 FlashInfer contest,
  dataset `flashinfer-ai/mlsys26-contest` on Hugging Face; FlashInfer and FlashInfer-Bench (Apache-2.0).
- **FLA** (flash-linear-attention, MIT): `fused_recurrent_gated_delta_rule`, used as an open-source baseline, not as our work.
- **OpenEvolve** (Apache-2.0): the evolutionary coding agent; **Gemini** (`gemini-3.5-flash-lite`) via Google AI Studio.
- Our code is MIT-licensed (see `LICENSE`).
