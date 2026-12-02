# Failed agent attempts (kept for the record, not counted as runs)

Cindy's first try at seed 2 (Colab T4, 2026-12-01 ~23:41-23:44 UTC) failed because the Gemini API key was rejected
(`Error code: 400 - Invalid Auth key`):

- `full_seed2_prev20261201_235102.json` / `full_seed2_candidates_prev20261201_235102.jsonl`: the full-mode run.
  Only the seed program was scored (0.442); 3 LLM calls in a row failed, so `run_agent.py` stopped it on its own.
  **0 successful Gemini calls, 0 AI candidates.**
- `seeded_seed2_candidates_prev20261201_235313.jsonl`: the seeded-mode run. Only the seed program was scored (4.755), then it
  was stopped by hand (no summary JSON was written).

After the key was fixed, both modes were run once each. Those are the real seed-2 runs in `../agent/`. No run was
repeated to get a better score. The kernel this failed run wrote was an unchanged copy of `agent/seed_naive.py`, so it is
not included in `kernels/ai/` (it would otherwise be benchmarked as an AI kernel).
