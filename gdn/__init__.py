"""Group 8: Human vs. AI-generated kernels for Gated DeltaNet decode.

Contest definition: gdn_decode_qk4_v8_d128_k_last (MLSys 2026 FlashInfer contest, Track C).
"""

DEFINITION = "gdn_decode_qk4_v8_d128_k_last"
NUM_Q_HEADS = 4
NUM_K_HEADS = 4
NUM_V_HEADS = 8
HEAD_SIZE = 128

# Correctness tolerance used by FlashInfer-Bench by default (bench/config.py: atol=rtol=1e-2)
ATOL = 1e-2
RTOL = 1e-2
