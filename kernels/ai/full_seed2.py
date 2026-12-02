# AI-generated kernel: OpenEvolve + gemini-3.5-flash-lite, mode=full, seed=2.
# Best of 17 candidates (candidate #7, 0 = the seed program), combined_score=1.5820 on Tesla T4, 2026-12-01.
# Written by agent/run_agent.py; do not edit by hand.
"""Seed program for the OpenEvolve agent (full mode). Starts from our naive kernel (human v0).

Generated once from kernels/human_v0_naive.py; committed as static text so every agent run starts from the same code.

RULES (also in the system prompt of agent/config_flashlite.yaml):
  * Only the code between EVOLVE-BLOCK-START and EVOLVE-BLOCK-END may change.
  * CUDA_SRC must define exactly this kernel (name and argument order are fixed):
      extern "C" __global__ void gdn_decode(
          const unsigned short* q, const unsigned short* k, const unsigned short* v,
          const float* state, const float* A_log, const unsigned short* a, const float* dt_bias,
          const unsigned short* b, float scale, unsigned short* out, float* new_state, int B)
    bf16 tensors arrive as raw unsigned short bits. Compiled with NVRTC for sm_75 (Tesla T4), no #include.
  * launch_config(B) returns (grid, block) as tuples, or (grid, block, shared_mem_bytes). At most 1024
    threads per block. Every batch size B from 1 to 768 must work.
  * Python part: plain assignments and functions only; imports limited to math and itertools.
"""

# EVOLVE-BLOCK-START
CUDA_SRC = r"""
#define HQ 4
#define HV 8
#define DK 128
#define DV 128

// bf16 values arrive as raw 16-bit integers; these two helpers convert them.
__device__ __forceinline__ float bf2f(unsigned short x) { return __uint_as_float(((unsigned int)x) << 16); }
__device__ __forceinline__ unsigned short f2bf(float f) {           // round to nearest even, like PyTorch
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((u >> 16) | 0x40u);  // keep NaN a NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}
__device__ __forceinline__ float softplus_f(float x) { return x > 20.f ? x : log1pf(expf(x)); }

extern "C" __global__ void gdn_decode(
    const unsigned short* q, const unsigned short* k, const unsigned short* v,
    const float* state, const float* A_log, const unsigned short* a, const float* dt_bias,
    const unsigned short* b, float scale, unsigned short* out, float* new_state, int B)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)B * HV * DV) return;
    const int j  = (int)(idx % DV);        // which row of the state (a V index)
    const int bh = (int)(idx / DV);        // batch * HV + head
    const int hv = bh % HV;
    const int bb = bh / HV;
    const int hq = hv / (HV / HQ);         // GVA: 2 value heads share each q/k head

    // Gates (recomputed by every thread; cheap compared to the memory traffic)
    const float g    = expf(-expf(A_log[hv]) * softplus_f(bf2f(a[bh]) + dt_bias[hv]));
    const float beta = 1.f / (1.f + expf(-bf2f(b[bh])));

    const unsigned short* qh = q + (size_t)(bb * HQ + hq) * DK;
    const unsigned short* kh = k + (size_t)(bb * HQ + hq) * DK;
    const float* row  = state     + ((size_t)bh * DV + j) * DK;
    float*       nrow = new_state + ((size_t)bh * DV + j) * DK;

    // Vectorized loads/stores using float4 for the state row (128 elements = 32 float4)
    // Each thread handles one row (j) of size 128. Since 128 elements = 128 floats = 512 bytes,
    // and DK=128, we can unroll or loop using float4.
    const float4* row_v4 = (const float4*)row;
    float4* nrow_v4 = (float4*)nrow;

    // Load k and q into local memory using __ldg for read-only caching
    float k_f[128];
    float q_f[128];
    #pragma unroll
    for (int i = 0; i < DK; ++i) {
        k_f[i] = bf2f(__ldg(kh + i));
        q_f[i] = bf2f(__ldg(qh + i));
    }

    float old_v = 0.f;
    float s_arr[128];

    // First pass: compute old_v using float4 loads for state with __ldg semantics via casting
    #pragma unroll
    for (int vec = 0; vec < 32; ++vec) {
        // Load using __ldg equivalent via pointer casting
        const float4 r4 = __ldg(row_v4 + vec);
        int base = vec * 4;
        old_v += g * r4.x * k_f[base + 0];
        old_v += g * r4.y * k_f[base + 1];
        old_v += g * r4.z * k_f[base + 2];
        old_v += g * r4.w * k_f[base + 3];
    }

    const float delta = beta * (bf2f(v[(size_t)bh * DV + j]) - old_v);

    float o = 0.f;
    #pragma unroll
    for (int vec = 0; vec < 32; ++vec) {
        const float4 r4 = __ldg(row_v4 + vec);
        int base = vec * 4;
        float4 ns4;
        ns4.x = g * r4.x + delta * k_f[base + 0];
        ns4.y = g * r4.y + delta * k_f[base + 1];
        ns4.z = g * r4.z + delta * k_f[base + 2];
        ns4.w = g * r4.w + delta * k_f[base + 3];

        // Store new state using standard vector assignment
        nrow_v4[vec] = ns4;

        o += ns4.x * q_f[base + 0];
        o += ns4.y * q_f[base + 1];
        o += ns4.z * q_f[base + 2];
        o += ns4.w * q_f[base + 3];
    }

    out[(size_t)bh * DV + j] = f2bf(scale * o);
}
"""


def launch_config(B):
    # One thread per state row: B * 8 heads * 128 rows threads, 128 threads per block.
    threads = 128
    rows = B * 8 * 128
    return ((rows + threads - 1) // threads,), (threads,)
# EVOLVE-BLOCK-END
