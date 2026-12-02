# AI-generated kernel: OpenEvolve + gemini-3.5-flash-lite, mode=full, seed=3.
# Best of 19 candidates (candidate #4, 0 = the seed program), combined_score=1.6000 on Tesla T4, 2026-12-02.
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

    const float4* row_v = (const float4*)row;
    const uint2* kh_v = (const uint2*)kh;
    const uint2* qh_v = (const uint2*)qh;
    float4* nrow_v = (float4*)nrow;

    // Preload and unpack k and q into arrays of registers to eliminate duplicate global loads and bit-shifts
    float k_vals[128];
    float q_vals[128];

    #pragma unroll 32
    for (int idx_4 = 0; idx_4 < 32; ++idx_4) {
        uint2 k_packed = kh_v[idx_4];
        uint2 q_packed = qh_v[idx_4];

        int base = idx_4 * 4;
        k_vals[base + 0] = bf2f((unsigned short)(k_packed.x & 0xffff));
        k_vals[base + 1] = bf2f((unsigned short)(k_packed.x >> 16));
        k_vals[base + 2] = bf2f((unsigned short)(k_packed.y & 0xffff));
        k_vals[base + 3] = bf2f((unsigned short)(k_packed.y >> 16));

        q_vals[base + 0] = bf2f((unsigned short)(q_packed.x & 0xffff));
        q_vals[base + 1] = bf2f((unsigned short)(q_packed.x >> 16));
        q_vals[base + 2] = bf2f((unsigned short)(q_packed.y & 0xffff));
        q_vals[base + 3] = bf2f((unsigned short)(q_packed.y >> 16));
    }

    float old_v_acc = 0.f;

    #pragma unroll 32
    for (int idx_4 = 0; idx_4 < 32; ++idx_4) {
        float4 r = row_v[idx_4];
        int base = idx_4 * 4;
        
        float k0 = k_vals[base + 0];
        float k1 = k_vals[base + 1];
        float k2 = k_vals[base + 2];
        float k3 = k_vals[base + 3];

        old_v_acc += g * (r.x * k0 + r.y * k1 + r.z * k2 + r.w * k3);
    }
    float old_v = old_v_acc;

    const float delta = beta * (bf2f(v[(size_t)bh * DV + j]) - old_v);

    float o_acc = 0.f;

    #pragma unroll 32
    for (int idx_4 = 0; idx_4 < 32; ++idx_4) {
        float4 r = row_v[idx_4];
        int base = idx_4 * 4;

        float k0 = k_vals[base + 0];
        float k1 = k_vals[base + 1];
        float k2 = k_vals[base + 2];
        float k3 = k_vals[base + 3];

        float q0 = q_vals[base + 0];
        float q1 = q_vals[base + 1];
        float q2 = q_vals[base + 2];
        float q3 = q_vals[base + 3];

        float s0 = g * r.x + delta * k0;
        float s1 = g * r.y + delta * k1;
        float s2 = g * r.z + delta * k2;
        float s3 = g * r.w + delta * k3;

        nrow_v[idx_4] = make_float4(s0, s1, s2, s3);

        o_acc += s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3;
    }
    out[(size_t)bh * DV + j] = f2bf(scale * o_acc);
}
"""


def launch_config(B):
    # One thread per state row: B * 8 heads * 128 rows threads, 128 threads per block.
    threads = 128
    rows = B * 8 * 128
    return ((rows + threads - 1) // threads,), (threads,)
# EVOLVE-BLOCK-END
