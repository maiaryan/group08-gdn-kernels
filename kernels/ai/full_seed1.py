# AI-generated kernel: OpenEvolve + gemini-3.5-flash-lite, mode=full, seed=1.
# Best of 20 candidates (candidate #20, 0 = the seed program), combined_score=2.4028 on Tesla T4, 2026-12-01.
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

__device__ __forceinline__ void decode_load_bf16_4(const unsigned short* ptr, float* out_val) {
    uint2 val = __ldg(reinterpret_cast<const uint2*>(ptr));
    out_val[0] = bf2f(val.x & 0xffff);
    out_val[1] = bf2f(val.x >> 16);
    out_val[2] = bf2f(val.y & 0xffff);
    out_val[3] = bf2f(val.y >> 16);
}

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

    // Gates
    const float g    = expf(-expf(A_log[hv]) * softplus_f(bf2f(a[bh]) + dt_bias[hv]));
    const float beta = 1.f / (1.f + expf(-bf2f(b[bh])));

    const unsigned short* qh = q + (size_t)(bb * HQ + hq) * DK;
    const unsigned short* kh = k + (size_t)(bb * HQ + hq) * DK;
    const float* row  = state     + ((size_t)bh * DV + j) * DK;
    float*       nrow = new_state + ((size_t)bh * DV + j) * DK;

    float r_arr[DK];
    float old_v = 0.f;
    #pragma unroll
    for (int i = 0; i < DK; i += 4) {
        float4 r = __ldg(reinterpret_cast<const float4*>(row + i));
        r_arr[i + 0] = r.x;
        r_arr[i + 1] = r.y;
        r_arr[i + 2] = r.z;
        r_arr[i + 3] = r.w;

        float4 k_vals;
        decode_load_bf16_4(kh + i, &k_vals.x);
        old_v += g * (r.x * k_vals.x + r.y * k_vals.y + r.z * k_vals.z + r.w * k_vals.w);
    }
    const float delta = beta * (bf2f(v[(size_t)bh * DV + j]) - old_v);

    float o = 0.f;
    #pragma unroll
    for (int i = 0; i < DK; i += 4) {
        float4 r;
        r.x = r_arr[i + 0];
        r.y = r_arr[i + 1];
        r.z = r_arr[i + 2];
        r.w = r_arr[i + 3];

        float4 q_vals, k_vals;
        decode_load_bf16_4(qh + i, &q_vals.x);
        decode_load_bf16_4(kh + i, &k_vals.x);

        float4 s;
        s.x = g * r.x + delta * k_vals.x;
        s.y = g * r.y + delta * k_vals.y;
        s.z = g * r.z + delta * k_vals.z;
        s.w = g * r.w + delta * k_vals.w;

        *reinterpret_cast<float4*>(nrow + i) = s;
        o += s.x * q_vals.x + s.y * q_vals.y + s.z * q_vals.z + s.w * q_vals.w;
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
