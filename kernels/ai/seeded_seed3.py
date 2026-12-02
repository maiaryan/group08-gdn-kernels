# AI-generated kernel: OpenEvolve + gemini-3.5-flash-lite, mode=seeded, seed=3.
# Best of 18 candidates (candidate #5, 0 = the seed program), combined_score=5.0417 on Tesla T4, 2026-12-02.
# Written by agent/run_agent.py; do not edit by hand.
"""Seed program for the OpenEvolve agent (seeded mode). Starts from our tuned kernel (human v2, DEFAULT_CONFIG {'WARPS': 4, 'ROWS': 4, 'STREAMING': 1}).

Generated once from kernels/human_v2_tuned.py build_source(DEFAULT_CONFIG); committed as static text so every agent run starts from the same code.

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
#define WARPS 4
#define ROWS 4
#define STREAMING 1

#define HQ 4
#define HV 8
#define DK 128
#define DV 128
#define CHUNK (WARPS * ROWS)          // rows handled by one block
#define NCHUNK (DV / CHUNK)           // blocks per (batch, head)

#if STREAMING
  #define LOAD4(p)     __ldcs(p)
  #define STORE4(p, x) __stcs(p, x)
#else
  #define LOAD4(p)     __ldg(p)
  #define STORE4(p, x) (*(p) = (x))
#endif

__device__ __forceinline__ float bf2f(unsigned short x) { return __uint_as_float(((unsigned int)x) << 16); }
__device__ __forceinline__ unsigned short f2bf(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}
__device__ __forceinline__ float softplus_f(float x) { return x > 20.f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
// 4 packed bf16 values (8 bytes) -> 4 floats
__device__ __forceinline__ float4 bf16x4_to_float4(uint2 r) {
    return make_float4(bf2f((unsigned short)(r.x & 0xffffu)), bf2f((unsigned short)(r.x >> 16)),
                       bf2f((unsigned short)(r.y & 0xffffu)), bf2f((unsigned short)(r.y >> 16)));
}

extern "C" __global__ void __launch_bounds__(WARPS * 32) gdn_decode(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v, const float* __restrict__ state,
    const float* __restrict__ A_log, const unsigned short* __restrict__ a,
    const float* __restrict__ dt_bias, const unsigned short* __restrict__ b, float scale,
    unsigned short* __restrict__ out, float* __restrict__ new_state, int B)
{
    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int chunk = blockIdx.x % NCHUNK;
    const int bh    = blockIdx.x / NCHUNK;          // batch * HV + head
    if (bh >= B * HV) return;
    const int hv = bh % HV;
    const int bb = bh / HV;
    const int hq = hv / (HV / HQ);

    const float g    = expf(-expf(A_log[hv]) * softplus_f(bf2f(a[bh]) + dt_bias[hv]));
    const float beta = 1.f / (1.f + expf(-bf2f(b[bh])));

    // Each lane owns columns 4*lane .. 4*lane+3 of every row: load its q and k values once with cache hints.
    const uint2* k_ptr = reinterpret_cast<const uint2*>(k + (size_t)(bb * HQ + hq) * DK) + lane;
    const uint2* q_ptr = reinterpret_cast<const uint2*>(q + (size_t)(bb * HQ + hq) * DK) + lane;
    const float4 kk = bf16x4_to_float4(LOAD4(k_ptr));
    const float4 qq = bf16x4_to_float4(LOAD4(q_ptr));

    const int row0 = chunk * CHUNK + warp * ROWS;
    const float4* src = reinterpret_cast<const float4*>(state     + ((size_t)bh * DV + row0) * DK) + lane;
    float4*       dst = reinterpret_cast<float4*>      (new_state + ((size_t)bh * DV + row0) * DK) + lane;

    // 1) issue all loads first (memory-level parallelism)
    float4 s[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) s[r] = LOAD4(src + r * (DK / 4));

    // 2) decay and old_v = dot(s, k), reduced across the warp
    float ov[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        s[r].x *= g; s[r].y *= g; s[r].z *= g; s[r].w *= g;
        ov[r] = s[r].x * kk.x + s[r].y * kk.y + s[r].z * kk.z + s[r].w * kk.w;
    }
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) ov[r] = warp_sum(ov[r]);

    // 3) rank-1 update, store the new row, and partial out = dot(s_new, q)
    float o[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float d = beta * (bf2f(v[(size_t)bh * DV + row0 + r]) - ov[r]);
        s[r].x += d * kk.x; s[r].y += d * kk.y; s[r].z += d * kk.z; s[r].w += d * kk.w;
        STORE4(dst + r * (DK / 4), s[r]);
        o[r] = s[r].x * qq.x + s[r].y * qq.y + s[r].z * qq.z + s[r].w * qq.w;
    }
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) o[r] = warp_sum(o[r]);

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) out[(size_t)bh * DV + row0 + r] = f2bf(scale * o[r]);
    }
}
"""


def launch_config(B):
    # Must match the #defines at the top of CUDA_SRC: WARPS=4 warps per block, each warp handles
    # ROWS=4 rows, so one block covers 16 rows and each (batch, head) needs 128/16 = 8 blocks.
    return (B * 8 * 8,), (128,)
# EVOLVE-BLOCK-END
