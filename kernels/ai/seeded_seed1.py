# AI-generated kernel: OpenEvolve + gemini-3.5-flash-lite, mode=seeded, seed=1.
# Best of 20 candidates (candidate #18, 0 = the seed program), combined_score=5.1565 on Tesla T4, 2026-12-01.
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
#define ROWS 8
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

    // Each lane owns columns 4*lane .. 4*lane+3 of every row: load its q and k values once.
    const size_t qk_offset = (size_t)(bb * HQ + hq) * DK;
    const float4 kk = bf16x4_to_float4(reinterpret_cast<const uint2*>(k + qk_offset)[lane]);
    const float4 qq = bf16x4_to_float4(reinterpret_cast<const uint2*>(q + qk_offset)[lane]);

    const int row0 = chunk * CHUNK + warp * ROWS;
    const size_t state_offset = (size_t)bh * DV + row0;
    const float4* src = reinterpret_cast<const float4*>(state     + state_offset * DK) + lane;
    float4*       dst = reinterpret_cast<float4*>      (new_state + state_offset * DK) + lane;

    // 1) issue all loads first (memory-level parallelism)
    float4 s[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        s[r] = LOAD4(src + r * (DK / 4));
        s[r].x *= g; s[r].y *= g; s[r].z *= g; s[r].w *= g;
    }

    // 2) compute old_v = dot(s, k) and reduce
    float ov[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        ov[r] = warp_sum(s[r].x * kk.x + s[r].y * kk.y + s[r].z * kk.z + s[r].w * kk.w);
    }

    // 3) rank-1 update, store the new row, and partial out = dot(s_new, q)
    const unsigned short* v_ptr = v + state_offset;
    unsigned short* out_ptr = out + state_offset;

    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float d = beta * (bf2f(v_ptr[r]) - ov[r]);
        float4 sr = s[r];
        const float dx = d * kk.x;
        const float dy = d * kk.y;
        const float dz = d * kk.z;
        const float dw = d * kk.w;
        sr.x += dx;
        sr.y += dy;
        sr.z += dz;
        sr.w += dw;
        STORE4(dst + r * (DK / 4), sr);
        const float o_val = warp_sum(sr.x * qq.x + sr.y * qq.y + sr.z * qq.z + sr.w * qq.w);
        if (lane == 0) {
            out_ptr[r] = f2bf(scale * o_val);
        }
    }
}
"""


def launch_config(B):
    # Must match the #defines at the top of CUDA_SRC: WARPS=4 warps per block, each warp handles
    # ROWS=8 rows, so one block covers 32 rows and each (batch, head) needs 128/32 = 4 blocks.
    return (B * 8 * 4,), (128,)
# EVOLVE-BLOCK-END
