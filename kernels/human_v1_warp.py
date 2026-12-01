"""Human kernel v1 (warp per row): fix memory coalescing.

Change from v0: a whole warp (32 threads) now works on ONE row. Lane l handles columns
l, l+32, l+64, l+96, so each load instruction reads 32 neighbouring floats = one 128-byte
cache line (coalesced). The two dot products become warp reductions (__shfl_xor_sync), and the
row is kept in registers, so it is read from memory once instead of twice.

Still not ideal: scalar 4-byte loads, q/k are re-read for every row, and the gates are
recomputed by every warp.
"""

DEFAULT_CONFIG = {}

CUDA_SRC = r"""
#define HQ 4
#define HV 8
#define DK 128
#define DV 128
#define WARPS_PER_BLOCK 8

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

extern "C" __global__ void gdn_decode(
    const unsigned short* q, const unsigned short* k, const unsigned short* v,
    const float* state, const float* A_log, const unsigned short* a, const float* dt_bias,
    const unsigned short* b, float scale, unsigned short* out, float* new_state, int B)
{
    const int lane = threadIdx.x & 31;
    const long long w = (long long)blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5);  // global row id
    if (w >= (long long)B * HV * DV) return;   // whole warp exits together
    const int j  = (int)(w % DV);
    const int bh = (int)(w / DV);
    const int hv = bh % HV;
    const int bb = bh / HV;
    const int hq = hv / (HV / HQ);

    const float g    = expf(-expf(A_log[hv]) * softplus_f(bf2f(a[bh]) + dt_bias[hv]));
    const float beta = 1.f / (1.f + expf(-bf2f(b[bh])));

    const unsigned short* qh = q + (size_t)(bb * HQ + hq) * DK;
    const unsigned short* kh = k + (size_t)(bb * HQ + hq) * DK;
    const float* row  = state     + ((size_t)bh * DV + j) * DK;
    float*       nrow = new_state + ((size_t)bh * DV + j) * DK;

    float s[4], kk[4], qq[4];
    float part = 0.f;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int i = lane + 32 * t;           // coalesced: lanes read neighbouring floats
        kk[t] = bf2f(kh[i]);
        qq[t] = bf2f(qh[i]);
        s[t]  = g * row[i];
        part += s[t] * kk[t];
    }
    const float old_v = warp_sum(part);
    const float delta = beta * (bf2f(v[(size_t)bh * DV + j]) - old_v);

    float o = 0.f;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        s[t] += delta * kk[t];
        nrow[lane + 32 * t] = s[t];
        o += s[t] * qq[t];
    }
    o = warp_sum(o);
    if (lane == 0) out[(size_t)bh * DV + j] = f2bf(scale * o);
}
"""


def launch_config(B):
    warps_per_block = 8
    rows = B * 8 * 128
    return ((rows + warps_per_block - 1) // warps_per_block,), (32 * warps_per_block,)
