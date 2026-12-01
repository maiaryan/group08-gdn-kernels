"""Human kernel v0 (naive): the most direct translation of the math into CUDA.

One thread per state row (B x 8 heads x 128 rows threads in total). Each thread walks its own
128-float row twice: once to compute old_v = dot(g*S[j,:], k), once to write the new row and
compute out[j] = scale * dot(S_new[j,:], q).

Why it is slow: the 32 threads of a warp read 32 *different* rows, 512 bytes apart, so every
load instruction touches 32 separate cache lines (uncoalesced). Each row is also read twice.
This is the starting point of our ablation ladder (v0 -> v1 -> v2 -> autotuned).
"""

DEFAULT_CONFIG = {}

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

    float old_v = 0.f;
    for (int i = 0; i < DK; ++i) old_v += g * row[i] * bf2f(kh[i]);
    const float delta = beta * (bf2f(v[(size_t)bh * DV + j]) - old_v);

    float o = 0.f;
    for (int i = 0; i < DK; ++i) {
        const float s = g * row[i] + delta * bf2f(kh[i]);
        nrow[i] = s;
        o += s * bf2f(qh[i]);
    }
    out[(size_t)bh * DV + j] = f2bf(scale * o);
}
"""


def launch_config(B):
    threads = 128
    rows = B * 8 * 128
    return ((rows + threads - 1) // threads,), (threads,)
