"""PyTorch reference implementations of GDN decode.

`gdn_decode_reference` is copied from FlashInfer (flashinfer/trace/templates/gdn.py,
`_gdn_decode_reference`, Apache-2.0). It is the ground truth the contest checks against.
It loops over every (batch, head) pair in Python, so it is very slow.

`gdn_decode_torch` is the same math written with batched PyTorch ops (no Python loop).
We use it as the "default" non-kernel baseline: what you get if you just write the layer
in PyTorch eager mode.

Shapes (B = batch_size, HQ = 4, HV = 8, K = V = 128):
  q, k:   [B, 1, HQ, K] bf16       v:    [B, 1, HV, V] bf16
  state:  [B, HV, V, K] fp32 ("k-last": the K dimension is contiguous)
  A_log, dt_bias: [HV] fp32        a, b: [B, 1, HV] bf16       scale: float
  output: [B, 1, HV, V] bf16       new_state: [B, HV, V, K] fp32
"""

import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def gdn_decode_reference(q, k, v, state, A_log, a, dt_bias, b, scale):
    """Contest reference (verbatim logic from FlashInfer's trace template)."""
    B, T, num_q_heads, K = q.shape
    _, _, num_k_heads, _ = k.shape
    _, _, num_v_heads, V = v.shape
    num_heads = num_v_heads
    device = q.device

    if scale is None or scale == 0.0:
        scale = 1.0 / math.sqrt(K)

    x = a.float() + dt_bias.float()  # [B, 1, HV]
    g = torch.exp(-torch.exp(A_log.float()) * F.softplus(x))  # [B, 1, HV]
    beta = torch.sigmoid(b.float())  # [B, 1, HV]

    q_f32 = q.squeeze(1).float()
    k_f32 = k.squeeze(1).float()
    v_f32 = v.squeeze(1).float()
    g_f32 = g.squeeze(1).float()
    beta_f32 = beta.squeeze(1).float()

    if state is not None:
        state_f32 = state.float()
    else:
        state_f32 = torch.zeros(B, num_heads, V, K, dtype=torch.float32, device=device)

    q_exp = q_f32.repeat_interleave(num_v_heads // num_q_heads, dim=1)
    k_exp = k_f32.repeat_interleave(num_v_heads // num_k_heads, dim=1)

    new_state = torch.zeros_like(state_f32)
    output = torch.zeros(B, num_heads, V, dtype=torch.float32, device=device)

    for b_idx in range(B):
        for h_idx in range(num_heads):
            q_h = q_exp[b_idx, h_idx]
            k_h = k_exp[b_idx, h_idx]
            v_h = v_f32[b_idx, h_idx]
            h_state = state_f32[b_idx, h_idx].clone().transpose(-1, -2)  # [V,K] -> [K,V]
            g_val = g_f32[b_idx, h_idx]
            beta_val = beta_f32[b_idx, h_idx]

            old_state = g_val * h_state
            old_v = k_h @ old_state
            new_v = beta_val * v_h + (1 - beta_val) * old_v
            state_remove = k_h.unsqueeze(1) @ old_v.unsqueeze(0)
            state_update = k_h.unsqueeze(1) @ new_v.unsqueeze(0)
            h_state = old_state - state_remove + state_update

            output[b_idx, h_idx] = scale * (q_h @ h_state)
            new_state[b_idx, h_idx] = h_state.transpose(-1, -2)  # [K,V] -> [V,K]

    output = output.unsqueeze(1).to(torch.bfloat16)
    return output, new_state


@torch.no_grad()
def gdn_decode_torch(q, k, v, state, A_log, a, dt_bias, b, scale):
    """Same math as the reference, vectorized over batch and heads (PyTorch eager)."""
    B, _, HQ, K = q.shape
    HK = k.shape[2]
    HV = v.shape[2]
    if scale is None or scale == 0.0:
        scale = 1.0 / math.sqrt(K)

    g = torch.exp(-torch.exp(A_log.float()) * F.softplus(a[:, 0].float() + dt_bias.float()))  # [B,HV]
    beta = torch.sigmoid(b[:, 0].float())  # [B,HV]
    qf = q[:, 0].float().repeat_interleave(HV // HQ, dim=1)  # [B,HV,K]
    kf = k[:, 0].float().repeat_interleave(HV // HK, dim=1)  # [B,HV,K]
    vf = v[:, 0].float()  # [B,HV,V]

    s = state.float() * g[:, :, None, None]  # decayed state, [B,HV,V,K]
    old_v = torch.matmul(s, kf.unsqueeze(-1)).squeeze(-1)  # [B,HV,V]
    delta = beta[:, :, None] * (vf - old_v)  # [B,HV,V]
    s = s + delta.unsqueeze(-1) * kf.unsqueeze(-2)  # rank-1 update
    out = scale * torch.matmul(s, qf.unsqueeze(-1)).squeeze(-1)  # [B,HV,V]
    return out.unsqueeze(1).to(torch.bfloat16), s
