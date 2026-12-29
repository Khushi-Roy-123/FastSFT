"""Fused Triton Rotary Position Embedding (RoPE) for Q and K tensors (forward + backward).

Uses Llama / GPT-NeoX half-split convention on tensor shape (B, H, S, D):
    out[..., :D/2] = x1 * cos - x2 * sin
    out[..., D/2:] = x1 * sin + x2 * cos

Because the 2x2 rotation matrix R(theta) is orthogonal, its backward transpose
is simply R(-theta), i.e., the exact same kernel with sin negated.

Option ``inplace=True`` writes directly into Q/K during forward when autograd
permits, eliminating extra activation buffers.
"""

from __future__ import annotations

import torch

from fastsft.kernels import HAS_TRITON, can_use_triton

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _rope_kernel(
        Q_ptr,
        K_ptr,
        COS_ptr,
        SIN_ptr,
        OQ_ptr,
        OK_ptr,
        stride_qb, stride_qh, stride_qs,
        stride_kb, stride_kh, stride_ks,
        stride_cs,
        n_hq,
        n_hk,
        seq_len,
        half_d,
        BACKWARD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // seq_len
        s = row % seq_len

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < half_d

        cos = tl.load(COS_ptr + s * stride_cs + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        sin = tl.load(SIN_ptr + s * stride_cs + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if BACKWARD:
            sin = -sin

        # Rotate all Q heads for (b, s)
        for h in range(0, n_hq):
            base = b * stride_qb + h * stride_qh + s * stride_qs
            x1 = tl.load(Q_ptr + base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            x2 = tl.load(Q_ptr + base + half_d + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            o1 = x1 * cos - x2 * sin
            o2 = x1 * sin + x2 * cos
            tl.store(OQ_ptr + base + offs_d, o1, mask=mask_d)
            tl.store(OQ_ptr + base + half_d + offs_d, o2, mask=mask_d)

        # Rotate all K heads for (b, s) (supports GQA where n_hk != n_hq)
        for h in range(0, n_hk):
            base = b * stride_kb + h * stride_kh + s * stride_ks
            x1 = tl.load(K_ptr + base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            x2 = tl.load(K_ptr + base + half_d + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            o1 = x1 * cos - x2 * sin
            o2 = x1 * sin + x2 * cos
            tl.store(OK_ptr + base + offs_d, o1, mask=mask_d)
            tl.store(OK_ptr + base + half_d + offs_d, o2, mask=mask_d)


def _normalize_cos_sin(cos: torch.Tensor, sin: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize cos/sin to contiguous (S, D/2)."""
    half = head_dim // 2
    if cos.ndim == 3:
        cos = cos[0]
        sin = sin[0]
    if cos.shape[-1] == head_dim:
        cos = cos[..., :half]
        sin = sin[..., :half]
    return cos.contiguous(), sin.contiguous()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def _rope_eager(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    d = q.shape[-1]
    cos_h, sin_h = _normalize_cos_sin(cos, sin, d)
    cos_full = torch.cat((cos_h, cos_h), dim=-1).unsqueeze(0).unsqueeze(0).to(q.dtype)
    sin_full = torch.cat((sin_h, sin_h), dim=-1).unsqueeze(0).unsqueeze(0).to(q.dtype)
    q_out = (q * cos_full) + (_rotate_half(q) * sin_full)
    k_out = (k * cos_full) + (_rotate_half(k) * sin_full)
    return q_out, k_out


class _FusedRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        inplace: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, HQ, S, D = q.shape
        HK = k.shape[1]
        half_d = D // 2

        q_c = q.contiguous()
        k_c = k.contiguous()
        cos_c, sin_c = _normalize_cos_sin(cos, sin, D)

        if inplace and not q.requires_grad and not k.requires_grad:
            oq, ok = q_c, k_c
        elif inplace:
            # Save only cos/sin for backward; rotate forward buffer in-place
            oq, ok = q_c, k_c
        else:
            oq = torch.empty_like(q_c)
            ok = torch.empty_like(k_c)

        block_d = triton.next_power_of_2(half_d)
        num_warps = 2 if block_d <= 64 else 4

        _rope_kernel[(B * S,)](
            q_c, k_c, cos_c, sin_c, oq, ok,
            q_c.stride(0), q_c.stride(1), q_c.stride(2),
            k_c.stride(0), k_c.stride(1), k_c.stride(2),
            cos_c.stride(0),
            HQ, HK, S, half_d,
            BACKWARD=False,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )

        ctx.save_for_backward(cos_c, sin_c)
        ctx.meta = (B, HQ, HK, S, half_d, block_d, num_warps)
        if inplace:
            mutated = [t for t, orig in ((oq, q), (ok, k)) if t is orig]
            if mutated:
                ctx.mark_dirty(*mutated)
        return oq, ok

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor):
        cos_c, sin_c = ctx.saved_tensors
        B, HQ, HK, S, half_d, block_d, num_warps = ctx.meta

        dq_c = dq.contiguous()
        dk_c = dk.contiguous()
        odq = torch.empty_like(dq_c)
        odk = torch.empty_like(dk_c)

        _rope_kernel[(B * S,)](
            dq_c, dk_c, cos_c, sin_c, odq, odk,
            dq_c.stride(0), dq_c.stride(1), dq_c.stride(2),
            dk_c.stride(0), dk_c.stride(1), dk_c.stride(2),
            cos_c.stride(0),
            HQ, HK, S, half_d,
            BACKWARD=True,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return odq, odk, None, None, None


def fast_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inplace: bool = False,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply fused RoPE to Q and K of shape ``(B, H, S, D)``. Supports GQA."""
    if (
        can_use_triton(q, enabled=use_triton)
        and q.ndim == 4
        and k.ndim == 4
        and q.shape[-1] % 2 == 0
        and q.shape[-1] <= 512
    ):
        return _FusedRoPEFn.apply(q, k, cos, sin, inplace)
    return _rope_eager(q, k, cos, sin)
