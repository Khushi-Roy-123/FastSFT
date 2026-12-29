"""Fused Triton GeGLU activation (forward + backward, tanh GELU approximation).

Used in Gemma, Gemma-2, Gemma-3, and custom GeGLU decoder-only Transformers:
    k = sqrt(2 / pi),  a = 0.044715
    t = tanh(k * (g + a * g^3))
    gelu(g) = 0.5 * g * (1 + t)
    y = gelu(g) * u

Exact gradients for upstream dy:
    dgelu/dg = 0.5 * (1 + t) + 0.5 * g * (1 - t^2) * k * (1 + 3 * a * g^2)
    du = dy * gelu(g)
    dg = dy * u * dgelu/dg

Modes:
    - "fused_recompute": saves only (g, u), recomputes gelu(g) in backward.
    - "fused_cache": saves (g, u, gelu_g) to skip tanh recompute in backward.
    - "eager": F.gelu(gate, approximate="tanh") * up.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fastsft.kernels import HAS_TRITON, can_use_triton

if HAS_TRITON:
    import triton
    import triton.language as tl

    _SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
    _GELU_COEFF = tl.constexpr(0.044715)

    @triton.jit
    def _geglu_fwd_kernel(
        G_ptr,
        U_ptr,
        Y_ptr,
        A_ptr,
        n_elements,
        SAVE_ACT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements

        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        inner = _SQRT_2_OVER_PI * (g + _GELU_COEFF * g * g * g)
        t = tl.extra.cuda.libdevice.tanh(inner)
        gelu_g = 0.5 * g * (1.0 + t)
        y = gelu_g * u

        tl.store(Y_ptr + offs, y, mask=mask)
        if SAVE_ACT:
            tl.store(A_ptr + offs, gelu_g, mask=mask)

    @triton.jit
    def _geglu_bwd_kernel(
        DY_ptr,
        G_ptr,
        U_ptr,
        A_ptr,
        DG_ptr,
        DU_ptr,
        n_elements,
        HAS_ACT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements

        dy = tl.load(DY_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        g2 = g * g
        inner = _SQRT_2_OVER_PI * (g + _GELU_COEFF * g2 * g)
        t = tl.extra.cuda.libdevice.tanh(inner)

        if HAS_ACT:
            gelu_g = tl.load(A_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            gelu_g = 0.5 * g * (1.0 + t)

        dgelu = 0.5 * (1.0 + t) + 0.5 * g * (1.0 - t * t) * _SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_COEFF * g2)
        du = dy * gelu_g
        dg = dy * u * dgelu

        tl.store(DG_ptr + offs, dg, mask=mask)
        tl.store(DU_ptr + offs, du, mask=mask)


class _FusedGeGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, recompute: bool) -> torch.Tensor:
        g = gate.contiguous()
        u = up.contiguous()
        y = torch.empty_like(g)
        n = g.numel()
        block = 2048 if n >= 16_000_000 else 1024
        warps = 8
        grid = (triton.cdiv(n, block),)

        if recompute:
            _geglu_fwd_kernel[grid](g, u, y, y, n, SAVE_ACT=False, BLOCK=block, num_warps=warps)
            ctx.save_for_backward(g, u)
        else:
            act_g = torch.empty_like(g)
            _geglu_fwd_kernel[grid](g, u, y, act_g, n, SAVE_ACT=True, BLOCK=block, num_warps=warps)
            ctx.save_for_backward(g, u, act_g)

        ctx.meta = (recompute, n, block, warps)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        dy_c = dy.contiguous()
        recompute, n, block, warps = ctx.meta
        if recompute:
            g, u = ctx.saved_tensors
            act_g = g
        else:
            g, u, act_g = ctx.saved_tensors

        dg = torch.empty_like(g)
        du = torch.empty_like(u)
        _geglu_bwd_kernel[(triton.cdiv(n, block),)](
            dy_c, g, u, act_g, dg, du, n,
            HAS_ACT=not recompute,
            BLOCK=block,
            num_warps=warps,
        )
        return dg, du, None


def fast_geglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    mode: str = "fused_recompute",
    use_triton: bool = True,
) -> torch.Tensor:
    """Compute ``gelu_tanh(gate) * up`` with explicit recompute vs cache control."""
    if mode == "eager" or not can_use_triton(gate, enabled=use_triton):
        return F.gelu(gate, approximate="tanh") * up
    if mode not in ("fused_recompute", "fused_cache"):
        raise ValueError(f"Unknown GeGLU mode: {mode!r}")
    return _FusedGeGLUFn.apply(gate, up, mode == "fused_recompute")
