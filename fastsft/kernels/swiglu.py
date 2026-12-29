"""Fused Triton SwiGLU activation (forward + backward) with VRAM/speed modes.

Operation:
    y = silu(g) * u,    where silu(g) = g * sigmoid(g)

Exact gradients for upstream dy:
    s = sigmoid(g)
    silu_g = g * s
    dsilu_g = s * (1 + g * (1 - s))
    du = dy * silu_g
    dg = dy * u * dsilu_g

Modes:
    - "fused_recompute": stores only (g, u) and recomputes silu(g) in backward (saves 33% MLP act VRAM).
    - "fused_cache": stores (g, u, silu_g) to skip sigmoid/mul recompute in backward (faster).
    - "eager": standard PyTorch F.silu(gate) * up.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fastsft.kernels import HAS_TRITON, can_use_triton

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _swiglu_fwd_kernel(
        G_ptr,
        U_ptr,
        Y_ptr,
        S_ptr,
        n_elements,
        SAVE_SILU: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements

        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        y = silu_g * u

        tl.store(Y_ptr + offs, y, mask=mask)
        if SAVE_SILU:
            tl.store(S_ptr + offs, silu_g, mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        DY_ptr,
        G_ptr,
        U_ptr,
        S_ptr,
        DG_ptr,
        DU_ptr,
        n_elements,
        HAS_SILU: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements

        dy = tl.load(DY_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        sig = tl.sigmoid(g)
        if HAS_SILU:
            silu_g = tl.load(S_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            silu_g = g * sig

        du = dy * silu_g
        dsilu = sig + silu_g * (1.0 - sig)
        dg = dy * u * dsilu

        tl.store(DG_ptr + offs, dg, mask=mask)
        tl.store(DU_ptr + offs, du, mask=mask)


class _FusedSwiGLUFn(torch.autograd.Function):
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
            _swiglu_fwd_kernel[grid](g, u, y, y, n, SAVE_SILU=False, BLOCK=block, num_warps=warps)
            ctx.save_for_backward(g, u)
        else:
            silu_g = torch.empty_like(g)
            _swiglu_fwd_kernel[grid](g, u, y, silu_g, n, SAVE_SILU=True, BLOCK=block, num_warps=warps)
            ctx.save_for_backward(g, u, silu_g)

        ctx.recompute = recompute
        ctx.n = n
        ctx.block = block
        ctx.warps = warps
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        dy_c = dy.contiguous()
        if ctx.recompute:
            g, u = ctx.saved_tensors
            silu_g = g  # unused when HAS_SILU=False
        else:
            g, u, silu_g = ctx.saved_tensors

        dg = torch.empty_like(g)
        du = torch.empty_like(u)
        grid = (triton.cdiv(ctx.n, ctx.block),)
        _swiglu_bwd_kernel[grid](
            dy_c,
            g,
            u,
            silu_g,
            dg,
            du,
            ctx.n,
            HAS_SILU=not ctx.recompute,
            BLOCK=ctx.block,
            num_warps=ctx.warps,
        )
        return dg, du, None


def fast_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    mode: str = "fused_recompute",
    use_triton: bool = True,
) -> torch.Tensor:
    """Compute ``silu(gate) * up`` with explicit recompute vs cache control."""
    if mode == "eager" or not can_use_triton(gate, enabled=use_triton):
        return F.silu(gate) * up
    if mode not in ("fused_recompute", "fused_cache"):
        raise ValueError(f"Unknown SwiGLU mode: {mode!r}")
    return _FusedSwiGLUFn.apply(gate, up, mode == "fused_recompute")
