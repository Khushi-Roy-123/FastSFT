"""Fused Triton LayerNorm (forward + backward) for GPT-2 / OPT / custom pre-LN models.

Forward:
    mean_i = (1 / N) * sum_j x_{i,j}
    rstd_i = rsqrt((1 / N) * sum_j (x_{i,j} - mean_i)^2 + eps)
    x_hat  = (x_{i,j} - mean_i) * rstd_i
    y_{i,j} = x_hat * w_j + b_j

Backward (exact):
    m = dy * w
    c1 = (1 / N) * sum_k m_k
    c2 = (1 / N) * sum_k m_k * x_hat_k
    dx = rstd * (m - c1 - x_hat * c2)
    dw_j = sum_i dy_{i,j} * x_hat_{i,j}
    db_j = sum_i dy_{i,j}

Saves only 1D ``mean`` and ``rstd`` per row (8 bytes/row) instead of full fp32
intermediate buffers.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fastsft.kernels import HAS_TRITON, can_use_triton

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _layernorm_fwd_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        Y_ptr,
        MEAN_ptr,
        RSTD_ptr,
        stride_x,
        stride_y,
        N,
        eps,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N

        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        xc = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        x_hat = xc * rstd

        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = x_hat * w
        if HAS_BIAS:
            b = tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y + b

        tl.store(MEAN_ptr + row, mean)
        tl.store(RSTD_ptr + row, rstd)
        tl.store(Y_ptr + row * stride_y + cols, y, mask=mask)

    @triton.jit
    def _layernorm_bwd_kernel(
        X_ptr,
        W_ptr,
        DY_ptr,
        MEAN_ptr,
        RSTD_ptr,
        DX_ptr,
        DW_PART_ptr,
        DB_PART_ptr,
        stride_x,
        stride_dy,
        stride_dx,
        stride_dw,
        M,
        N,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for row in range(pid, M, num_progs):
            x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            mean = tl.load(MEAN_ptr + row).to(tl.float32)
            rstd = tl.load(RSTD_ptr + row).to(tl.float32)

            x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
            m = dy * w
            c1 = tl.sum(m, axis=0) / N
            c2 = tl.sum(m * x_hat, axis=0) / N
            dx = rstd * (m - c1 - x_hat * c2)

            tl.store(DX_ptr + row * stride_dx + cols, dx, mask=mask)
            dw_acc += dy * x_hat
            if HAS_BIAS:
                db_acc += dy

        tl.store(DW_PART_ptr + pid * stride_dw + cols, dw_acc, mask=mask)
        if HAS_BIAS:
            tl.store(DB_PART_ptr + pid * stride_dw + cols, db_acc, mask=mask)


def _choose_block(n: int) -> tuple[int, int]:
    block = triton.next_power_of_2(n)
    if block <= 1024:
        return block, 4
    if block <= 4096:
        return block, 8
    if block <= 16384:
        return block, 16
    return block, 32


class _FusedLayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        M, N = x_2d.shape
        w = weight.contiguous()
        has_bias = bias is not None
        b = bias.contiguous() if has_bias else w
        y = torch.empty_like(x_2d)
        mean = torch.empty((M,), device=x.device, dtype=torch.float32)
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32)

        block_n, num_warps = _choose_block(N)
        _layernorm_fwd_kernel[(M,)](
            x_2d, w, b, y, mean, rstd,
            x_2d.stride(0), y.stride(0),
            N, eps,
            HAS_BIAS=has_bias,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x_2d, w, mean, rstd)
        ctx.meta = (orig_shape, has_bias, bias.dtype if has_bias else None, block_n, num_warps)
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, w, mean, rstd = ctx.saved_tensors
        orig_shape, has_bias, b_dtype, block_n, num_warps = ctx.meta
        M, N = x_2d.shape
        dy_2d = dy.contiguous().view(M, N)
        dx = torch.empty_like(x_2d)

        sms = torch.cuda.get_device_properties(x_2d.device).multi_processor_count
        num_progs = min(M, max(sms * 4, 64), 256)
        dw_part = torch.empty((num_progs, N), device=x_2d.device, dtype=torch.float32)
        db_part = torch.empty((num_progs, N), device=x_2d.device, dtype=torch.float32) if has_bias else dw_part

        _layernorm_bwd_kernel[(num_progs,)](
            x_2d, w, dy_2d, mean, rstd, dx, dw_part, db_part,
            x_2d.stride(0), dy_2d.stride(0), dx.stride(0), dw_part.stride(0),
            M, N,
            HAS_BIAS=has_bias,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
        dw = dw_part.sum(dim=0).to(w.dtype)
        db = db_part.sum(dim=0).to(b_dtype) if has_bias else None
        return dx.view(orig_shape), dw, db, None


def fast_layernorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
    use_triton: bool = True,
) -> torch.Tensor:
    """Apply fused LayerNorm with automatic PyTorch fallback for CPU or dims > 65536."""
    if can_use_triton(x, enabled=use_triton) and x.shape[-1] <= 65536:
        return _FusedLayerNormFn.apply(x, weight, bias, eps)
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)
