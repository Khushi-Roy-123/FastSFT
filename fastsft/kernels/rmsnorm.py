"""Fused Triton RMSNorm (forward + backward).

Forward:
    rstd_i = rsqrt((1 / N) * sum_j x_{i,j}^2 + eps)
    y_{i,j} = x_{i,j} * rstd_i * w_j

Backward (for upstream gradient dy):
    dw_j = sum_i dy_{i,j} * (x_{i,j} * rstd_i)
    dx_{i,j} = rstd_i * (dy_{i,j} * w_j - (x_{i,j} * rstd_i) * (1 / N) * sum_k (dy_{i,k} * w_k * x_{i,k} * rstd_i))

Memory savings:
    PyTorch eager stores x, x_fp32, x^2, mean, rstd, and x_norm intermediates.
    This kernel keeps only x, w, and the 1D rstd vector (4 bytes per row).
"""

from __future__ import annotations

import torch

from fastsft.kernels import HAS_TRITON, can_use_triton

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _rmsnorm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        RSTD_ptr,
        stride_x,
        stride_y,
        N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        X_row = X_ptr + row * stride_x
        Y_row = Y_ptr + row * stride_y

        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X_row + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(mean_sq + eps)
        tl.store(RSTD_ptr + row, rstd)

        y = x * rstd * w
        tl.store(Y_row + cols, y, mask=mask)

    @triton.jit
    def _rmsnorm_bwd_kernel(
        X_ptr,
        W_ptr,
        DY_ptr,
        RSTD_ptr,
        DX_ptr,
        DW_PART_ptr,
        stride_x,
        stride_dy,
        stride_dx,
        stride_dw,
        M,
        N,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for row in range(pid, M, num_progs):
            x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD_ptr + row).to(tl.float32)

            x_hat = x * rstd
            m = dy * w
            c = tl.sum(m * x_hat, axis=0) / N
            dx = rstd * (m - x_hat * c)

            tl.store(DX_ptr + row * stride_dx + cols, dx, mask=mask)
            dw_acc += dy * x_hat

        tl.store(DW_PART_ptr + pid * stride_dw + cols, dw_acc, mask=mask)


def _rmsnorm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd).to(orig_dtype) * weight


def _choose_block(n: int) -> tuple[int, int]:
    block = triton.next_power_of_2(n)
    if block <= 1024:
        num_warps = 4
    elif block <= 4096:
        num_warps = 8
    elif block <= 16384:
        num_warps = 16
    else:
        num_warps = 32
    return block, num_warps


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        M, N = x_2d.shape
        w = weight.contiguous()
        y = torch.empty_like(x_2d)
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32)

        block_n, num_warps = _choose_block(N)
        _rmsnorm_fwd_kernel[(M,)](
            x_2d,
            w,
            y,
            rstd,
            x_2d.stride(0),
            y.stride(0),
            N,
            eps,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )

        ctx.save_for_backward(x_2d, w, rstd)
        ctx.block_n = block_n
        ctx.num_warps = num_warps
        ctx.orig_shape = orig_shape
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, w, rstd = ctx.saved_tensors
        M, N = x_2d.shape
        dy_2d = dy.contiguous().view(M, N)
        dx = torch.empty_like(x_2d)

        # Deterministic 2-stage weight-gradient reduction avoids atomic contention
        sms = torch.cuda.get_device_properties(x_2d.device).multi_processor_count
        num_progs = min(M, max(sms * 4, 64), 256)
        dw_part = torch.empty((num_progs, N), device=x_2d.device, dtype=torch.float32)

        _rmsnorm_bwd_kernel[(num_progs,)](
            x_2d,
            w,
            dy_2d,
            rstd,
            dx,
            dw_part,
            x_2d.stride(0),
            dy_2d.stride(0),
            dx.stride(0),
            dw_part.stride(0),
            M,
            N,
            BLOCK_N=ctx.block_n,
            num_warps=ctx.num_warps,
        )
        dw = dw_part.sum(dim=0).to(w.dtype)
        return dx.view(ctx.orig_shape), dw, None


def fast_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    use_triton: bool = True,
) -> torch.Tensor:
    """Apply fused RMSNorm with automatic fallback for CPU or very wide dims (>65536)."""
    if can_use_triton(x, enabled=use_triton) and x.shape[-1] <= 65536:
        return _FusedRMSNormFn.apply(x, weight, eps)
    return _rmsnorm_eager(x, weight, eps)
