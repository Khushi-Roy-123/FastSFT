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
        M,
        stride_x: tl.constexpr,
        stride_y: tl.constexpr,
        N: tl.constexpr,
        eps: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Multi-row persistent forward: pins W in registers across ROWS_PER_PROG rows."""
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        eps_f32 = tl.full((), eps, dtype=tl.float32)

        row_start = pid * ROWS_PER_PROG
        row_end = tl.minimum(row_start + ROWS_PER_PROG, M)
        for row in range(row_start, row_end):
            x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            mean_sq = tl.sum(x * x, axis=0) / N
            rstd = tl.math.rsqrt(mean_sq + eps_f32)
            tl.store(RSTD_ptr + row, rstd)
            tl.store(Y_ptr + row * stride_y + cols, x * rstd * w, mask=mask)

    @triton.jit
    def _sum_dw_partials_kernel(
        PART_ptr,
        OUT_ptr,
        num_progs: tl.constexpr,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for p in range(0, num_progs):
            acc += tl.load(PART_ptr + p * N + cols, mask=mask, other=0.0)
        tl.store(OUT_ptr + cols, acc, mask=mask)

    @triton.jit
    def _rmsnorm_bwd_kernel(
        X_ptr,
        W_ptr,
        DY_ptr,
        RSTD_ptr,
        DX_ptr,
        DW_PART_ptr,
        M,
        stride_x: tl.constexpr,
        stride_dy: tl.constexpr,
        stride_dx: tl.constexpr,
        stride_dw: tl.constexpr,
        N: tl.constexpr,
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

    @triton.jit
    def _add_rmsnorm_fwd_kernel(
        X_ptr,
        R_ptr,
        W_ptr,
        Z_ptr,
        Y_ptr,
        RSTD_ptr,
        stride_x,
        stride_r,
        stride_z,
        stride_y,
        N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N

        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        z = x + r
        tl.store(Z_ptr + row * stride_z + cols, z, mask=mask)

        mean_sq = tl.sum(z * z, axis=0) / N
        rstd = tl.rsqrt(mean_sq + eps)
        tl.store(RSTD_ptr + row, rstd)

        y = z * rstd * w
        tl.store(Y_ptr + row * stride_y + cols, y, mask=mask)

    @triton.jit
    def _add_rmsnorm_bwd_kernel(
        Z_ptr,
        W_ptr,
        DY_ptr,
        DZ_ptr,
        RSTD_ptr,
        DX_ptr,
        DW_PART_ptr,
        stride_z,
        stride_dy,
        stride_dz,
        stride_dx,
        stride_dw,
        M,
        N,
        HAS_DZ: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for row in range(pid, M, num_progs):
            z = tl.load(Z_ptr + row * stride_z + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD_ptr + row).to(tl.float32)

            z_hat = z * rstd
            m = dy * w
            c = tl.sum(m * z_hat, axis=0) / N
            dx = rstd * (m - z_hat * c)
            if HAS_DZ:
                dx = dx + tl.load(DZ_ptr + row * stride_dz + cols, mask=mask, other=0.0).to(tl.float32)

            tl.store(DX_ptr + row * stride_dx + cols, dx, mask=mask)
            dw_acc += dy * z_hat

        tl.store(DW_PART_ptr + pid * stride_dw + cols, dw_acc, mask=mask)


def _rmsnorm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd).to(orig_dtype) * weight


def _choose_fwd_config(n: int, m: int = 0) -> tuple[int, int, int]:
    """Return (BLOCK_N, fwd_num_warps, rows_per_prog) swept on sm_120."""
    block = triton.next_power_of_2(n)
    if block <= 1024 or n <= 1536:
        return block, 2, 1
    if block <= 2048:
        return block, 4, (8 if m >= 2048 else 1)
    if block <= 4096:
        return block, 16, (2 if m >= 1024 else 1)
    if block <= 16384:
        return block, 16, 1
    return block, 32, 1


def _choose_bwd_config(n: int, m: int, sms: int) -> tuple[int, int]:
    """Return (bwd_num_warps, num_progs) swept independently from forward on sm_120."""
    block = triton.next_power_of_2(n)
    if block <= 2048:
        return 4, min(m, max(sms * 4, 64), 128)
    if block <= 4096:
        return 4, min(m, max(sms * 2, 32), 64)
    return 8, min(m, max(sms * 2, 32), 64)


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        M, N = x_2d.shape
        w = weight.contiguous()
        y = torch.empty_like(x_2d)
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32)

        block_n, fwd_warps, rows_per_prog = _choose_fwd_config(N, M)
        grid = (triton.cdiv(M, rows_per_prog),)
        _rmsnorm_fwd_kernel[grid](
            x_2d,
            w,
            y,
            rstd,
            M,
            stride_x=x_2d.stride(0),
            stride_y=y.stride(0),
            N=N,
            eps=eps,
            ROWS_PER_PROG=rows_per_prog,
            BLOCK_N=block_n,
            num_warps=fwd_warps,
        )

        ctx.save_for_backward(x_2d, w, rstd)
        ctx.block_n = block_n
        ctx.orig_shape = orig_shape
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, w, rstd = ctx.saved_tensors
        M, N = x_2d.shape
        dy_2d = dy.contiguous().view(M, N)
        dx = torch.empty_like(x_2d)

        sms = torch.cuda.get_device_properties(x_2d.device).multi_processor_count
        bwd_warps, num_progs = _choose_bwd_config(N, M, sms)
        dw_part = torch.empty((num_progs, N), device=x_2d.device, dtype=torch.float32)

        _rmsnorm_bwd_kernel[(num_progs,)](
            x_2d,
            w,
            dy_2d,
            rstd,
            dx,
            dw_part,
            M,
            stride_x=x_2d.stride(0),
            stride_dy=dy_2d.stride(0),
            stride_dx=dx.stride(0),
            stride_dw=dw_part.stride(0),
            N=N,
            BLOCK_N=ctx.block_n,
            num_warps=bwd_warps,
        )
        dw = torch.empty((N,), device=x_2d.device, dtype=w.dtype)
        sum_block = min(1024, triton.next_power_of_2(N))
        _sum_dw_partials_kernel[(triton.cdiv(N, sum_block),)](
            dw_part, dw, num_progs=num_progs, N=N, BLOCK_N=sum_block, num_warps=4
        )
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


class _FusedAddRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        r_2d = residual.contiguous().view(-1, orig_shape[-1])
        M, N = x_2d.shape
        w = weight.contiguous()
        z = torch.empty_like(x_2d)
        y = torch.empty_like(x_2d)
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32)

        block_n, num_warps, _ = _choose_fwd_config(N, M)
        _add_rmsnorm_fwd_kernel[(M,)](
            x_2d, r_2d, w, z, y, rstd,
            x_2d.stride(0), r_2d.stride(0), z.stride(0), y.stride(0),
            N, eps,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
        ctx.save_for_backward(z, w, rstd)
        ctx.meta = (orig_shape, block_n, num_warps)
        return y.view(orig_shape), z.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor, dz: torch.Tensor | None):
        z, w, rstd = ctx.saved_tensors
        orig_shape, block_n, num_warps = ctx.meta
        M, N = z.shape
        dy_2d = dy.contiguous().view(M, N)
        has_dz = dz is not None
        dz_2d = dz.contiguous().view(M, N) if has_dz else dy_2d
        dx = torch.empty_like(z)

        sms = torch.cuda.get_device_properties(z.device).multi_processor_count
        num_progs = min(M, max(sms * 4, 64), 256)
        dw_part = torch.empty((num_progs, N), device=z.device, dtype=torch.float32)

        _add_rmsnorm_bwd_kernel[(num_progs,)](
            z, w, dy_2d, dz_2d, rstd, dx, dw_part,
            z.stride(0), dy_2d.stride(0), dz_2d.stride(0), dx.stride(0), dw_part.stride(0),
            M, N,
            HAS_DZ=has_dz,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
        dx_out = dx.view(orig_shape)
        dw = dw_part.sum(dim=0).to(w.dtype)
        # Same gradient flows into both x and residual since z = x + residual
        return dx_out, dx_out, dw, None


def fast_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``z = x + residual; y = RMSNorm(z, weight, eps)`` returning ``(y, z)``.

    Eliminates 1 full HBM round-trip per Transformer residual boundary (there
    are ``2 * num_layers`` boundaries per forward/backward pass).
    """
    if can_use_triton(x, enabled=use_triton) and x.shape[-1] <= 65536:
        return _FusedAddRMSNormFn.apply(x, residual, weight, eps)
    z = x + residual
    return _rmsnorm_eager(z, weight, eps), z
