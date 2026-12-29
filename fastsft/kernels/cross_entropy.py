"""Fused Triton Online-Softmax Cross-Entropy and Chunked Linear+Cross-Entropy.

Features:
    - Separate forward & backward kernels (no extra (M, V) dlogits buffer in fwd)
    - Optional ``inplace=True`` backward (overwrites logits with dlogits, 2x less VRAM)
    - Optional Gemma-style ``softcap`` (s * tanh(x / s)) with exact derivative
    - Optional ``label_smoothing`` in [0, 1) with exact online sum & gradient
    - Zero host-device sync in standalone ``fast_cross_entropy``
    - ``fast_linear_cross_entropy`` chunks along tokens so full logits never exist
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fastsft.kernels import HAS_TRITON, can_use_triton

if HAS_TRITON:
    import triton
    import triton.language as tl

    _LOG2E = tl.constexpr(1.4426950408889634)

    @triton.jit
    def _ce_chunked_2d_finalize_kernel(
        CHUNK_LSE_ptr,
        CHUNK_SUM_ptr,
        TARGET_LOGIT_ptr,
        TARGETS_ptr,
        LSE_ptr,
        LOSS_ptr,
        N_CHUNKS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        V: tl.constexpr,
        ignore_index,
        label_smoothing,
        HAS_SMOOTHING: tl.constexpr,
    ):
        """Fuses row LSE + masked loss into a single launch (replaces 4 PyTorch ops)."""
        row = tl.program_id(0)
        target = tl.load(TARGETS_ptr + row)
        if target == ignore_index:
            tl.store(LSE_ptr + row, 0.0)
            tl.store(LOSS_ptr + row, 0.0)
            return

        c_offs = tl.arange(0, BLOCK_C)
        mask = c_offs < N_CHUNKS
        clse = tl.load(CHUNK_LSE_ptr + row * N_CHUNKS + c_offs, mask=mask, other=-float("inf"))
        m = tl.max(clse, axis=0)
        lse = m + tl.log(tl.sum(tl.exp(clse - m), axis=0))
        x_t = tl.load(TARGET_LOGIT_ptr + row)
        if HAS_SMOOTHING:
            csum = tl.load(CHUNK_SUM_ptr + row * N_CHUNKS + c_offs, mask=mask, other=0.0)
            total_sum = tl.sum(csum, axis=0)
            loss = lse - (1.0 - label_smoothing) * x_t - (label_smoothing / V) * total_sum
        else:
            loss = lse - x_t
        tl.store(LSE_ptr + row, lse)
        tl.store(LOSS_ptr + row, loss)

    @triton.jit
    def _ce_chunked_2d_fwd_kernel(
        LOGITS_ptr,
        TARGETS_ptr,
        CHUNK_LSE_ptr,
        CHUNK_SUM_ptr,
        TARGET_LOGIT_ptr,
        stride_l: tl.constexpr,
        V: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        ignore_index,
        softcap,
        HAS_SOFTCAP: tl.constexpr,
        HAS_SMOOTHING: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """2D-parallel forward: grid = (M, N_CHUNKS), eliminates serial vocab loops."""
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        target = tl.load(TARGETS_ptr + row)

        if target == ignore_index:
            tl.store(CHUNK_LSE_ptr + row * N_CHUNKS + chunk, -float("inf"))
            if HAS_SMOOTHING:
                tl.store(CHUNK_SUM_ptr + row * N_CHUNKS + chunk, 0.0)
            if chunk == 0:
                tl.store(TARGET_LOGIT_ptr + row, 0.0)
            return

        start = chunk * BLOCK_V
        cols = start + tl.arange(0, BLOCK_V)
        mask = cols < V
        row_ptr = LOGITS_ptr + row.to(tl.int64) * stride_l

        x = tl.load(row_ptr + cols, mask=mask, other=-float("inf"), eviction_policy="evict_first").to(tl.float32)
        if HAS_SOFTCAP:
            x = tl.where(mask, softcap * tl.extra.cuda.libdevice.tanh(x / softcap), -float("inf"))

        m_c = tl.max(x, axis=0)
        l_c = tl.sum(tl.exp(x - m_c), axis=0)
        tl.store(CHUNK_LSE_ptr + row * N_CHUNKS + chunk, m_c + tl.log(l_c))

        if HAS_SMOOTHING:
            tl.store(CHUNK_SUM_ptr + row * N_CHUNKS + chunk, tl.sum(tl.where(mask, x, 0.0), axis=0))

        if target >= start and target < start + BLOCK_V:
            x_t = tl.load(row_ptr + target).to(tl.float32)
            if HAS_SOFTCAP:
                x_t = softcap * tl.extra.cuda.libdevice.tanh(x_t / softcap)
            tl.store(TARGET_LOGIT_ptr + row, x_t)

    @triton.jit
    def _ce_chunked_2d_bwd_kernel(
        LOGITS_ptr,
        TARGETS_ptr,
        LSE_ptr,
        SCALE_ptr,
        DX_ptr,
        stride_l: tl.constexpr,
        stride_dx: tl.constexpr,
        V: tl.constexpr,
        ignore_index,
        softcap,
        label_smoothing,
        HAS_SOFTCAP: tl.constexpr,
        HAS_SMOOTHING: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """2D-parallel backward: grid = (M, N_CHUNKS), writes inplace when DX_ptr == LOGITS_ptr."""
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        target = tl.load(TARGETS_ptr + row)

        cols = chunk * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = cols < V
        dx_row = DX_ptr + row.to(tl.int64) * stride_dx

        if target == ignore_index:
            tl.store(dx_row + cols, 0.0, mask=mask)
            return

        lse = tl.load(LSE_ptr + row).to(tl.float32) * _LOG2E
        scale = tl.load(SCALE_ptr).to(tl.float32)
        l_row = LOGITS_ptr + row.to(tl.int64) * stride_l
        one_minus_a = 1.0 - label_smoothing
        smooth_term = label_smoothing / V

        x = tl.load(l_row + cols, mask=mask, other=-float("inf")).to(tl.float32)
        if HAS_SOFTCAP:
            t = tl.extra.cuda.libdevice.tanh(x / softcap)
            prob = tl.math.exp2((softcap * t) * _LOG2E - lse)
            base = prob - tl.where(cols == target, one_minus_a, 0.0) - (smooth_term if HAS_SMOOTHING else 0.0)
            grad = base * (1.0 - t * t) * scale
        else:
            prob = tl.math.exp2(x * _LOG2E - lse)
            base = prob - tl.where(cols == target, one_minus_a, 0.0) - (smooth_term if HAS_SMOOTHING else 0.0)
            grad = base * scale
        tl.store(dx_row + cols, grad, mask=mask)

    @triton.jit
    def _ce_fwd_kernel(
        LOGITS_ptr,
        TARGETS_ptr,
        LOSS_ptr,
        LSE_ptr,
        stride_l,
        V,
        ignore_index,
        softcap,
        label_smoothing,
        HAS_SOFTCAP: tl.constexpr,
        HAS_SMOOTHING: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Forward pass: writes only scalar loss[row] and lse[row] (4 bytes each)."""
        row = tl.program_id(0)
        target = tl.load(TARGETS_ptr + row)

        if target == ignore_index:
            tl.store(LOSS_ptr + row, 0.0)
            tl.store(LSE_ptr + row, 0.0)
            return

        row_ptr = LOGITS_ptr + row * stride_l
        x_sum = 0.0

        if SINGLE_TILE:
            cols = tl.arange(0, BLOCK_V)
            mask = cols < V
            x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            if HAS_SOFTCAP:
                x = tl.where(mask, softcap * tl.extra.cuda.libdevice.tanh(x / softcap), -float("inf"))
            m_i = tl.max(x, axis=0)
            l_i = tl.sum(tl.exp(x - m_i), axis=0)
            lse = m_i + tl.log(l_i)
            if HAS_SMOOTHING:
                x_sum = tl.sum(tl.where(mask, x, 0.0), axis=0)
        else:
            m_i = -float("inf")
            l_i = 0.0
            for start in range(0, V, BLOCK_V):
                cols = start + tl.arange(0, BLOCK_V)
                mask = cols < V
                x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
                if HAS_SOFTCAP:
                    x = tl.where(mask, softcap * tl.extra.cuda.libdevice.tanh(x / softcap), -float("inf"))
                block_max = tl.max(x, axis=0)
                m_new = tl.maximum(m_i, block_max)
                l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
                m_i = m_new
                if HAS_SMOOTHING:
                    x_sum += tl.sum(tl.where(mask, x, 0.0), axis=0)
            lse = m_i + tl.log(l_i)

        x_t = tl.load(row_ptr + target).to(tl.float32)
        if HAS_SOFTCAP:
            x_t = softcap * tl.extra.cuda.libdevice.tanh(x_t / softcap)

        if HAS_SMOOTHING:
            loss = lse - (1.0 - label_smoothing) * x_t - (label_smoothing / V) * x_sum
        else:
            loss = lse - x_t

        tl.store(LSE_ptr + row, lse)
        tl.store(LOSS_ptr + row, loss)

    @triton.jit
    def _ce_bwd_kernel(
        LOGITS_ptr,
        TARGETS_ptr,
        LSE_ptr,
        SCALE_ptr,
        DX_ptr,
        stride_l,
        stride_dx,
        V,
        ignore_index,
        softcap,
        label_smoothing,
        HAS_SOFTCAP: tl.constexpr,
        HAS_SMOOTHING: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Backward pass: grad = scale * (softmax(x) - (1-a)*1_{j==t} - a/V)."""
        row = tl.program_id(0)
        target = tl.load(TARGETS_ptr + row)
        dx_row = DX_ptr + row * stride_dx

        if target == ignore_index:
            if SINGLE_TILE:
                cols = tl.arange(0, BLOCK_V)
                tl.store(dx_row + cols, 0.0, mask=cols < V)
            else:
                for start in range(0, V, BLOCK_V):
                    cols = start + tl.arange(0, BLOCK_V)
                    tl.store(dx_row + cols, 0.0, mask=cols < V)
            return

        lse = tl.load(LSE_ptr + row).to(tl.float32)
        scale = tl.load(SCALE_ptr).to(tl.float32)
        l_row = LOGITS_ptr + row * stride_l
        one_minus_a = 1.0 - label_smoothing
        smooth_term = label_smoothing / V

        if SINGLE_TILE:
            cols = tl.arange(0, BLOCK_V)
            mask = cols < V
            x = tl.load(l_row + cols, mask=mask, other=-float("inf")).to(tl.float32)
            if HAS_SOFTCAP:
                t = tl.extra.cuda.libdevice.tanh(x / softcap)
                prob = tl.exp(softcap * t - lse)
                base = prob - tl.where(cols == target, one_minus_a, 0.0) - (smooth_term if HAS_SMOOTHING else 0.0)
                grad = base * (1.0 - t * t) * scale
            else:
                prob = tl.exp(x - lse)
                base = prob - tl.where(cols == target, one_minus_a, 0.0) - (smooth_term if HAS_SMOOTHING else 0.0)
                grad = base * scale
            tl.store(dx_row + cols, grad, mask=mask)
        else:
            for start in range(0, V, BLOCK_V):
                cols = start + tl.arange(0, BLOCK_V)
                mask = cols < V
                x = tl.load(l_row + cols, mask=mask, other=-float("inf")).to(tl.float32)
                if HAS_SOFTCAP:
                    t = tl.extra.cuda.libdevice.tanh(x / softcap)
                    prob = tl.exp(softcap * t - lse)
                    base = prob - tl.where(cols == target, one_minus_a, 0.0) - (smooth_term if HAS_SMOOTHING else 0.0)
                    grad = base * (1.0 - t * t) * scale
                else:
                    prob = tl.exp(x - lse)
                    base = prob - tl.where(cols == target, one_minus_a, 0.0) - (smooth_term if HAS_SMOOTHING else 0.0)
                    grad = base * scale
                tl.store(dx_row + cols, grad, mask=mask)

    @triton.jit
    def _ce_fwd_bwd_inplace_kernel(
        LOGITS_ptr,
        TARGETS_ptr,
        LOSS_ptr,
        SCALE_ptr,
        stride_l,
        V,
        ignore_index,
        softcap,
        label_smoothing,
        HAS_SOFTCAP: tl.constexpr,
        HAS_SMOOTHING: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Combined fwd+bwd in-place for chunked linear CE (avoids extra launch)."""
        row = tl.program_id(0)
        target = tl.load(TARGETS_ptr + row)
        row_ptr = LOGITS_ptr + row * stride_l

        if target == ignore_index:
            tl.store(LOSS_ptr + row, 0.0)
            if SINGLE_TILE:
                cols = tl.arange(0, BLOCK_V)
                tl.store(row_ptr + cols, 0.0, mask=cols < V)
            else:
                for start in range(0, V, BLOCK_V):
                    cols = start + tl.arange(0, BLOCK_V)
                    tl.store(row_ptr + cols, 0.0, mask=cols < V)
            return

        scale = tl.load(SCALE_ptr).to(tl.float32)
        one_minus_a = 1.0 - label_smoothing
        smooth_term = label_smoothing / V

        if SINGLE_TILE:
            cols = tl.arange(0, BLOCK_V)
            mask = cols < V
            x_raw = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            if HAS_SOFTCAP:
                t = tl.extra.cuda.libdevice.tanh(x_raw / softcap)
                x = tl.where(mask, softcap * t, -float("inf"))
                m_i = tl.max(x, axis=0)
                ex = tl.exp(x - m_i)
                l_i = tl.sum(ex, axis=0)
                lse = m_i + tl.log(l_i)
                prob = ex / l_i
                x_sum = tl.sum(tl.where(mask, x, 0.0), axis=0) if HAS_SMOOTHING else 0.0
                base = prob - tl.where(cols == target, one_minus_a, 0.0) - (smooth_term if HAS_SMOOTHING else 0.0)
                grad = base * (1.0 - t * t) * scale
            else:
                m_i = tl.max(x_raw, axis=0)
                ex = tl.exp(x_raw - m_i)
                l_i = tl.sum(ex, axis=0)
                lse = m_i + tl.log(l_i)
                prob = ex / l_i
                x_sum = tl.sum(tl.where(mask, x_raw, 0.0), axis=0) if HAS_SMOOTHING else 0.0
                base = prob - tl.where(cols == target, one_minus_a, 0.0) - (smooth_term if HAS_SMOOTHING else 0.0)
                grad = base * scale
            x_t = tl.load(row_ptr + target).to(tl.float32)
            if HAS_SOFTCAP:
                x_t = softcap * tl.extra.cuda.libdevice.tanh(x_t / softcap)
            loss = (lse - one_minus_a * x_t - smooth_term * x_sum) if HAS_SMOOTHING else (lse - x_t)
            tl.store(LOSS_ptr + row, loss)
            tl.store(row_ptr + cols, grad, mask=mask)
        else:
            m_i = -float("inf")
            l_i = 0.0
            x_sum = 0.0
            for start in range(0, V, BLOCK_V):
                cols = start + tl.arange(0, BLOCK_V)
                mask = cols < V
                x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
                if HAS_SOFTCAP:
                    x = tl.where(mask, softcap * tl.extra.cuda.libdevice.tanh(x / softcap), -float("inf"))
                block_max = tl.max(x, axis=0)
                m_new = tl.maximum(m_i, block_max)
                l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
                m_i = m_new
                if HAS_SMOOTHING:
                    x_sum += tl.sum(tl.where(mask, x, 0.0), axis=0)
            lse = m_i + tl.log(l_i)
            x_t = tl.load(row_ptr + target).to(tl.float32)
            if HAS_SOFTCAP:
                x_t = softcap * tl.extra.cuda.libdevice.tanh(x_t / softcap)
            loss = (lse - one_minus_a * x_t - smooth_term * x_sum) if HAS_SMOOTHING else (lse - x_t)
            tl.store(LOSS_ptr + row, loss)
            for start in range(0, V, BLOCK_V):
                cols = start + tl.arange(0, BLOCK_V)
                mask = cols < V
                x_raw = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
                if HAS_SOFTCAP:
                    t = tl.extra.cuda.libdevice.tanh(x_raw / softcap)
                    prob = tl.exp(softcap * t - lse)
                    base = prob - tl.where(cols == target, one_minus_a, 0.0) - (smooth_term if HAS_SMOOTHING else 0.0)
                    grad = base * (1.0 - t * t) * scale
                else:
                    prob = tl.exp(x_raw - lse)
                    base = prob - tl.where(cols == target, one_minus_a, 0.0) - (smooth_term if HAS_SMOOTHING else 0.0)
                    grad = base * scale
                tl.store(row_ptr + cols, grad, mask=mask)


def _choose_ce_config(v: int) -> tuple[int, int, bool]:
    """Select (BLOCK_V, num_warps, single_tile) tuned for Blackwell/Ampere SRAM."""
    next_p2 = triton.next_power_of_2(v)
    if next_p2 <= 1024:
        return next_p2, 4, True
    if next_p2 <= 4096:
        return next_p2, 8, True
    if next_p2 <= 16384:
        return next_p2, 16, True
    if next_p2 <= 32768:
        return 32768, 32, True
    return 16384, 16, False


class _FusedCrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
        softcap: float,
        label_smoothing: float,
        inplace: bool,
    ) -> torch.Tensor:
        logits_2d = logits.reshape(-1, logits.shape[-1]).contiguous()
        targets_1d = targets.reshape(-1).to(torch.int64).contiguous()
        M, V = logits_2d.shape

        valid_t = (targets_1d != ignore_index).sum().to(torch.float32)
        inv_valid = torch.where(valid_t > 0, valid_t.reciprocal(), torch.zeros_like(valid_t))

        use_2d = V > 32768
        if use_2d:
            # 2D-parallel chunked path tuned on sm_120 (bv=4096, nw=8 -> ~100% HBM bandwidth)
            block_v = 4096
            num_warps = 8
            n_chunks = triton.cdiv(V, block_v)
            chunk_lse = torch.empty((M, n_chunks), device=logits.device, dtype=torch.float32)
            has_smooth = label_smoothing > 0.0
            chunk_sum = torch.empty((M, n_chunks), device=logits.device, dtype=torch.float32) if has_smooth else chunk_lse
            target_logit = torch.empty((M,), device=logits.device, dtype=torch.float32)

            _ce_chunked_2d_fwd_kernel[(M, n_chunks)](
                logits_2d, targets_1d, chunk_lse, chunk_sum, target_logit,
                stride_l=logits_2d.stride(0),
                V=V,
                N_CHUNKS=n_chunks,
                ignore_index=ignore_index,
                softcap=float(softcap),
                HAS_SOFTCAP=softcap > 0.0,
                HAS_SMOOTHING=has_smooth,
                BLOCK_V=block_v,
                num_warps=num_warps,
            )
            lse_vec = torch.empty((M,), device=logits.device, dtype=torch.float32)
            loss_vec = torch.empty((M,), device=logits.device, dtype=torch.float32)
            block_c = triton.next_power_of_2(n_chunks)
            _ce_chunked_2d_finalize_kernel[(M,)](
                chunk_lse, chunk_sum, target_logit, targets_1d, lse_vec, loss_vec,
                N_CHUNKS=n_chunks,
                BLOCK_C=block_c,
                V=V,
                ignore_index=ignore_index,
                label_smoothing=float(label_smoothing),
                HAS_SMOOTHING=has_smooth,
                num_warps=2,
            )

            ctx.save_for_backward(logits_2d, targets_1d, lse_vec, inv_valid)
            ctx.meta = (True, V, n_chunks, ignore_index, float(softcap), float(label_smoothing), block_v, num_warps, True, logits.shape, inplace)
            return loss_vec.sum() * inv_valid

        loss_vec = torch.empty((M,), device=logits.device, dtype=torch.float32)
        lse_vec = torch.empty((M,), device=logits.device, dtype=torch.float32)
        block_v, num_warps, single_tile = _choose_ce_config(V)

        _ce_fwd_kernel[(M,)](
            logits_2d, targets_1d, loss_vec, lse_vec, logits_2d.stride(0), V,
            ignore_index, float(softcap), float(label_smoothing),
            HAS_SOFTCAP=softcap > 0.0,
            HAS_SMOOTHING=label_smoothing > 0.0,
            SINGLE_TILE=single_tile,
            BLOCK_V=block_v,
            num_warps=num_warps,
        )

        ctx.save_for_backward(logits_2d, targets_1d, lse_vec, inv_valid)
        ctx.meta = (False, V, 1, ignore_index, float(softcap), float(label_smoothing), block_v, num_warps, single_tile, logits.shape, inplace)
        return loss_vec.sum() * inv_valid

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        logits_2d, targets_1d, lse_vec, inv_valid = ctx.saved_tensors
        use_2d, V, n_chunks, ignore_index, softcap, label_smoothing, block_v, num_warps, single_tile, orig_shape, inplace = ctx.meta
        M = logits_2d.shape[0]
        scale = inv_valid * grad_output.to(torch.float32)
        dlogits = logits_2d if inplace else torch.empty_like(logits_2d)

        if use_2d:
            _ce_chunked_2d_bwd_kernel[(M, n_chunks)](
                logits_2d, targets_1d, lse_vec, scale, dlogits,
                stride_l=logits_2d.stride(0),
                stride_dx=dlogits.stride(0),
                V=V,
                ignore_index=ignore_index,
                softcap=softcap,
                label_smoothing=label_smoothing,
                HAS_SOFTCAP=softcap > 0.0,
                HAS_SMOOTHING=label_smoothing > 0.0,
                BLOCK_V=block_v,
                num_warps=num_warps,
            )
            return dlogits.view(orig_shape), None, None, None, None, None

        _ce_bwd_kernel[(M,)](
            logits_2d, targets_1d, lse_vec, scale, dlogits,
            logits_2d.stride(0), dlogits.stride(0), V,
            ignore_index, softcap, label_smoothing,
            HAS_SOFTCAP=softcap > 0.0,
            HAS_SMOOTHING=label_smoothing > 0.0,
            SINGLE_TILE=single_tile,
            BLOCK_V=block_v,
            num_warps=num_warps,
        )
        return dlogits.view(orig_shape), None, None, None, None, None


def _ce_eager(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    softcap: float,
    label_smoothing: float,
) -> torch.Tensor:
    l2d = logits.reshape(-1, logits.shape[-1]).float()
    t1d = targets.reshape(-1).long()
    if softcap > 0.0:
        l2d = softcap * torch.tanh(l2d / softcap)
    valid = (t1d != ignore_index).sum()
    if valid.item() == 0:
        return l2d.sum() * 0.0
    return F.cross_entropy(l2d, t1d, ignore_index=ignore_index, label_smoothing=label_smoothing, reduction="mean")


def fast_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    softcap: float = 0.0,
    label_smoothing: float = 0.0,
    inplace: bool = False,
    use_triton: bool = True,
) -> torch.Tensor:
    """Fused online-softmax cross-entropy with optional softcap and label smoothing.

    When ``inplace=True``, the backward kernel overwrites ``logits`` with its
    gradient directly, eliminating the extra ``(B*T, V)`` allocation and
    matching Unsloth-class HBM traffic.
    """
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
    if can_use_triton(logits, enabled=use_triton):
        return _FusedCrossEntropyFn.apply(logits, targets, ignore_index, float(softcap), float(label_smoothing), inplace)
    return _ce_eager(logits, targets, ignore_index, float(softcap), float(label_smoothing))


class _ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    """Chunked ``cross_entropy(hidden @ weight.T, targets)`` without full logits."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
        chunk_size: int,
        softcap: float,
        label_smoothing: float,
        recompute_logits: bool,
        use_triton: bool,
    ) -> torch.Tensor:
        h_2d = hidden.reshape(-1, hidden.shape[-1]).contiguous()
        t_1d = targets.reshape(-1).to(torch.int64).contiguous()
        N, _ = h_2d.shape
        V = weight.shape[0]

        valid_t = (t_1d != ignore_index).sum().to(torch.float32)
        if int(valid_t.item()) == 0:
            ctx.empty = True
            return (h_2d.sum() + weight.sum()) * 0.0

        inv_valid = valid_t.reciprocal()
        use_triton_now = can_use_triton(h_2d, enabled=use_triton)
        block_v, num_warps, single_tile = _choose_ce_config(V)

        total_loss = torch.zeros((), device=h_2d.device, dtype=torch.float32)
        need_grads = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        eager_bwd = need_grads and not recompute_logits

        dh = torch.empty_like(h_2d) if (eager_bwd and ctx.needs_input_grad[0]) else None
        dw = torch.zeros_like(weight, dtype=h_2d.dtype) if (eager_bwd and ctx.needs_input_grad[1]) else None

        for start in range(0, N, chunk_size):
            end = min(N, start + chunk_size)
            t_c = t_1d[start:end]
            if not (t_c != ignore_index).any():
                if dh is not None:
                    dh[start:end].zero_()
                continue

            h_c = h_2d[start:end]
            w_c = weight.to(h_c.dtype)
            logits_c = torch.matmul(h_c, w_c.t())

            if use_triton_now:
                m_c = end - start
                loss_vec = torch.empty((m_c,), device=h_2d.device, dtype=torch.float32)
                if eager_bwd:
                    _ce_fwd_bwd_inplace_kernel[(m_c,)](
                        logits_c, t_c, loss_vec, inv_valid,
                        logits_c.stride(0), V, ignore_index, float(softcap), float(label_smoothing),
                        HAS_SOFTCAP=softcap > 0.0,
                        HAS_SMOOTHING=label_smoothing > 0.0,
                        SINGLE_TILE=single_tile,
                        BLOCK_V=block_v, num_warps=num_warps,
                    )
                    total_loss += loss_vec.sum()
                    if dh is not None:
                        dh[start:end] = torch.matmul(logits_c, w_c)
                    if dw is not None:
                        dw.addmm_(logits_c.t(), h_c)
                else:
                    lse_vec = torch.empty((m_c,), device=h_2d.device, dtype=torch.float32)
                    _ce_fwd_kernel[(m_c,)](
                        logits_c, t_c, loss_vec, lse_vec,
                        logits_c.stride(0), V, ignore_index, float(softcap), float(label_smoothing),
                        HAS_SOFTCAP=softcap > 0.0,
                        HAS_SMOOTHING=label_smoothing > 0.0,
                        SINGLE_TILE=single_tile,
                        BLOCK_V=block_v, num_warps=num_warps,
                    )
                    total_loss += loss_vec.sum()
            else:
                l_f = logits_c.float()
                if softcap > 0.0:
                    l_f = softcap * torch.tanh(l_f / softcap)
                loss_c = F.cross_entropy(l_f, t_c, ignore_index=ignore_index, label_smoothing=label_smoothing, reduction="sum")
                total_loss += loss_c.detach()
                if eager_bwd:
                    probs = F.softmax(l_f, dim=-1)
                    valid_m = t_c != ignore_index
                    probs[valid_m, t_c[valid_m]] -= (1.0 - label_smoothing)
                    if label_smoothing > 0.0:
                        probs[valid_m] -= label_smoothing / V
                    probs[~valid_m] = 0.0
                    if softcap > 0.0:
                        th = torch.tanh(logits_c.float() / softcap)
                        probs = probs * (1.0 - th * th)
                    dlogits_c = (probs * inv_valid).to(h_c.dtype)
                    if dh is not None:
                        dh[start:end] = torch.matmul(dlogits_c, w_c)
                    if dw is not None:
                        dw.addmm_(dlogits_c.t(), h_c)

        ctx.empty = False
        ctx.eager_bwd = eager_bwd
        ctx.hidden_shape = hidden.shape
        ctx.weight_dtype = weight.dtype
        ctx.meta = (ignore_index, chunk_size, float(softcap), float(label_smoothing), inv_valid, block_v, num_warps, single_tile, use_triton_now)
        if eager_bwd:
            ctx.save_for_backward(
                dh if dh is not None else torch.empty(0, device=h_2d.device),
                dw.to(weight.dtype) if dw is not None else torch.empty(0, device=h_2d.device),
            )
            ctx.has_dh = dh is not None
            ctx.has_dw = dw is not None
        else:
            ctx.save_for_backward(h_2d, weight, t_1d)
        return total_loss * inv_valid

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.empty:
            return None, None, None, None, None, None, None, None, None

        if ctx.eager_bwd:
            dh_s, dw_s = ctx.saved_tensors
            dh = (dh_s * grad_output).view(ctx.hidden_shape) if ctx.has_dh else None
            dw = (dw_s * grad_output).to(ctx.weight_dtype) if ctx.has_dw else None
            return dh, dw, None, None, None, None, None, None, None

        h_2d, weight, t_1d = ctx.saved_tensors
        ignore_index, chunk_size, softcap, label_smoothing, inv_valid, block_v, num_warps, single_tile, use_triton_now = ctx.meta
        N = h_2d.shape[0]
        V = weight.shape[0]
        scale = inv_valid * grad_output.to(torch.float32)

        dh = torch.empty_like(h_2d) if ctx.needs_input_grad[0] else None
        dw = torch.zeros_like(weight, dtype=h_2d.dtype) if ctx.needs_input_grad[1] else None

        for start in range(0, N, chunk_size):
            end = min(N, start + chunk_size)
            t_c = t_1d[start:end]
            if not (t_c != ignore_index).any():
                if dh is not None:
                    dh[start:end].zero_()
                continue

            h_c = h_2d[start:end]
            w_c = weight.to(h_c.dtype)
            logits_c = torch.matmul(h_c, w_c.t())

            if use_triton_now:
                m_c = end - start
                dummy_loss = torch.empty((m_c,), device=h_2d.device, dtype=torch.float32)
                _ce_fwd_bwd_inplace_kernel[(m_c,)](
                    logits_c, t_c, dummy_loss, scale,
                    logits_c.stride(0), V, ignore_index, softcap, label_smoothing,
                    HAS_SOFTCAP=softcap > 0.0,
                    HAS_SMOOTHING=label_smoothing > 0.0,
                    SINGLE_TILE=single_tile,
                    BLOCK_V=block_v, num_warps=num_warps,
                )
                dlogits_c = logits_c
            else:
                l_f = logits_c.float()
                if softcap > 0.0:
                    l_f = softcap * torch.tanh(l_f / softcap)
                probs = F.softmax(l_f, dim=-1)
                valid_m = t_c != ignore_index
                probs[valid_m, t_c[valid_m]] -= (1.0 - label_smoothing)
                if label_smoothing > 0.0:
                    probs[valid_m] -= label_smoothing / V
                probs[~valid_m] = 0.0
                if softcap > 0.0:
                    th = torch.tanh(logits_c.float() / softcap)
                    probs = probs * (1.0 - th * th)
                dlogits_c = (probs * scale).to(h_c.dtype)

            if dh is not None:
                dh[start:end] = torch.matmul(dlogits_c, w_c)
            if dw is not None:
                dw.addmm_(dlogits_c.t(), h_c)

        return (
            dh.view(ctx.hidden_shape) if dh is not None else None,
            dw.to(ctx.weight_dtype) if dw is not None else None,
            None, None, None, None, None, None, None,
        )


def fast_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    chunk_size: int = 1024,
    softcap: float = 0.0,
    label_smoothing: float = 0.0,
    recompute_logits: bool = True,
    use_triton: bool = True,
) -> torch.Tensor:
    """Compute ``cross_entropy(hidden @ weight.T, targets)`` without full logits allocation."""
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
    return _ChunkedLinearCrossEntropyFn.apply(
        hidden,
        weight,
        targets,
        ignore_index,
        chunk_size,
        float(softcap),
        float(label_smoothing),
        recompute_logits,
        use_triton,
    )
