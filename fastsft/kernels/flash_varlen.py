"""Custom Triton FlashAttention-2 Varlen Packing Kernel (forward + backward).

Designed for packed variable-length SFT sequences described by ``cu_seqlens``:
    - O(N) SRAM/memory scaling: NEVER materializes the (S, S) attention matrix
    - Exact per-document causal masking: ZERO cross-document attention leakage
    - Native Grouped-Query Attention (GQA) support (H_k <= H_q)
    - Exact FlashAttention-2 backward pass with **zero atomic operations**:
        * dQ kernel parallelizes over (M-tile, doc, q_head)
        * dK/dV kernel parallelizes over (N-tile, doc, kv_head) and loops over
          the GQA query-head group in registers
    - Automatic PyTorch SDPA fallback on CPU or head_dim > 128

Layout:
    q:          (total_tokens, H_q, D)
    k, v:       (total_tokens, H_k, D)
    cu_seqlens: (num_docs + 1,) int32 cumulative sequence offsets
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from fastsft.kernels import HAS_TRITON, can_use_triton


def doc_ids_to_cu_seqlens(doc_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Convert padded 1D/2D ``doc_ids`` (``-1`` = pad) to packed ``(cu_seqlens, max_seqlen)``.

    Note: assumes tokens within each document appear contiguously in order,
    which matches ``SequencePacker.pack()``.
    """
    if doc_ids.ndim == 2:
        # Handle batch dimension by creating unique contiguous document spans
        lengths: list[int] = []
        for row in doc_ids.tolist():
            cur_doc = None
            cur_len = 0
            for d in row:
                if d < 0:
                    if cur_len > 0:
                        lengths.append(cur_len)
                        cur_doc = None
                        cur_len = 0
                    continue
                if d != cur_doc:
                    if cur_len > 0:
                        lengths.append(cur_len)
                    cur_doc = d
                    cur_len = 1
                else:
                    cur_len += 1
            if cur_len > 0:
                lengths.append(cur_len)
    else:
        lengths = []
        cur_doc = None
        cur_len = 0
        for d in doc_ids.tolist():
            if d < 0:
                if cur_len > 0:
                    lengths.append(cur_len)
                    cur_doc = None
                    cur_len = 0
                continue
            if d != cur_doc:
                if cur_len > 0:
                    lengths.append(cur_len)
                cur_doc = d
                cur_len = 1
            else:
                cur_len += 1
        if cur_len > 0:
            lengths.append(cur_len)

    if not lengths:
        return torch.tensor([0], device=doc_ids.device, dtype=torch.int32), 0
    cu = [0]
    for ln in lengths:
        cu.append(cu[-1] + ln)
    cu_t = torch.tensor(cu, device=doc_ids.device, dtype=torch.int32)
    return cu_t, max(lengths)


if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _flash_varlen_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, O_ptr, L_ptr, CU_ptr,
        stride_qt, stride_qh,
        stride_kt, stride_kh,
        stride_vt, stride_vh,
        stride_ot, stride_oh,
        stride_lt, stride_lh,
        sm_scale,
        H_Q,
        GROUP_SIZE,
        HEAD_DIM,
        CAUSAL: tl.constexpr,
        IEEE_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tile_m = tl.program_id(0)
        doc_head = tl.program_id(1)
        doc_id = doc_head // H_Q
        h_q = doc_head % H_Q
        h_kv = h_q // GROUP_SIZE

        doc_start = tl.load(CU_ptr + doc_id)
        doc_end = tl.load(CU_ptr + doc_id + 1)
        seq_len = doc_end - doc_start

        m_start = tile_m * BLOCK_M
        if m_start >= seq_len:
            return

        offs_m = m_start + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < seq_len
        mask_d = offs_d < HEAD_DIM

        q_ptrs = Q_ptr + (doc_start + offs_m[:, None]) * stride_qt + h_q * stride_qh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

        n_limit = tl.minimum(seq_len, m_start + BLOCK_M) if CAUSAL else seq_len
        for n_start in range(0, n_limit, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_len

            k_ptrs = K_ptr + (doc_start + offs_n[:, None]) * stride_kt + h_kv * stride_kh + offs_d[None, :]
            v_ptrs = V_ptr + (doc_start + offs_n[:, None]) * stride_vt + h_kv * stride_vh + offs_d[None, :]
            k = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

            if IEEE_FP32:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale
            else:
                qk = tl.dot(q, tl.trans(k)) * sm_scale

            valid = mask_n[None, :]
            if CAUSAL:
                valid = valid & (offs_n[None, :] <= offs_m[:, None])
            qk = tl.where(valid, qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            # Avoid exp(-inf - (-inf)) NaN for masked-out M rows
            m_ij_safe = tl.where(mask_m, m_ij, 0.0)
            m_i_safe = tl.where(mask_m, m_i, 0.0)
            p = tl.where(valid, tl.exp(qk - m_ij_safe[:, None]), 0.0)
            alpha = tl.exp(m_i_safe - m_ij_safe)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            if IEEE_FP32:
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
            else:
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        l_safe = tl.where(mask_m & (l_i > 0.0), l_i, 1.0)
        out = acc / l_safe[:, None]
        o_ptrs = O_ptr + (doc_start + offs_m[:, None]) * stride_ot + h_q * stride_oh + offs_d[None, :]
        tl.store(o_ptrs, out.to(O_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_d[None, :])

        lse = m_i + tl.log(l_safe)
        l_ptrs = L_ptr + (doc_start + offs_m) * stride_lt + h_q * stride_lh
        tl.store(l_ptrs, lse, mask=mask_m)

    @triton.jit
    def _flash_varlen_bwd_dq_kernel(
        Q_ptr, K_ptr, V_ptr, DO_ptr, L_ptr, D_ptr, DQ_ptr, CU_ptr,
        stride_qt, stride_qh,
        stride_kt, stride_kh,
        stride_vt, stride_vh,
        stride_dot, stride_doh,
        stride_lt, stride_lh,
        stride_dt, stride_dh,
        stride_dqt, stride_dqh,
        sm_scale,
        H_Q,
        GROUP_SIZE,
        HEAD_DIM,
        CAUSAL: tl.constexpr,
        IEEE_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tile_m = tl.program_id(0)
        doc_head = tl.program_id(1)
        doc_id = doc_head // H_Q
        h_q = doc_head % H_Q
        h_kv = h_q // GROUP_SIZE

        doc_start = tl.load(CU_ptr + doc_id)
        doc_end = tl.load(CU_ptr + doc_id + 1)
        seq_len = doc_end - doc_start

        m_start = tile_m * BLOCK_M
        if m_start >= seq_len:
            return

        offs_m = m_start + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < seq_len
        mask_d = offs_d < HEAD_DIM

        q = tl.load(Q_ptr + (doc_start + offs_m[:, None]) * stride_qt + h_q * stride_qh + offs_d[None, :],
                    mask=mask_m[:, None] & mask_d[None, :], other=0.0)
        do = tl.load(DO_ptr + (doc_start + offs_m[:, None]) * stride_dot + h_q * stride_doh + offs_d[None, :],
                     mask=mask_m[:, None] & mask_d[None, :], other=0.0)
        lse = tl.load(L_ptr + (doc_start + offs_m) * stride_lt + h_q * stride_lh, mask=mask_m, other=0.0)
        delta = tl.load(D_ptr + (doc_start + offs_m) * stride_dt + h_q * stride_dh, mask=mask_m, other=0.0)

        dq = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        n_limit = tl.minimum(seq_len, m_start + BLOCK_M) if CAUSAL else seq_len

        for n_start in range(0, n_limit, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_len

            k = tl.load(K_ptr + (doc_start + offs_n[:, None]) * stride_kt + h_kv * stride_kh + offs_d[None, :],
                        mask=mask_n[:, None] & mask_d[None, :], other=0.0)
            v = tl.load(V_ptr + (doc_start + offs_n[:, None]) * stride_vt + h_kv * stride_vh + offs_d[None, :],
                        mask=mask_n[:, None] & mask_d[None, :], other=0.0)

            if IEEE_FP32:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale
                dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            else:
                qk = tl.dot(q, tl.trans(k)) * sm_scale
                dp = tl.dot(do, tl.trans(v))

            valid = mask_m[:, None] & mask_n[None, :]
            if CAUSAL:
                valid = valid & (offs_n[None, :] <= offs_m[:, None])
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            ds = (p * (dp - delta[:, None]) * sm_scale).to(k.dtype)

            if IEEE_FP32:
                dq += tl.dot(ds, k, input_precision="ieee")
            else:
                dq += tl.dot(ds, k)

        tl.store(DQ_ptr + (doc_start + offs_m[:, None]) * stride_dqt + h_q * stride_dqh + offs_d[None, :],
                 dq.to(DQ_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_d[None, :])

    @triton.jit
    def _flash_varlen_bwd_dkdv_kernel(
        Q_ptr, K_ptr, V_ptr, DO_ptr, L_ptr, D_ptr, DK_ptr, DV_ptr, CU_ptr,
        stride_qt, stride_qh,
        stride_kt, stride_kh,
        stride_vt, stride_vh,
        stride_dot, stride_doh,
        stride_lt, stride_lh,
        stride_dt, stride_dh,
        stride_dkt, stride_dkh,
        stride_dvt, stride_dvh,
        sm_scale,
        H_KV,
        GROUP_SIZE,
        HEAD_DIM,
        CAUSAL: tl.constexpr,
        IEEE_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tile_n = tl.program_id(0)
        doc_kv = tl.program_id(1)
        doc_id = doc_kv // H_KV
        h_kv = doc_kv % H_KV

        doc_start = tl.load(CU_ptr + doc_id)
        doc_end = tl.load(CU_ptr + doc_id + 1)
        seq_len = doc_end - doc_start

        n_start = tile_n * BLOCK_N
        if n_start >= seq_len:
            return

        offs_n = n_start + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_n = offs_n < seq_len
        mask_d = offs_d < HEAD_DIM

        k = tl.load(K_ptr + (doc_start + offs_n[:, None]) * stride_kt + h_kv * stride_kh + offs_d[None, :],
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        v = tl.load(V_ptr + (doc_start + offs_n[:, None]) * stride_vt + h_kv * stride_vh + offs_d[None, :],
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)

        dk = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

        m_begin = (n_start // BLOCK_M) * BLOCK_M if CAUSAL else 0
        # Loop over all query heads sharing this kv head (eliminates GQA atomics!)
        for g in range(0, GROUP_SIZE):
            h_q = h_kv * GROUP_SIZE + g
            for m_start in range(m_begin, seq_len, BLOCK_M):
                offs_m = m_start + tl.arange(0, BLOCK_M)
                mask_m = offs_m < seq_len

                q = tl.load(Q_ptr + (doc_start + offs_m[:, None]) * stride_qt + h_q * stride_qh + offs_d[None, :],
                            mask=mask_m[:, None] & mask_d[None, :], other=0.0)
                do = tl.load(DO_ptr + (doc_start + offs_m[:, None]) * stride_dot + h_q * stride_doh + offs_d[None, :],
                             mask=mask_m[:, None] & mask_d[None, :], other=0.0)
                lse = tl.load(L_ptr + (doc_start + offs_m) * stride_lt + h_q * stride_lh, mask=mask_m, other=0.0)
                delta = tl.load(D_ptr + (doc_start + offs_m) * stride_dt + h_q * stride_dh, mask=mask_m, other=0.0)

                if IEEE_FP32:
                    qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale
                    dp = tl.dot(do, tl.trans(v), input_precision="ieee")
                else:
                    qk = tl.dot(q, tl.trans(k)) * sm_scale
                    dp = tl.dot(do, tl.trans(v))

                valid = mask_m[:, None] & mask_n[None, :]
                if CAUSAL:
                    valid = valid & (offs_n[None, :] <= offs_m[:, None])
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                ds = (p * (dp - delta[:, None]) * sm_scale).to(q.dtype)

                if IEEE_FP32:
                    dv += tl.dot(tl.trans(p.to(do.dtype)), do, input_precision="ieee")
                    dk += tl.dot(tl.trans(ds), q, input_precision="ieee")
                else:
                    dv += tl.dot(tl.trans(p.to(do.dtype)), do)
                    dk += tl.dot(tl.trans(ds), q)

        tl.store(DK_ptr + (doc_start + offs_n[:, None]) * stride_dkt + h_kv * stride_dkh + offs_d[None, :],
                 dk.to(DK_ptr.dtype.element_ty), mask=mask_n[:, None] & mask_d[None, :])
        tl.store(DV_ptr + (doc_start + offs_n[:, None]) * stride_dvt + h_kv * stride_dvh + offs_d[None, :],
                 dv.to(DV_ptr.dtype.element_ty), mask=mask_n[:, None] & mask_d[None, :])


def _flash_varlen_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    causal: bool,
    sm_scale: float,
) -> torch.Tensor:
    """Exact per-document SDPA fallback (zero cross-document leakage)."""
    out = torch.empty_like(q)
    H_q, H_kv = q.shape[1], k.shape[1]
    rep = H_q // H_kv
    bounds = cu_seqlens.tolist()
    for s, e in zip(bounds[:-1], bounds[1:]):
        if e <= s:
            continue
        qi = q[s:e].transpose(0, 1).unsqueeze(0)   # (1, H_q, L, D)
        ki = k[s:e].transpose(0, 1).unsqueeze(0)   # (1, H_kv, L, D)
        vi = v[s:e].transpose(0, 1).unsqueeze(0)
        if rep > 1:
            ki = ki.repeat_interleave(rep, dim=1)
            vi = vi.repeat_interleave(rep, dim=1)
        oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=causal, scale=sm_scale)
        out[s:e] = oi.squeeze(0).transpose(0, 1)
    return out


class _FlashVarlenAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        causal: bool,
        sm_scale: float,
    ) -> torch.Tensor:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        cu_c = cu_seqlens.to(torch.int32).contiguous()

        T, H_q, D = q_c.shape
        H_kv = k_c.shape[1]
        num_docs = cu_c.numel() - 1
        group_size = H_q // H_kv

        out = torch.empty_like(q_c)
        lse = torch.empty((T, H_q), device=q_c.device, dtype=torch.float32)

        block_d = max(16, triton.next_power_of_2(D))
        ieee_fp32 = q_c.dtype == torch.float32
        if ieee_fp32:
            block_m, block_n, num_stages = 32, 32, 2
        elif block_d <= 64:
            block_m, block_n, num_stages = 64, 64, 2
        else:
            block_m, block_n, num_stages = 32, 32, 2
        num_warps = 4

        grid = (triton.cdiv(max_seqlen, block_m), num_docs * H_q)
        _flash_varlen_fwd_kernel[grid](
            q_c, k_c, v_c, out, lse, cu_c,
            q_c.stride(0), q_c.stride(1),
            k_c.stride(0), k_c.stride(1),
            v_c.stride(0), v_c.stride(1),
            out.stride(0), out.stride(1),
            lse.stride(0), lse.stride(1),
            sm_scale, H_q, group_size, D,
            CAUSAL=causal,
            IEEE_FP32=ieee_fp32,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        ctx.save_for_backward(q_c, k_c, v_c, out, lse, cu_c)
        ctx.meta = (max_seqlen, causal, sm_scale, num_docs, H_q, H_kv, group_size, D, block_m, block_n, block_d, num_warps, num_stages, ieee_fp32)
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q_c, k_c, v_c, out, lse, cu_c = ctx.saved_tensors
        max_seqlen, causal, sm_scale, num_docs, H_q, H_kv, group_size, D, block_m, block_n, block_d, num_warps, num_stages, ieee_fp32 = ctx.meta

        do_c = do.contiguous()
        delta = (do_c.float() * out.float()).sum(dim=-1).contiguous()  # (T, H_q)

        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)

        grid_q = (triton.cdiv(max_seqlen, block_m), num_docs * H_q)
        _flash_varlen_bwd_dq_kernel[grid_q](
            q_c, k_c, v_c, do_c, lse, delta, dq, cu_c,
            q_c.stride(0), q_c.stride(1),
            k_c.stride(0), k_c.stride(1),
            v_c.stride(0), v_c.stride(1),
            do_c.stride(0), do_c.stride(1),
            lse.stride(0), lse.stride(1),
            delta.stride(0), delta.stride(1),
            dq.stride(0), dq.stride(1),
            sm_scale, H_q, group_size, D,
            CAUSAL=causal,
            IEEE_FP32=ieee_fp32,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        grid_kv = (triton.cdiv(max_seqlen, block_n), num_docs * H_kv)
        _flash_varlen_bwd_dkdv_kernel[grid_kv](
            q_c, k_c, v_c, do_c, lse, delta, dk, dv, cu_c,
            q_c.stride(0), q_c.stride(1),
            k_c.stride(0), k_c.stride(1),
            v_c.stride(0), v_c.stride(1),
            do_c.stride(0), do_c.stride(1),
            lse.stride(0), lse.stride(1),
            delta.stride(0), delta.stride(1),
            dk.stride(0), dk.stride(1),
            dv.stride(0), dv.stride(1),
            sm_scale, H_kv, group_size, D,
            CAUSAL=causal,
            IEEE_FP32=ieee_fp32,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        return dq, dk, dv, None, None, None, None


def fast_flash_varlen_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int | None = None,
    causal: bool = True,
    sm_scale: float | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Compute leak-free packed FlashAttention-2 with GQA support.

    Args:
        q: ``(total_tokens, H_q, D)`` query tensor.
        k: ``(total_tokens, H_k, D)`` key tensor (``H_q % H_k == 0``).
        v: ``(total_tokens, H_k, D)`` value tensor.
        cu_seqlens: ``(num_docs + 1,)`` cumulative offsets into ``total_tokens``.
        max_seqlen: Maximum document length (computed from ``cu_seqlens`` if omitted).
        causal: Apply per-document causal masking (default ``True``).
        sm_scale: Softmax scale (defaults to ``1 / sqrt(D)``).
        use_triton: Use Triton FlashAttention kernel on CUDA when supported.
    """
    D = q.shape[-1]
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)
    if max_seqlen is None:
        diffs = cu_seqlens[1:] - cu_seqlens[:-1]
        max_seqlen = int(diffs.max().item()) if diffs.numel() > 0 else 0
    if max_seqlen == 0 or q.shape[0] == 0:
        return torch.empty_like(q)

    if can_use_triton(q, enabled=use_triton) and q.ndim == 3 and D <= 128 and q.shape[1] % k.shape[1] == 0:
        return _FlashVarlenAttnFn.apply(q, k, v, cu_seqlens, int(max_seqlen), bool(causal), scale)
    return _flash_varlen_eager(q, k, v, cu_seqlens, bool(causal), scale)
