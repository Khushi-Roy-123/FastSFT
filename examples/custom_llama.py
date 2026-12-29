"""Standalone custom decoder-only Transformer (Llama/SwiGLU/RoPE/GQA style).

Supports leak-free packed sequence training via ``doc_ids`` (block-diagonal
causal attention mask) and reset ``position_ids`` for RoPE.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastsft.data import build_packed_causal_mask
from fastsft.kernels.flash_varlen import doc_ids_to_cu_seqlens, fast_flash_varlen_attn
from fastsft.kernels.rope import fast_rope


@dataclass
class CustomLMConfig:
    vocab_size: int = 32000
    hidden_size: int = 1024
    intermediate_size: int = 2816
    num_layers: int = 8
    num_heads: int = 16
    num_kv_heads: int = 4
    max_seq_len: int = 2048
    rms_eps: float = 1e-6
    rope_theta: float = 10000.0
    use_fast_rope: bool = False
    rope_inplace: bool = False
    use_flash_varlen: bool = False


class RMSNorm(nn.Module):
    """Standard PyTorch RMSNorm (auto-patched to FastRMSNorm by fastsft)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return out.to(x.dtype) * self.weight


class RotaryCache(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def get(self, seq_len: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cos[:seq_len].to(dtype), self.sin[:seq_len].to(dtype)


class SwiGLUMLP(nn.Module):
    """Standard SwiGLU MLP (auto-patched to FastSwiGLUMLP by fastsft)."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: CustomLMConfig) -> None:
        super().__init__()
        self.n_heads = cfg.num_heads
        self.n_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.use_fast_rope = cfg.use_fast_rope
        self.rope_inplace = cfg.rope_inplace
        self.use_flash_varlen = cfg.use_flash_varlen

        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
    ) -> torch.Tensor:
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if position_ids is not None:
            cos_p = cos[position_ids].unsqueeze(1).to(q.dtype)
            sin_p = sin[position_ids].unsqueeze(1).to(q.dtype)
            cos_full = torch.cat((cos_p, cos_p), dim=-1)
            sin_full = torch.cat((sin_p, sin_p), dim=-1)
            d = q.shape[-1] // 2
            q = q * cos_full + torch.cat((-q[..., d:], q[..., :d]), dim=-1) * sin_full
            k = k * cos_full + torch.cat((-k[..., d:], k[..., :d]), dim=-1) * sin_full
        else:
            q, k = fast_rope(q, k, cos, sin, inplace=self.rope_inplace, use_triton=self.use_fast_rope)

        if self.use_flash_varlen and cu_seqlens is not None and B == 1:
            qt = q.squeeze(0).transpose(0, 1)  # (S, H_q, D)
            kt = k.squeeze(0).transpose(0, 1)
            vt = v.squeeze(0).transpose(0, 1)
            ot = fast_flash_varlen_attn(qt, kt, vt, cu_seqlens, max_seqlen=max_seqlen, causal=True)
            return self.o_proj(ot.contiguous().view(B, S, -1))

        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        if attn_mask is not None:
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(attn.transpose(1, 2).contiguous().view(B, S, -1))


class DecoderBlock(nn.Module):
    def __init__(self, cfg: CustomLMConfig) -> None:
        super().__init__()
        self.input_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.post_attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_eps)
        self.mlp = SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.input_norm(x), cos, sin,
            attn_mask=attn_mask, position_ids=position_ids,
            cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
        )
        x = x + self.mlp(self.post_attn_norm(x))
        return x


class CustomDecoderLM(nn.Module):
    """Any custom decoder-only LM implementing ``forward_hidden`` gets chunked CE for free."""

    def __init__(self, cfg: CustomLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.rope = RotaryCache(cfg.hidden_size // cfg.num_heads, cfg.max_seq_len, cfg.rope_theta)
        self.layers = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.embed(input_ids)
        max_pos = int(position_ids.max().item()) + 1 if position_ids is not None else input_ids.shape[1]
        cos, sin = self.rope.get(max(max_pos, input_ids.shape[1]), h.dtype)
        cu_seqlens, max_seqlen = (None, None)
        attn_mask = None
        if doc_ids is not None:
            if self.cfg.use_flash_varlen and input_ids.shape[0] == 1:
                cu_seqlens, max_seqlen = doc_ids_to_cu_seqlens(doc_ids)
            else:
                attn_mask = build_packed_causal_mask(doc_ids)
        for layer in self.layers:
            h = layer(h, cos, sin, attn_mask=attn_mask, position_ids=position_ids, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
        return self.norm(h)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.lm_head(
            self.forward_hidden(input_ids, attention_mask, doc_ids=doc_ids, position_ids=position_ids)
        )
