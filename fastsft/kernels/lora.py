"""Analytic-backward LoRA linear layer supporting full-precision & 4-bit NF4/INT8 bases.

Avoids PyTorch's intermediate autograd nodes around ``(x @ A^T) @ B^T`` by
computing exact analytical gradients in a single custom ``Function``:
    y = x @ W^T + scale * (x @ A^T) @ B^T + bias
    dA = scale * (dy^T @ B)^T @ x
    dB = scale * dy^T @ (x @ A^T)
    dx = dy @ W + scale * (dy @ B) @ A

For quantized bases (bitsandbytes Linear4bit / Linear8bitLt), we delegate the
frozen base matmul to the wrapped module while keeping the LoRA path analytic.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _FusedLoRAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        bias: torch.Tensor | None,
        scale: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        # Base projection may run in autocast dtype (e.g. bf16) even when weights are fp32
        out = F.linear(x_2d, w, bias)
        c_dtype = out.dtype
        x_c = x_2d.to(c_dtype)
        w_c = w.to(c_dtype)
        a_c = a.to(c_dtype)
        b_c = b.to(c_dtype)

        h = torch.matmul(x_c, a_c.t())  # (N, r) - tiny!
        out.addmm_(h, b_c.t(), beta=1.0, alpha=scale)

        ctx.save_for_backward(x_c, w_c, a_c, b_c, h)
        ctx.scale = scale
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.a_dtype = a.dtype
        ctx.b_dtype = b.dtype
        ctx.has_bias = bias is not None
        return out.view(*orig_shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, w_c, a_c, b_c, h = ctx.saved_tensors
        scale = ctx.scale
        dy_c = dy.reshape(-1, w_c.shape[0]).to(x_c.dtype)

        dx = dw = da = db = dbias = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[2]:
            dy_b = torch.matmul(dy_c, b_c)
        if ctx.needs_input_grad[0]:
            dx = torch.matmul(dy_c, w_c)
            dx.addmm_(dy_b, a_c, beta=1.0, alpha=scale)
            dx = dx.to(ctx.x_dtype).view(ctx.orig_shape)
        if ctx.needs_input_grad[2]:
            da = (scale * torch.matmul(dy_b.t(), x_c)).to(ctx.a_dtype)
        if ctx.needs_input_grad[3]:
            db = (scale * torch.matmul(dy_c.t(), h)).to(ctx.b_dtype)
        if ctx.has_bias and ctx.needs_input_grad[4]:
            dbias = dy_c.sum(dim=0)
        return dx, dw, da, db, dbias, None


class _FusedLoRAQuantizedBranchFn(torch.autograd.Function):
    """Analytic LoRA branch for quantized base layers (NF4 / INT8)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scale: float) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        a_c = a.to(x_2d.dtype)
        b_c = b.to(x_2d.dtype)
        h = torch.matmul(x_2d, a_c.t())
        delta = (scale * torch.matmul(h, b_c.t())).view(*orig_shape[:-1], b_c.shape[0])
        ctx.save_for_backward(x_2d, a_c, b_c, h)
        ctx.scale = scale
        ctx.orig_shape = orig_shape
        ctx.a_dtype = a.dtype
        ctx.b_dtype = b.dtype
        return delta

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, a_c, b_c, h = ctx.saved_tensors
        scale = ctx.scale
        dy_2d = dy.reshape(-1, b_c.shape[0]).to(x_2d.dtype)
        dx = da = db = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            dy_b = torch.matmul(dy_2d, b_c)
        if ctx.needs_input_grad[0]:
            dx = (scale * torch.matmul(dy_b, a_c)).view(ctx.orig_shape)
        if ctx.needs_input_grad[1]:
            da = (scale * torch.matmul(dy_b.t(), x_2d)).to(ctx.a_dtype)
        if ctx.needs_input_grad[2]:
            db = (scale * torch.matmul(dy_2d.t(), h)).to(ctx.b_dtype)
        return dx, da, db, None


class FusedLoRALinear(nn.Module):
    """Drop-in LoRA wrapper around any ``nn.Linear`` (or bitsandbytes quantized linear)."""

    def __init__(
        self,
        base_layer: nn.Module,
        r: int = 16,
        alpha: int = 32,
        dropout: float = 0.0,
        fused: bool = True,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")
        self.base_layer = base_layer
        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self.r = r
        self.alpha = alpha
        self.scale = float(alpha) / float(r)
        self.fused = fused
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        ref_param = next(self.base_layer.parameters())
        device = ref_param.device
        dtype = ref_param.dtype if ref_param.is_floating_point() else torch.bfloat16

        self.lora_A = nn.Parameter(torch.empty((r, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # Exact type check: bitsandbytes Linear4bit / Linear8bitLt subclass nn.Linear
        self._is_standard_linear = type(base_layer) is nn.Linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.dropout(x)
        if self.fused and self._is_standard_linear and self.dropout.__class__ is nn.Identity:
            return _FusedLoRAFn.apply(
                x_in, self.base_layer.weight, self.lora_A, self.lora_B, self.base_layer.bias, self.scale
            )
        base_out = self.base_layer(x)
        if self.fused:
            return base_out + _FusedLoRAQuantizedBranchFn.apply(x_in, self.lora_A, self.lora_B, self.scale)
        a = self.lora_A.to(x_in.dtype)
        b = self.lora_B.to(x_in.dtype)
        return base_out + self.scale * F.linear(F.linear(x_in, a), b)

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        """Merge adapter weights into a standalone ``nn.Linear`` (for fast inference)."""
        if not self._is_standard_linear:
            raise TypeError("merge_to_linear() currently supports standard nn.Linear base layers")
        w = self.base_layer.weight.data.clone()
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scale
        w.add_(delta.to(w.dtype))
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base_layer.bias is not None,
            device=w.device,
            dtype=w.dtype,
        )
        merged.weight.copy_(w)
        if self.base_layer.bias is not None:
            merged.bias.copy_(self.base_layer.bias.data)
        return merged

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, r={self.r}, alpha={self.alpha}, fused={self.fused}"
