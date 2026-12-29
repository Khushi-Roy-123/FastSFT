"""Model-agnostic patching engine for custom PyTorch LLMs and HF models.

Developers can either let ``patch_model`` auto-discover RMSNorm, SwiGLU MLP,
decoder layers, and LoRA linear projections, or pass an explicit ``ModelSpec``
for completely custom architectures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from fastsft.config import TradeoffConfig
from fastsft.kernels.lora import FusedLoRALinear
from fastsft.kernels.layernorm import fast_layernorm
from fastsft.kernels.rmsnorm import fast_rmsnorm
from fastsft.kernels.swiglu import fast_swiglu
from fastsft.kernels.geglu import fast_geglu


@dataclass
class ModelSpec:
    """Explicit contract describing a custom language model's structure.

    All fields are optional; when omitted, ``patch_model`` uses safe naming
    heuristics compatible with Llama, Qwen, Mistral, Gemma, and typical custom
    decoder-only Transformers.
    """

    rmsnorm_names: tuple[str, ...] = ()
    rmsnorm_eps_attr: str = "eps"
    lora_target_suffixes: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )
    mlp_gate_attr: str = "gate_proj"
    mlp_up_attr: str = "up_proj"
    mlp_down_attr: str = "down_proj"
    layers_attr: str | None = None
    lm_head_attr: str | None = "lm_head"
    hidden_forward: Callable[[nn.Module, torch.Tensor, torch.Tensor | None], torch.Tensor] | None = None
    logit_softcap: float = 0.0
    ignore_index: int = -100


@dataclass
class PatchReport:
    """Summary of low-level optimizations applied to a model."""

    profile_name: str
    rmsnorm_patched: int = 0
    layernorm_patched: int = 0
    swiglu_patched: int = 0
    geglu_patched: int = 0
    lora_patched: int = 0
    quantized_linears: int = 0
    checkpointed_layers: int = 0
    total_params: int = 0
    trainable_params: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def trainable_pct(self) -> float:
        return (100.0 * self.trainable_params / self.total_params) if self.total_params else 0.0

    def summary(self) -> str:
        return (
            f"PatchReport(profile={self.profile_name}, rmsnorm={self.rmsnorm_patched}, "
            f"layernorm={self.layernorm_patched}, swiglu={self.swiglu_patched}, "
            f"geglu={self.geglu_patched}, lora={self.lora_patched}, "
            f"quant={self.quantized_linears}, ckpt_layers={self.checkpointed_layers}, "
            f"trainable={self.trainable_params:,}/{self.total_params:,} ({self.trainable_pct:.2f}%))"
        )


class FastRMSNorm(nn.Module):
    """Drop-in replacement for any RMSNorm module using the fused Triton kernel."""

    def __init__(self, weight: nn.Parameter, eps: float = 1e-6, use_triton: bool = True) -> None:
        super().__init__()
        self.weight = weight
        self.eps = float(eps)
        self.use_triton = use_triton

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fast_rmsnorm(x, self.weight, eps=self.eps, use_triton=self.use_triton)

    def extra_repr(self) -> str:
        return f"dim={self.weight.numel()}, eps={self.eps}, triton={self.use_triton}"


class FastLayerNorm(nn.Module):
    """Drop-in replacement for ``nn.LayerNorm`` using the fused Triton kernel."""

    def __init__(
        self,
        weight: nn.Parameter,
        bias: nn.Parameter | None = None,
        eps: float = 1e-5,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.bias = bias
        self.eps = float(eps)
        self.use_triton = use_triton

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fast_layernorm(x, self.weight, self.bias, eps=self.eps, use_triton=self.use_triton)

    def extra_repr(self) -> str:
        return f"dim={self.weight.numel()}, eps={self.eps}, bias={self.bias is not None}, triton={self.use_triton}"


class FastSwiGLUMLP(nn.Module):
    """Drop-in replacement for SwiGLU MLP blocks (``down(silu(gate(x)) * up(x))``)."""

    def __init__(
        self,
        gate_proj: nn.Module,
        up_proj: nn.Module,
        down_proj: nn.Module,
        mode: str = "fused_recompute",
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.mode = mode
        self.use_triton = use_triton

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        act = fast_swiglu(gate, up, mode=self.mode, use_triton=self.use_triton)
        return self.down_proj(act)


class FastGeGLUMLP(nn.Module):
    """Drop-in replacement for GeGLU MLP blocks (``down(gelu_tanh(gate(x)) * up(x))``)."""

    def __init__(
        self,
        gate_proj: nn.Module,
        up_proj: nn.Module,
        down_proj: nn.Module,
        mode: str = "fused_recompute",
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.mode = mode
        self.use_triton = use_triton

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        act = fast_geglu(gate, up, mode=self.mode, use_triton=self.use_triton)
        return self.down_proj(act)


class CheckpointedBlock(nn.Module):
    """Wraps a decoder block with non-reentrant PyTorch gradient checkpointing."""

    def __init__(self, block: nn.Module) -> None:
        super().__init__()
        self.block = block

    def forward(self, *args: Any, **kwargs: Any):
        if self.training and torch.is_grad_enabled():
            def _run(*inner_args):
                return self.block(*inner_args, **kwargs)
            return torch_checkpoint(_run, *args, use_reentrant=False)
        return self.block(*args, **kwargs)


def _get_eps(module: nn.Module, eps_attr: str) -> float:
    for name in (eps_attr, "eps", "variance_epsilon", "epsilon"):
        if hasattr(module, name):
            return float(getattr(module, name))
    return 1e-6


def _is_rmsnorm(name: str, module: nn.Module, spec: ModelSpec) -> bool:
    if isinstance(module, FastRMSNorm):
        return False
    if spec.rmsnorm_names and any(name.endswith(t) for t in spec.rmsnorm_names):
        return hasattr(module, "weight") and isinstance(module.weight, nn.Parameter)
    cls_name = type(module).__name__.lower()
    return (
        "rmsnorm" in cls_name
        and hasattr(module, "weight")
        and isinstance(module.weight, nn.Parameter)
    )


def _is_geglu_mlp(module: nn.Module, spec: ModelSpec) -> bool:
    if isinstance(module, (FastSwiGLUMLP, FastGeGLUMLP)):
        return False
    cls_name = type(module).__name__.lower()
    has_projs = (
        hasattr(module, spec.mlp_gate_attr)
        and hasattr(module, spec.mlp_up_attr)
        and hasattr(module, spec.mlp_down_attr)
    )
    if not has_projs:
        return False
    if "geglu" in cls_name or "gemma" in cls_name:
        return True
    act_fn = getattr(module, "act_fn", None)
    return act_fn is not None and "gelu" in type(act_fn).__name__.lower()


def _is_swiglu_mlp(module: nn.Module, spec: ModelSpec) -> bool:
    if isinstance(module, (FastSwiGLUMLP, FastGeGLUMLP)) or _is_geglu_mlp(module, spec):
        return False
    return (
        hasattr(module, spec.mlp_gate_attr)
        and hasattr(module, spec.mlp_up_attr)
        and hasattr(module, spec.mlp_down_attr)
    )


def _quantize_linear(linear: nn.Linear, mode: str) -> nn.Module:
    """Optionally quantize a single ``nn.Linear`` using bitsandbytes (NF4 / INT8)."""
    try:
        import bitsandbytes as bnb
    except ImportError as exc:
        raise ImportError(
            f"quantization={mode!r} requires bitsandbytes. Install with `pip install bitsandbytes`."
        ) from exc

    device = linear.weight.device
    if mode == "nf4":
        q_layer = bnb.nn.Linear4bit(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            compute_dtype=torch.bfloat16,
            compress_statistics=True,
            quant_type="nf4",
        )
        q_layer.weight = bnb.nn.Params4bit(
            linear.weight.data.to("cpu"),
            requires_grad=False,
            compress_statistics=True,
            quant_type="nf4",
        ).to(device)
    elif mode == "int8":
        q_layer = bnb.nn.Linear8bitLt(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            has_fp16_weights=False,
        )
        q_layer.weight = bnb.nn.Int8Params(
            linear.weight.data.to("cpu"),
            requires_grad=False,
            has_fp16_weights=False,
        ).to(device)
    else:
        return linear

    if linear.bias is not None and q_layer.bias is not None:
        q_layer.bias = nn.Parameter(linear.bias.data.to(device), requires_grad=False)
    return q_layer


def _find_layers_list(model: nn.Module, spec: ModelSpec) -> nn.ModuleList | None:
    candidates: Iterable[str] = (
        (spec.layers_attr,) if spec.layers_attr else ("layers", "model.layers", "transformer.h", "blocks")
    )
    for path in candidates:
        obj: Any = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj
    return None


def _replace_child(parent: nn.Module, attr: str, new_module: nn.Module) -> None:
    setattr(parent, attr, new_module)


def _patch_recursive(
    parent: nn.Module,
    prefix: str,
    config: TradeoffConfig,
    spec: ModelSpec,
    report: PatchReport,
) -> None:
    for child_name, child in list(parent.named_children()):
        full_name = f"{prefix}.{child_name}" if prefix else child_name

        # 1a. RMSNorm fusion
        if config.rmsnorm_kernel and _is_rmsnorm(full_name, child, spec):
            eps = _get_eps(child, spec.rmsnorm_eps_attr)
            _replace_child(parent, child_name, FastRMSNorm(child.weight, eps=eps, use_triton=config.use_triton))
            report.rmsnorm_patched += 1
            continue

        # 1b. LayerNorm fusion
        if config.layernorm_kernel and isinstance(child, nn.LayerNorm) and child.weight is not None:
            _replace_child(
                parent,
                child_name,
                FastLayerNorm(child.weight, child.bias, eps=child.eps, use_triton=config.use_triton),
            )
            report.layernorm_patched += 1
            continue

        # 2a. GeGLU MLP fusion (check before SwiGLU since both have gate/up/down)
        if config.geglu_mode != "eager" and _is_geglu_mlp(child, spec):
            wrapped = FastGeGLUMLP(
                getattr(child, spec.mlp_gate_attr),
                getattr(child, spec.mlp_up_attr),
                getattr(child, spec.mlp_down_attr),
                mode=config.geglu_mode,
                use_triton=config.use_triton,
            )
            _replace_child(parent, child_name, wrapped)
            report.geglu_patched += 1
            _patch_recursive(wrapped, full_name, config, spec, report)
            continue

        # 2b. SwiGLU MLP fusion (still recurse inside to patch LoRA on gate/up/down!)
        if config.swiglu_mode != "eager" and _is_swiglu_mlp(child, spec):
            wrapped = FastSwiGLUMLP(
                getattr(child, spec.mlp_gate_attr),
                getattr(child, spec.mlp_up_attr),
                getattr(child, spec.mlp_down_attr),
                mode=config.swiglu_mode,
                use_triton=config.use_triton,
            )
            _replace_child(parent, child_name, wrapped)
            report.swiglu_patched += 1
            _patch_recursive(wrapped, full_name, config, spec, report)
            continue

        # 3. Target linear quantization + fused LoRA
        is_target = any(full_name.endswith(s) for s in spec.lora_target_suffixes)
        if isinstance(child, nn.Linear) and is_target and not isinstance(child, FusedLoRALinear):
            base_mod: nn.Module = child
            if config.quantization != "none" and child.weight.is_cuda:
                base_mod = _quantize_linear(child, config.quantization)
                report.quantized_linears += 1
            if config.lora_r > 0:
                lora_mod = FusedLoRALinear(
                    base_mod,
                    r=config.lora_r,
                    alpha=config.lora_alpha,
                    dropout=config.lora_dropout,
                    fused=config.fused_lora,
                )
                _replace_child(parent, child_name, lora_mod)
                report.lora_patched += 1
            elif base_mod is not child:
                _replace_child(parent, child_name, base_mod)
            continue

        # 4. Recurse into remaining submodules
        if not isinstance(child, FusedLoRALinear):
            _patch_recursive(child, full_name, config, spec, report)


def patch_model(
    model: nn.Module,
    config: TradeoffConfig,
    spec: ModelSpec | None = None,
) -> tuple[nn.Module, PatchReport]:
    """Patch any PyTorch decoder-only LLM with fused Triton kernels, LoRA, and checkpointing."""
    config.validate()
    spec = spec or ModelSpec()
    report = PatchReport(profile_name=config.name)

    # Disable HF KV-cache during training so gradient checkpointing never appends K/V twice
    if hasattr(model, "config") and getattr(model.config, "use_cache", False):
        model.config.use_cache = False
        report.notes.append("Disabled model.config.use_cache for training.")

    _patch_recursive(model, "", config, spec, report)

    # Freeze non-LoRA parameters when training with LoRA adapters
    if config.lora_r > 0 and report.lora_patched > 0:
        for name, param in model.named_parameters():
            param.requires_grad_("lora_A" in name or "lora_B" in name)

    # Apply smart or full activation checkpointing across decoder layers
    if config.gradient_checkpointing != "none":
        layers = _find_layers_list(model, spec)
        if layers is not None:
            for idx, layer in enumerate(layers):
                if isinstance(layer, CheckpointedBlock):
                    continue
                should_wrap = (
                    config.gradient_checkpointing == "full"
                    or (idx % config.checkpoint_every_n == 0)
                )
                if should_wrap:
                    layers[idx] = CheckpointedBlock(layer)
                    report.checkpointed_layers += 1
        else:
            report.notes.append("No decoder ModuleList found for automatic gradient checkpointing.")

    report.total_params = sum(p.numel() for p in model.parameters())
    report.trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if config.use_torch_compile and hasattr(torch, "compile"):
        model = torch.compile(model)
        report.notes.append("Wrapped model with torch.compile().")

    return model, report


def merge_lora_weights(model: nn.Module) -> int:
    """Merge all standard ``FusedLoRALinear`` layers into plain ``nn.Linear`` modules."""
    merged = 0

    def _walk(parent: nn.Module) -> None:
        nonlocal merged
        for name, child in list(parent.named_children()):
            if isinstance(child, FusedLoRALinear) and child._is_standard_linear:
                setattr(parent, name, child.merge_to_linear())
                merged += 1
            else:
                _walk(child)

    _walk(model)
    return merged


def get_lm_head_weight(model: nn.Module, spec: ModelSpec | None = None) -> torch.Tensor | None:
    """Return the LM head weight matrix if accessible via ``spec.lm_head_attr``."""
    attr = (spec.lm_head_attr if spec else "lm_head") or ""
    if not attr:
        return None
    obj: Any = model
    for part in attr.split("."):
        if not hasattr(obj, part):
            return None
        obj = getattr(obj, part)
    if isinstance(obj, nn.Linear):
        return obj.weight
    if hasattr(obj, "weight") and isinstance(obj.weight, torch.Tensor):
        return obj.weight
    return None
