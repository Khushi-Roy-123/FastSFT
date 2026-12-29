# API Reference

## Configuration & Memory

### `TradeoffConfig`
Frozen dataclass holding every kernel and memory knob (`use_triton`, `rmsnorm_kernel`, `swiglu_mode`, `rope_kernel`, `rope_inplace`, `ce_mode`, `ce_chunk_size`, `ce_recompute_logits`, `fused_lora`, `gradient_checkpointing`, `checkpoint_every_n`, `use_torch_compile`, `quantization`, `optimizer`, `mixed_precision`, `lora_r`, `lora_alpha`, `lora_dropout`, `pack_sequences`).

- `validate() -> None`: Validates enum values and numeric bounds.
- `with_overrides(**kwargs) -> TradeoffConfig`: Returns a validated copy.
- `to_dict() -> dict`: Serializes configuration to JSON-friendly dictionary.

### `get_profile(name: str, **overrides) -> TradeoffConfig`
Looks up `"max_speed"`, `"balanced"`, `"low_vram"`, or `"extreme_vram"` and applies optional overrides.

### `estimate_memory(...) -> MemoryEstimate`
Computes `weights_gb`, `gradients_gb`, `optimizer_gb`, `activations_gb`, `logits_gb`, `eager_logits_gb`, `logits_saved_gb`, and `peak_total_gb`.

### `recommend_profile(..., vram_budget_gb: float) -> TradeoffConfig`
Returns the fastest preset whose estimated peak fits within 90% of `vram_budget_gb`.

---

## Low-Level Kernels (`fastsft.kernels`)

- `fast_rmsnorm(x, weight, eps=1e-6, use_triton=True) -> Tensor`
- `fast_add_rmsnorm(x, residual, weight, eps=1e-6, use_triton=True) -> tuple[Tensor, Tensor]`
  - Returns `(y, z)` where `z = x + residual` and `y = RMSNorm(z, weight, eps)`.
- `fast_layernorm(x, weight, bias=None, eps=1e-5, use_triton=True) -> Tensor`
- `fast_swiglu(gate, up, mode="fused_recompute", use_triton=True) -> Tensor`
  - `mode`: `"fused_recompute" | "fused_cache" | "eager"`
- `fast_geglu(gate, up, mode="fused_recompute", use_triton=True) -> Tensor`
  - `mode`: `"fused_recompute" | "fused_cache" | "eager"`
- `fast_rope(q, k, cos, sin, inplace=False, use_triton=True) -> tuple[Tensor, Tensor]`
  - Expects `q, k` of shape `(B, H, S, D)`. Supports GQA (`H_k != H_q`).
- `fast_flash_varlen_attn(q, k, v, cu_seqlens, max_seqlen=None, causal=True, sm_scale=None, use_triton=True) -> Tensor`
  - Packed layout `(total_tokens, H, D)`. Supports GQA and exact per-document causal masking with zero atomics.
- `doc_ids_to_cu_seqlens(doc_ids) -> tuple[Tensor, int]`
  - Converts padded `doc_ids` (`-1` = pad) into `(cu_seqlens, max_seqlen)`.
- `fast_cross_entropy(logits, targets, ignore_index=-100, softcap=0.0, label_smoothing=0.0, inplace=False, use_triton=True) -> Tensor`
  - Set `inplace=True` to overwrite `logits` with `dlogits` directly in backward (2x less VRAM vs out-of-place and Unsloth).
- `fast_linear_cross_entropy(hidden, weight, targets, ignore_index=-100, chunk_size=1024, softcap=0.0, label_smoothing=0.0, recompute_logits=True, use_triton=True) -> Tensor`
- `FusedLoRALinear(base_layer, r=16, alpha=32, dropout=0.0, fused=True)`
  - `.merge_to_linear() -> nn.Linear`

---

## Model Patching (`fastsft.models`)

- `ModelSpec(...)`: Describes custom module attribute names, `hidden_forward`, `logit_softcap`, and `ignore_index`.
- `patch_model(model, config, spec=None) -> tuple[nn.Module, PatchReport]`
- `merge_lora_weights(model) -> int`
- `get_lm_head_weight(model, spec=None) -> Tensor | None`

---

## Data & Training (`fastsft.data`, `fastsft.trainer`)

- `build_packed_causal_mask(doc_ids, dtype=None) -> Tensor`
- `CompletionOnlyCollator(pad_token_id, ignore_index=-100, pad_to_multiple_of=8)`
- `SequencePacker(max_seq_len, pad_token_id, ignore_index=-100)`
  - `.pack(examples) -> list[dict[str, list[int]]]` (emits `input_ids`, `labels`, `doc_ids`, and reset `position_ids`)
  - `.packing_efficiency(raw_examples, packed_examples, max_seq_len) -> float`
- `TrainConfig(max_steps, grad_accum_steps, learning_rate, min_lr_ratio, warmup_steps, weight_decay, max_grad_norm, log_every, output_dir, save_adapter_only, seed)`
- `SFTTrainer(model, tradeoff, train_cfg, spec=None, patch=True, optimizer=None, distributed=None)`
  - `.train(dataloader) -> TrainResult`
  - `.save_checkpoint(path) -> Path`

---

## Distributed Training (`fastsft.distributed`)

- `DistributedConfig(strategy="none"|"ddp"|"fsdp", backend=None, sharding_strategy="full_shard"|"shard_grad_op"|"no_shard", mixed_precision="bf16", find_unused_parameters=False, gradient_as_bucket_view=True, cpu_offload=False)`
- `init_distributed(backend=None) -> tuple[int, int, int]`
- `cleanup_distributed() -> None`
- `is_main_process() -> bool`
- `make_distributed_sampler(dataset, shuffle=True, seed=42, drop_last=False) -> DistributedSampler | None`
- `wrap_model_distributed(model, dist_cfg, spec=None) -> nn.Module`
- `no_sync_context(model, should_sync: bool)`
