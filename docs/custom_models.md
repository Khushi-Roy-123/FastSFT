# Integrating Custom Language Models

`fastsft` works with **both** custom from-scratch PyTorch `nn.Module` architectures and Hugging Face `PreTrainedModel` classes.

## Path 1: Custom PyTorch Decoder LM (Recommended)

Implement `forward_hidden(input_ids, attention_mask)` returning final hidden states `(B, S, D)` and expose `self.lm_head` (`nn.Linear`). That unlocks chunked Linear+Cross-Entropy automatically:

```python
import torch
from fastsft import SFTTrainer, TrainConfig, get_profile, ModelSpec
from examples.custom_llama import CustomDecoderLM, CustomLMConfig

# 1. Build ANY custom PyTorch model
mcfg = CustomLMConfig(
    vocab_size=32000,
    hidden_size=1024,
    intermediate_size=2816,
    num_layers=8,
    num_heads=16,
    num_kv_heads=4,
    use_fast_rope=True,
    rope_inplace=True,
)
model = CustomDecoderLM(mcfg).cuda().to(torch.bfloat16)

# 2. Pick your speed vs VRAM tradeoff
trade = get_profile("balanced", ce_chunk_size=512, lora_r=16, lora_alpha=32)

# 3. Describe only what differs from standard naming (optional)
spec = ModelSpec(
    layers_attr="layers",
    lm_head_attr="lm_head",
    lora_target_suffixes=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
)

# 4. Train with automatic Triton patching + completion-only loss
trainer = SFTTrainer(
    model,
    tradeoff=trade,
    train_cfg=TrainConfig(max_steps=200, learning_rate=2e-4, output_dir="runs/custom_exp"),
    spec=spec,
)
print(trainer.patch_report.summary())
result = trainer.train(dataloader)
print(result.summary())
```

## Path 2: Non-Standard Naming via `ModelSpec`

If your custom architecture uses different attribute names (e.g., `blocks`, `w_gate`, `w_up`, `w_down`, `proj_out`, or a separate backbone call):

```python
from fastsft import ModelSpec, patch_model, get_profile

spec = ModelSpec(
    rmsnorm_names=("ln1", "ln2", "ln_f"),
    rmsnorm_eps_attr="epsilon",
    mlp_gate_attr="w_gate",
    mlp_up_attr="w_up",
    mlp_down_attr="w_down",
    lora_target_suffixes=("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"),
    layers_attr="transformer.blocks",
    lm_head_attr="proj_out",
    hidden_forward=lambda m, ids, mask: m.backbone(ids, mask),
    logit_softcap=30.0,  # optional Gemma-style softcapping
)

model, report = patch_model(model, get_profile("balanced"), spec=spec)
```

## Path 3: Hugging Face Models

Standard HF models (`LlamaForCausalLM`, `Qwen2ForCausalLM`, `MistralForCausalLM`, `Gemma2ForCausalLM`) match the default `ModelSpec` heuristics (`model.layers`, `lm_head`, `q_proj..down_proj`, `*RMSNorm`). Pass `hidden_forward` to avoid materializing logits:

```python
spec = ModelSpec(
    layers_attr="model.layers",
    lm_head_attr="lm_head",
    hidden_forward=lambda m, ids, mask: m.model(input_ids=ids, attention_mask=mask).last_hidden_state,
)
```

## Packing & Completion-Only Masking

```python
from fastsft import CompletionOnlyCollator, SequencePacker

raw_examples = [
    {"input_ids": [10, 11, 12, 20, 21, 2], "labels": [-100, -100, -100, 20, 21, 2]},
    {"input_ids": [30, 31, 40, 41, 2],     "labels": [-100, -100, 40, 41, 2]},
]

packer = SequencePacker(max_seq_len=2048, pad_token_id=2)
packed = packer.pack(raw_examples)
print("Packing efficiency:", SequencePacker.packing_efficiency(raw_examples, packed, 2048))

collator = CompletionOnlyCollator(pad_token_id=2, pad_to_multiple_of=8)
batch = collator(packed[:4])
```

Note that `CompletionOnlyCollator` masks padding by **sequence length** rather than token ID, so it remains safe even when `pad_token_id == eos_token_id`.

## Merging LoRA Adapters for Inference

```python
from fastsft.models import merge_lora_weights

num_merged = merge_lora_weights(model)
print(f"Merged {num_merged} LoRA layers into standard nn.Linear.")
```
