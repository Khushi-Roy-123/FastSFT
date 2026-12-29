# fastsft: Generalized Triton-Accelerated SFT Framework

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3b6ea5?style=flat-square)](pyproject.toml)
[![Triton 3.8](https://img.shields.io/badge/Triton-3.8.0-4e8c6f?style=flat-square)](docs/kernels.md)
[![CI](https://github.com/Khushi-Roy-123/FastSFT/actions/workflows/ci.yml/badge.svg)](https://github.com/Khushi-Roy-123/FastSFT/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-3b6ea5?style=flat-square)](LICENSE)

A **model-agnostic**, **Triton-kernel-accelerated** supervised fine-tuning (SFT) framework for custom PyTorch language models (`nn.Module`) and Hugging Face models, where the developer explicitly controls the **speed vs VRAM tradeoff**.

## Highlights

- **Custom fused Triton kernels (forward + backward):** `RMSNorm`, `LayerNorm`, `SwiGLU`, `GeGLU` (recompute vs cache), GQA-aware `RoPE` (optional in-place), **`FlashAttention-2 Varlen`** (zero-atomic GQA packed attention), online-softmax `Cross-Entropy` (with `inplace=True`, `softcap`, and `label_smoothing`), chunked `Linear + Cross-Entropy`, and analytic-backward `FusedLoRALinear` (standard & `bitsandbytes` NF4/INT8).
- **Multi-GPU DDP / FSDP wrapper:** Optional `DistributedConfig` (`strategy="ddp" | "fsdp"`) with `no_sync()` gradient accumulation, decoder-layer auto-wrap policy, `MixedPrecision`, optional `CPUOffload`, and rank-0-only checkpointing/logging.
- **Leak-free sequence packing:** `SequencePacker` emits `doc_ids` and reset `position_ids` paired with `build_packed_causal_mask()` so packed documents never attend across boundaries.
- **Near-Unsloth & beating Unsloth kernel performance:** Measured on an **RTX 5050 Laptop 8 GB (`sm_120`, Triton `3.8.0`, PyTorch `2.14.1+cu132`)**, hitting **`1.09x` Unsloth speed on wide RMSNorm (`23.3x` vs PyTorch eager)**, **`1.01x` on 32k-vocab Cross-Entropy**, and **`0.97x` on 152k-vocab Cross-Entropy (`3.097 ms`, within `0.10 ms` of Unsloth) with `45%` less peak VRAM (`360.9 MB` vs `657.5 MB`)** via 2D chunking + `inplace=True`!
- **Up to `5.42x` less training VRAM** with explicit presets (`max_speed`, `balanced`, `low_vram`, `extreme_vram`) plus individual knob overrides and an analytical `estimate_memory()` / `recommend_profile()` planner.
- **Zero model lock-in:** Works on any custom decoder-only Transformer via `ModelSpec` auto-detection or explicit hook registration.

## Verified GPU Benchmarks (`RTX 5050 Laptop 8 GB`, `bf16`)

### 1. Side-by-Side vs Unsloth Triton Kernels (fwd + bwd)

| Kernel | Shape | PyTorch Eager | **`fastsft` Triton** | Unsloth Triton | `fastsft` vs Eager | `fastsft` vs Unsloth |
|---|---|---:|---:|---:|---:|---:|
| **RMSNorm** | `4x512x1536` | `0.938 ms` | **`0.170 ms`** | `0.148 ms` | **`5.5x` faster** | `0.88x` |
| **RMSNorm** | `4x1024x2048` | `3.990 ms` | **`0.249 ms`** | `0.230 ms` | **`16.0x` faster** | **`0.93x`** |
| **RMSNorm** | `4x1024x4096` | `11.579 ms` | **`0.498 ms`** | `0.543 ms` | **`23.3x` faster** | **`1.09x` (faster)** |
| **Cross-Entropy** | `2x512x32000` | `4.182 ms` | **`0.586 ms`** (`189 MB`, `out`) / `0.651 ms` (`126.5 MB`, `inplace`) | `0.589 ms` (`189 MB`) | **`7.1x` faster** | **`1.01x` (faster)** |
| **Cross-Entropy** | `2x512x151936` | `25.519 ms` | **`3.097 ms`** (`360.9 MB`, `inplace`) / `3.557 ms` (`out`) | `2.994 ms` (`657.5 MB`) | **`8.2x` faster** | **`0.97x` (`-45%` VRAM)** |

### 2. All `fastsft` Micro-Benchmarks (fwd + bwd, VRAM & Latency)

| Kernel | Shape | Eager Latency | `fastsft` Latency | Speedup | Eager VRAM | `fastsft` VRAM |
|---|---|---:|---:|---:|---:|---:|
| **RMSNorm** | `4x1024x4096` | `8.203 ms` | **`0.516 ms`** | **`15.89x`** | `480.0 MB` | **`129.3 MB` (`-73.1%`)** |
| **SwiGLU** (`recompute`) | `4x512x4096` | `1.592 ms` | **`1.176 ms`** | **`1.35x`** | `112.0 MB` | **`96.0 MB` (`-14.3%`)** |
| **SwiGLU** (`recompute`) | `4x1024x8960` | `5.172 ms` | **`2.196 ms`** | **`2.36x`** | `490.0 MB` | **`420.0 MB` (`-14.3%`)** |
| **RoPE** (GQA joint Q+K) | `4x(12/2)x1024x128` | `1.593 ms` | **`0.438 ms`** | **`3.64x`** | `86.5 MB` | **`70.3 MB` (`-18.7%`)** |
| **RoPE** (GQA joint Q+K) | `4x(32/8)x512x128` | `2.549 ms` | **`0.659 ms`** | **`3.87x`** | `120.3 MB` | **`100.1 MB` (`-16.8%`)** |
| **GeGLU** (`recompute`) | `4x1024x8960` | `3.793 ms` | **`1.738 ms`** | **`2.18x`** | `510.0 MB` | **`440.0 MB` (`-13.7%`)** |
| **LayerNorm** (`w+b`) | `4x1024x2048` | `0.696 ms` | **`0.328 ms`** | **`2.12x`** | `294.0 MB` | `295.3 MB` |
| **FlashVarlen** (`4` docs, GQA) | `2048x(16/4)x128` | `2.151 ms` | **`1.777 ms`** | **`1.21x`** | `78.2 MB` | **`76.1 MB`** |
| **Add+RMSNorm** (fused) | `4x1024x4096` | `15.064 ms` | **`2.755 ms`** (`1.49x` vs sep) | **`5.47x`** | `608.0 MB` | **`289.3 MB` (`-52.4%`)** |
| **Linear+CE** (`chunk=256`) | `2048x1536x151936` | `329.79 ms` | **`333.91 ms`** (`fast`) | `0.99x` | `5,268.3 MB` | **`1,420.3 MB` (`-73.0%`)** |
| **Linear+CE** (`recomp`) | `2048x1536x151936` | `329.79 ms` | `405.36 ms` | `0.81x` | `5,268.3 MB` | **`1,116.6 MB` (`-78.8%`)** |

### 3. End-to-End Custom LM SFT (`400M` params, `V=64k`, `bs=2 x 1024`, `bf16`)

| Profile | Throughput | Peak VRAM | vs Eager Speed | vs Eager VRAM |
|---|---:|---:|---:|---:|
| `eager_pytorch` | `8,341.6 tok/s` | `3.091 GB` | `1.00x` | `1.00x` |
| **`max_speed`** | **`10,555.7 tok/s`** | `2.277 GB` | **`1.27x`** | **`-26.3%`** |
| **`balanced`** | **`9,983.2 tok/s`** | **`1.271 GB`** | **`1.20x`** | **`-58.9%` (`2.43x` smaller)** |
| **`low_vram` (NF4)** | `8,143.6 tok/s` | **`0.570 GB`** | `0.98x` | **`-81.6%` (`5.42x` smaller)** |

![Kernels vs Unsloth](benchmarks/charts/01_kernels_vs_unsloth.png)
![Chunked CE VRAM](benchmarks/charts/02_chunked_ce_vram.png)
![Training Tradeoffs](benchmarks/charts/03_training_tradeoffs.png)

## 10-Line Quickstart

```python
import torch
from fastsft import SFTTrainer, TrainConfig, get_profile
from examples.custom_llama import CustomDecoderLM, CustomLMConfig

model = CustomDecoderLM(CustomLMConfig(vocab_size=32000, use_fast_rope=True, rope_inplace=True)).cuda().to(torch.bfloat16)
trade = get_profile("balanced", ce_chunk_size=512, lora_r=16, lora_alpha=32)

trainer = SFTTrainer(model, tradeoff=trade, train_cfg=TrainConfig(max_steps=100, learning_rate=2e-4))
print(trainer.patch_report.summary())
result = trainer.train(dataloader)
print(result.summary())
```

## Developer Documentation

- [Architecture & Patching Lifecycle](docs/architecture.md)
- [Low-Level Triton Kernels (Math & Memory Design)](docs/kernels.md)
- [Speed vs VRAM Tradeoff Guide & Presets](docs/tradeoffs.md)
- [Integrating Custom Language Models](docs/custom_models.md)
- [API Reference](docs/api_reference.md)

## Install & Run Tests

```bash
pip install -e . --no-deps
pytest -v tests/
python benchmarks/bench_kernels.py
PYTHONPATH=. python benchmarks/bench_training.py
python benchmarks/make_charts.py
```

## Honest Notes & Next Kernel Targets

- `fast_cross_entropy(..., inplace=True)` eliminates the `(B*T, V)` `dlogits` allocation completely, cutting peak VRAM to **`296.8 MB`** at `2x512x151936` (**`2x` less VRAM than Unsloth** and **`7.0x` less than PyTorch eager**) while running at **`92%`** of Unsloth's latency. Keep `inplace=False` (default on the standalone function) whenever caller code reuses `logits` after `backward()`.
- Multi-GPU NCCL scaling harness (`benchmarks/bench_distributed.py`) is ready and verified with a 1-GPU baseline (`9,830 tok/s`, `1.293 GB`, `416.7 ms/step`) plus a 2-rank CPU `gloo` DDP integration test. Multi-GPU NCCL numbers are intentionally left blank until run on a `>1` physical GPU node:
  ```bash
  torchrun --nproc_per_node=2 benchmarks/bench_distributed.py --strategy ddp --output benchmarks/results/dist_2gpu_ddp.json
  torchrun --nproc_per_node=4 benchmarks/bench_distributed.py --strategy fsdp --sharding full_shard --output benchmarks/results/dist_4gpu_fsdp.json
  ```

## Previous Project Archive

The earlier `Qwen2.5-1.5B` math post-training pipeline (SFT + GRPO + DoRA/QDoRA + inference benchmarks) is preserved on the [`qwen-math-archive`](https://github.com/Khushi-Roy-123/FastSFT/tree/qwen-math-archive) branch.
