# Qwen2.5-1.5B Math Post-Training, RLVR & Inference Systems

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3b6ea5?style=flat-square)](pyproject.toml)
[![GPU RTX 5050 8GB](https://img.shields.io/badge/GPU-RTX%205050%208%20GB-4e8c6f?style=flat-square)](#hardware-and-vram-benchmarks)
[![MATH-500 44.2%](https://img.shields.io/badge/MATH--500-44.2%25%20(2.17x%20Base)-3b6ea5?style=flat-square)](#math-500-n--500-zero-overlap-with-train_50k)
[![GSM8K 66.3%](https://img.shields.io/badge/GSM8K-66.3%25%20(3.04x%20Base)-4e8c6f?style=flat-square)](#additional-evaluations)
[![Tests 29 passed](https://img.shields.io/badge/pytest-29%20passed-4e8c6f?style=flat-square)](tests/)

End-to-end **post-training (QLoRA SFT + GRPO RLVR + DoRA/QDoRA)** and **quantized inference benchmarking** for `Qwen/Qwen2.5-1.5B` (base), executed entirely on a single **NVIDIA GeForce RTX 5050 Laptop GPU (8 GB VRAM, 35 W)** using `project-numina/NuminaMath-CoT`.

---

## Table of Contents

- [Key Results](#key-results)
- [Pipeline Architecture](#pipeline-architecture)
- [Mathematical Formulation](#mathematical-formulation)
- [Verified Benchmark Results](#verified-benchmark-results)
- [Inference & Quantization Benchmarks](#inference--quantization-benchmarks)
- [Visual Benchmarks](#visual-benchmarks)
- [Project Layout](#project-layout)
- [Dataset Audit & Leakage Control](#dataset-audit--leakage-control)
- [Quickstart & Reproducibility](#quickstart--reproducibility)
- [Key Findings & Future Work](#key-findings--future-work)

---

## Key Results

| Metric | Base (`Qwen2.5-1.5B`) | Best Post-Trained (`GRPO-200`) | Relative Gain |
|---|---:|---:|---:|
| **`MATH-500` (Normalized)** | `20.4%` (102/500) | **`44.2%`** (221/500, `bf16` merged) | **`+23.8 pp` (`2.17x`)** |
| **`MATH-500` (Strict)** | `19.8%` (99/500) | **`42.2%`** (211/500, `bf16` merged) | **`+22.4 pp` (`2.13x`)** |
| **`GSM8K test` (Normalized)** | `21.8%` (288/1319) | **`66.3%`** (875/1319, `nf4+LoRA`*) | **`+44.5 pp` (`3.04x`)** |
| **`GSM8K` `\boxed{}` Format Rate** | `36.2%` | **`98.3%`** (`nf4+LoRA`) | **`+62.1 pp`** |
| **LoRA Merge Speedup (`bs=1`)** | `25.1 tok/s` (`nf4+LoRA`) | **`61.5 tok/s`** (`nf4` merged) | **`2.45x` faster** |
| **Peak Throughput (`bs=48`)** | `1,043.5 tok/s` (`nf4+LoRA`) | **`1,639.8 tok/s`** (`bf16` merged) | **`1.57x` faster** |

*\*`GSM8K` `bf16` merged scored `65.1%` norm (`49.1%` strict, `98.1%` `\boxed{}`); `bf16` merged and `nf4+LoRA` are statistically tied on `GSM8K` norm (`p = 0.372`).*

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["NuminaMath-CoT\n(859k raw train)"] --> B["Audit, Clean & Dedup\n(782k train / 2k val / 100 test)"]
    B -->|"train_50k subset"| C["QLoRA SFT (Unsloth)\nNF4, r=16, 1.0 ep (3,099 steps)"]
    B -->|"2k unseen prompts\n(rl/prepare_data.py)"| D["GRPO R1 (beta=0.0)\nckpt-200, boxed reward"]
    C --> D
    B -->|"2k new unseen prompts"| E["GRPO R2 (beta=0.0)\nckpt-150 (policy drift)"]
    D --> E
    C -.->|"smoke / ablation"| X["DoRA / QDoRA\n(scripts/train_dora.py)"]
    C -->|"nf4+LoRA"| G["MATH-500 & GSM8K\n(Wilson CI + McNemar)"]
    D -->|"nf4+LoRA"| G
    E -->|"nf4+LoRA"| G
    D -->|"ckpt-200"| F["bf16 Merge\n(safetensors check)"]
    F -->|"bf16 / nf4 merged"| G
    F -->|"bf16 / nf4 / int8 merged"| H["Inference Runtime Bench\n(CUDA events)"]
    D -->|"nf4+LoRA"| H
```

> **Architecture Notes & Known Caveats:**
> - **SFT subset vs full pool:** `train50k_1ep_r16` trained 1.0 epoch on `train_50k.parquet` (50k stratified subset), not all 782k rows; `rl/prepare_data.py` draws disjoint 2k-prompt RL sets from the remaining `train.parquet` pool.
> - **KL-free GRPO (`beta = 0.0` in both R1 and R2):** Loading `PeftModel` directly on top of the 4-bit raw base model makes `disable_adapter()` revert to the *raw base* model instead of the SFT policy. Setting `beta = 0.0` avoided pulling back to raw base, but left Round 2 without a KL anchor (causing `L2: -10` drift). A proper fix is merging SFT into a separate reference checkpoint and setting `beta > 0`.
> - **Train vs merge precision:** SFT and GRPO adapters were trained on 4-bit `NF4` base weights (`load_in_4bit=True`), while `inference/merge_adapter.py` merges `GRPO-200` (`checkpoint-200`) into `bf16` weights.

---

## Mathematical Formulation

### 1. Low-Rank Adaptation (QLoRA / DoRA)

For a frozen linear projection $W_0 \in \mathbb{R}^{d \times k}$ (quantized to 4-bit NormalFloat `NF4` in QLoRA), the adapted weight matrix updates via a rank-$r$ factorization ($r = 16$, $\alpha = 32$):

$$
W = \text{dequant}_{\text{NF4}}(W_0) + \frac{\alpha}{r}\, B A, \qquad A \in \mathbb{R}^{r \times k},\; B \in \mathbb{R}^{d \times r}
$$

In the controlled `DoRA` / `QDoRA` ablation (`scripts/train_dora.py`), the weight update is decomposed into trainable magnitude vector $m \in \mathbb{R}^{d}$ and column-normalized direction:

$$
W' = m \odot \frac{W_0 + \Delta W}{\|W_0 + \Delta W\|_c}
$$

Only **18.46M / 1.56B (1.18%)** parameters are trained in QLoRA (`19.11M`, 1.22% in DoRA/QDoRA).

### 2. Completion-Only Masked SFT Objective

Given a prompt $\mathbf{x}$ and gold solution $\mathbf{y} = (y_1, \dots, y_T)$ ending explicitly with `<|endoftext|>`, prompt tokens are masked with `-100` so gradients flow solely through the solution tokens (over-length rows $> 1536$ tokens are dropped rather than truncated):

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log \pi_\theta\!\left(y_t \mid \mathbf{x}, y_{<t}\right)
$$

### 3. Group Relative Policy Optimization (GRPO / RLVR)

For each unseen math prompt $q$, a group of $G = 4$ rollouts $\{o_1, \dots, o_G\}$ is sampled from $\pi_{\theta_{\text{old}}}(\cdot \mid q)$ (`temperature=0.8`, `top_p=0.95`). Each rollout receives a deterministic, SymPy-verified scalar reward:

$$
r_i = w_c \cdot r_{\text{correct}}(o_i, a^*) + w_f \cdot r_{\text{format}}(o_i), \qquad w_c = 1.0,\; w_f = 0.15
$$

where $r_{\text{format}} = \mathbb{1}[\text{valid } \backslash\text{boxed}\{\cdot\}]$ and $r_{\text{correct}} = \mathbb{1}[\text{extract}(o_i) \equiv_{\text{SymPy}} a^*]$. Group-normalized advantages eliminate the need for a separate critic network:

$$
\hat{A}_{i,t} = \frac{r_i - \mu_{\mathbf{r}}}{\sigma_{\mathbf{r}} + \epsilon}, \qquad \mu_{\mathbf{r}} = \frac{1}{G}\sum_{j=1}^{G} r_j
$$

Training uses token-normalized **DAPO** clipped policy optimization (`loss_type: dapo`, `mask_truncated_completions: true`) with KL weight $\beta$:

$$
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q,\{o_i\}}\!\left[\frac{1}{\sum_i |o_i|} \sum_{i=1}^{G} \sum_{t=1}^{|o_i|} \min\!\left(\rho_{i,t}\hat{A}_{i,t},\; \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\hat{A}_{i,t}\right) - \beta\, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})\right]
$$

where $\rho_{i,t} = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$.

> **Why $\beta = 0.0$ in Round 1 & 2:** With PEFT, `disable_adapter()` reverts to the *raw base model* rather than the SFT policy. Setting $\beta = 0.0$ prevented pulling back to raw base, which succeeded in Round 1 (200 steps) but produced classic **KL-free policy drift** in Round 2 (`L2: -10` problems while `L1` rose to `83.7%`).

### 4. Statistical Evaluation & Inference Metrics

Every accuracy claim is paired with a **95% Wilson score confidence interval** (`mathllm/stats.py`):

$$
\text{CI}_{95} = \frac{\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}, \qquad z = 1.95996
$$

Model-to-model comparisons on identical problems use the **exact two-sided McNemar test** on discordant pairs $(b, c)$ (`b = new_only`, `c = ref_only`):

$$
p = \min\!\left(1,\; 2 \sum_{k=0}^{\min(b, c)} \binom{b+c}{k} 2^{-(b+c)}\right), \qquad \Delta = \frac{b - c}{n}
$$

Runtime profiling separates **prefill (compute-bound)** latency ($\text{TTFT}$), **decode (memory-bandwidth-bound at small batch)** latency ($\text{TPOT} = \frac{t_{\text{decode}}}{N_{\text{gen}}}$), and KV-cache reuse, which reduces per-step attention work from $\mathcal{O}((L + t)^2)$ to $\mathcal{O}(L + t)$.

---

## Verified Benchmark Results

All external evaluations use greedy decoding (`do_sample=False`, `max_new_tokens=1024`) and dual grading (`strict` exact match + `normalized` LaTeX/SymPy equivalence with a `2s` `SIGALRM` timeout guard).

### `MATH-500` (`n = 500`, zero overlap with `train_50k`)

| Model | Precision | Strict Acc | Norm Acc | `\boxed{}` Rate | EOS Stop | Cutoffs | Mean Tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| Base (`Qwen2.5-1.5B`) | `nf4` | 19.8% (99) | 20.4% (102) | 50.6% | 79.4% | 103 | 503.3 |
| `pilot_8gb_1k_v2` (0.32 ep QLoRA) | `nf4+LoRA` | 36.8% (184) | 38.4% (192) | 90.4% | 90.8% | 46 | 398.4 |
| `train50k_1ep_r16` (1.0 ep QLoRA) | `nf4+LoRA` | 37.0% (185) | 38.6% (193) | 92.6% | 93.0% | 35 | **394.0** |
| **`GRPO-200` (`bf16` merged)** | **`bf16`** | **42.2% (211)** | **44.2% (221)** | **93.2%** | **93.8%** | **31** | 419.9 |
| `GRPO-200` (`nf4+LoRA`) | `nf4+LoRA` | 40.8% (204) | 42.0% (210) | 90.2% | 90.6% | 47 | 406.7 |
| `GRPO-200` (`nf4` merged) | `nf4` | 38.8% (194) | 40.2% (201) | 90.4% | 90.4% | 48 | 413.3 |
| `GRPO R2-150` (`beta=0.0`) | `nf4+LoRA` | 38.4% (192) | 40.0% (200) | 90.0% | 90.2% | 49 | 413.9 |

- `GRPO-200 (bf16 merged)` 95% Wilson CI: **`[39.91%, 48.58%]`** (norm) / **`[37.95%, 46.57%]`** (strict).

### `MATH-500` Per-Level Breakdown (Normalized Accuracy)

| Level | `n` | Base | `QLoRA 1k` | `QLoRA 1ep` | `GRPO-200` (`nf4+LoRA`) | `GRPO R2-150` | `Δ (R1 - 1ep)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L1` (easiest) | 43 | 39.5% (17) | 79.1% (34) | 69.8% (30) | 76.7% (33) | **83.7% (36)** | +7.0 pp |
| `L2` | 90 | 32.2% (29) | 64.4% (58) | 62.2% (56) | **65.6% (59)** | 54.4% (49) | +3.3 pp |
| `L3` | 105 | 25.7% (27) | 45.7% (48) | 44.8% (47) | 50.5% (53) | **52.4% (55)** | +5.7 pp |
| `L4` | 128 | 14.1% (18) | 28.9% (37) | **32.0% (41)** | 30.5% (39) | 28.9% (37) | -1.6 pp |
| **`L5` (hardest)** | 134 | 8.2% (11) | 11.2% (15) | 14.2% (19) | **19.4% (26)** | 17.2% (23) | **+5.2 pp** |

### Additional Evaluations

| Benchmark | Model | `n` (boxed) | Strict Acc | Norm Acc | `\boxed{}` | EOS Stop |
|---|---|---:|---:|---:|---:|---:|
| `GSM8K test` | Base (`Qwen2.5-1.5B`) | 1,319 | 21.8% (288) | 21.8% (288) | 36.2% | 92.7% |
| `GSM8K test` | `pilot_8gb_1k_v2` (0.32 ep QLoRA) | 1,319 | 46.6% (615) | 66.0% (871) | 96.6% | **99.4%** |
| **`GSM8K test`** | **`GRPO-200` (`nf4+LoRA`)** | **1,319** | 48.9% (645) | **66.3% (875)** | **98.3%** | 99.3% |
| **`GSM8K test`** | **`GRPO-200` (`bf16` merged)** | **1,319** | **49.1% (647)** | 65.1% (859) | 98.1% | **99.4%** |
| `val.jsonl` (in-dist) | `pilot_8gb_1k_v2` (vs Base `14.6% / 17.3%`) | 1,913 | 27.6% (528) | 32.3% (618) | 86.9% | 89.4% |
| `test.jsonl` (official) | `pilot_8gb_1k_v2` (vs Base `8.1%`) | 99 | 30.3% (30) | - | 90.9% | 90.9% |

<details>
<summary><b>Paired Exact McNemar Significance Tests &amp; Round 2 Drift Diagnosis</b></summary>

- **`MATH-500`: `GRPO-200 (nf4+LoRA)` vs `train50k_1ep_r16`:**
  - Strict: `40` vs `21` (`both=164, neither=275`) -> **`+3.80 pp`**, 95% CI `[+0.76, +6.84]`, **`p = 0.0204`**
  - Normalized: `39` vs `22` (`both=171, neither=268`) -> **`+3.40 pp`**, 95% CI `[+0.35, +6.45]`, **`p = 0.0396`**
  - Accuracy conditioned on `\boxed{}` rose from **`41.7%` to `46.6%` (`+4.9 pp`)**.
  - `451 / 453` (`99.6%`) of EOS-stopped responses emitted `\boxed{}`.
- **`MATH-500`: `GRPO-200 (bf16 merged)` vs `nf4 merged`:**
  - Normalized: `61` vs `41` -> **`+4.00 pp`**, 95% CI `[+0.06, +7.94]`, `p = 0.059`, cutoffs dropped `48 -> 31`.
- **`MATH-500`: `GRPO-200 (bf16 merged)` vs `nf4+LoRA`:**
  - Strict: `55` vs `48` -> `+1.40 pp`, 95% CI `[-2.58, +5.38]`, `p = 0.555`
  - Normalized: `58` vs `47` -> `+2.20 pp`, 95% CI `[-1.81, +6.21]`, `p = 0.329`
- **`GSM8K test`: `GRPO-200 (nf4+LoRA)` vs `pilot_8gb_1k_v2`:**
  - Strict: `110` vs `80` (`both=535, neither=594`) -> **`+2.27 pp`**, 95% CI `[+0.23, +4.32]`, **`p = 0.0351`**
  - Normalized: `111` vs `107` (`both=764, neither=337`) -> `+0.30 pp`, 95% CI `[-1.89, +2.50]`, `p = 0.839`
- **`GSM8K test`: `bf16 merged` vs `nf4+LoRA`:**
  - Strict `+0.15 pp` (`p = 0.950`), Norm `-1.21 pp` (`p = 0.372`, statistical tie).
- **`GRPO R2-150` stop reason:** Process hung at step `173 -> 174` inside an unbounded SymPy `simplify()` call (permanently fixed via `2s` `SIGALRM` timeout in `mathllm/math_text.py`). Evaluating `checkpoint-150` showed `-2.0 pp` norm vs Round 1 (`p = 0.193`, driven by `L2: -10` drift).

</details>

<a id="hardware-and-vram-benchmarks"></a>
<details>
<summary><b>8 GB VRAM Hardware Smoke Tests &amp; Training Hyperparameters</b></summary>

| Method | Stack | Trainable Params | Peak Alloc | Peak Reserved | Speed / Step |
|---|---|---:|---:|---:|---:|
| QLoRA SFT (`pilot_8gb_1k_v2`) | Unsloth 4-bit NF4 | 18.46M (1.18%) | ~4.2 GB | ~4.6 GB | `~5.5s` |
| GRPO Round 2 (`max_comp=1024`) | Unsloth + TRL `GRPOTrainer` | 18.46M (1.18%) | **1.76 GB** | **1.97 GB** | `~25-29s` |
| QDoRA (`use_dora=True`) | HF + PEFT 4-bit NF4 | 19.11M (1.22%) | 4.76 GB | 7.66 GB* | `~31.4s` |
| DoRA (`use_dora=True`) | HF + PEFT `bf16` | 19.11M (1.22%) | 5.65 GB | 7.81 GB* | `~29.2s` |

*\*Hit recoverable `CUDACachingAllocator` retries; run with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.*

| Parameter | QLoRA SFT (`qlora_pilot_8gb.yaml`) | GRPO R1 (`grpo_8gb.yaml`) | GRPO R2 (`grpo_r2_8gb.yaml`) |
|---|---|---|---|
| Optimizer | `adamw_8bit` | `adamw_8bit` | `adamw_8bit` |
| Learning rate | `1.5e-4` (cosine) | `5.0e-6` (cosine) | `3.0e-6` (cosine) |
| Max sequence / completion | `1536` | `384 + 768 = 1152` | `384 + 1024 = 1408` |
| Batch / Group size | `bs=1, grad_accum=16` | `G=4, bs=4, accum=2` | `G=4, bs=4, accum=2` |
| Loss / KL $\beta$ | Completion-only CE | `dapo`, $\beta = 0.0$ | `dapo`, $\beta = 0.0$ |

</details>

---

## Inference & Quantization Benchmarks

All timings are CUDA-event synchronized after warmup (`inference/bench_runtime.py`, `128` generated tokens for decode, `prompt=256 / gen=128` for KV-cache ablation) on **`GRPO-200` (`RTX 5050 8 GB`)**.

| Variant | Weights | `bs=1` Decode | `bs=1` TPOT | `bs=48` Throughput | `bs=48` Peak VRAM | KV Speedup | `MATH-500` Norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`bf16_merged`** | `3.09 GB` | `44.5 tok/s` | `22.5 ms/tok` | **`1,639.8 tok/s`** | `5.18 GB` | `3.42x` | **`44.2%` (221)** |
| **`nf4_merged`** | **`1.19 GB`** | **`61.5 tok/s`** | **`16.3 ms/tok`** | `1,404.4 tok/s` | **`3.25 GB`** | **`5.40x`** | `40.2%` (201) |
| `nf4_lora` (unmerged) | `1.26 GB` | `25.1 tok/s` | `39.8 ms/tok` | `1,043.5 tok/s` | `3.32 GB` | `3.17x` | `42.0%` (210) |
| `int8_merged` (`LLM.int8`) | `1.81 GB` | `15.9 tok/s` | `63.1 ms/tok` | `792.9 tok/s` | `3.88 GB` | `1.49x` | - |

- **Memory-bound vs compute-bound crossover:** `nf4_merged` leads at `bs=1` (`61.5` vs `44.5 tok/s`, `2.6x` smaller weights); `bf16_merged` overtakes at `bs=48` (`1,640` vs `1,404 tok/s`) once NF4 dequantization overhead dominates.
- **Adapter merge gain:** Merging LoRA eliminates per-layer adapter matmul overhead, delivering **`2.45x` speedup at `bs=1`** and **`1.35x` at `bs=48`**.
- **Precision sensitivity by task:** Grade-school word problems (`GSM8K`) tolerate 4-bit NF4 with no significant loss (`p = 0.372`), whereas symbolic/competition math (`MATH-500`) drops `-4.0 pp` under NF4 merge (`44.2% -> 40.2%`, `p = 0.059`).
- **`LLM.int8` (`MatMul8bitLt`) bottleneck:** Dynamic fp16/int8 outlier decomposition makes `int8_merged` `2.8x` slower than `bf16` at `bs=1`.

---

## Visual Benchmarks

![MATH-500 Overall](outputs/charts/01_math500_overall.png)
![MATH-500 Levels](outputs/charts/02_math500_levels.png)
![GSM8K test](outputs/charts/03_gsm8k_test.png)
![Decode Throughput](outputs/charts/09_inference_decode_throughput.png)
![Precision Tradeoffs](outputs/charts/11_inference_pareto.png)

<details>
<summary><b>Show additional charts (SFT loss, val_2000, test_99, VRAM/speed, prefill TTFT, KV-cache)</b></summary>

![SFT eval_loss](outputs/charts/04_sft_eval_loss.png)
![val_2000 Per-Source](outputs/charts/05_val2000_sources.png)
![test_99 Summary](outputs/charts/07_test99_summary.png)
![8 GB VRAM and Speed](outputs/charts/06_vram_and_speed.png)
![Prefill TTFT](outputs/charts/08_inference_prefill_ttft.png)
![KV-Cache Ablation](outputs/charts/10_inference_kv_cache.png)

</details>

---

## Project Layout

Packaged cleanly with [`pyproject.toml`](pyproject.toml) (`mathllm==0.1.0`), zero `sys.path` hacks, and zero dynamic `importlib` script loaders (`29/29` unit tests passing).

<details>
<summary><b>Expand repository tree</b></summary>

```text
.
├── pyproject.toml                         # Editable package & pytest configuration
├── configs/
│   ├── qlora_config.yaml                  # Full QLoRA config
│   ├── qlora_pilot_8gb.yaml               # Conservative pilot config (RTX 5050 8 GB)
│   ├── grpo_8gb.yaml                      # GRPO Round 1 config (from 1ep SFT)
│   ├── grpo_r2_8gb.yaml                   # GRPO Round 2 config (from ckpt-200, max_comp=1024)
│   └── dora_8gb.yaml                      # Apples-to-apples DoRA / QDoRA ablation config
├── mathllm/                               # Shared core package
│   ├── math_text.py                       # Normalization, \boxed{} extraction, SymPy grader (2s timeout)
│   ├── stats.py                           # Wilson CI, exact McNemar, paired diff CI
│   ├── dedup.py                           # Math-safe dedup, ranking, and conflict quarantine
│   ├── sft_utils.py                       # Config, safetensors/model validation, collator, manifests
│   └── eval_core.py                       # Shared eval loop, summary JSON, markdown builder
├── inference/
│   ├── merge_adapter.py                   # Merge GRPO-200 LoRA into verified bf16 safetensors
│   ├── bench_runtime.py                   # CUDA-event prefill, decode, and KV-cache profiler
│   ├── eval_merged.py                     # Precision retention eval (bf16 / int8 / nf4) on MATH-500
│   └── make_inference_charts.py           # Generate simple PNG charts 08 to 11
├── rl/
│   ├── prepare_data.py                    # Unseen boxed non-MCQ RL prompt builder
│   ├── rewards.py                         # Verifiable correctness & \boxed{} format rewards
│   └── train_grpo.py                      # Unsloth + TRL GRPOTrainer runner (DAPO loss)
├── scripts/
│   ├── 01_inspect_and_analyze.py          # Modular raw dataset audit & quality report
│   ├── 02_clean_dedup_format_split.py     # v2 clean / dedup / quarantine / split pipeline
│   ├── 03_train_qlora_unsloth.py          # Unsloth QLoRA SFT trainer
│   ├── 04_benchmark_base_vs_sft.py        # Side-by-side base vs adapter eval
│   ├── 05_prepare_external_eval.py        # External MATH-500 & GSM8K test JSONL builder
│   ├── train_dora.py                      # HF + PEFT DoRA / QDoRA trainer
│   ├── eval_adapter.py                    # Fast adapter-only evaluator
│   └── make_charts.py                     # Generate simple PNG charts 01 to 07
├── tests/
│   ├── test_pipeline.py                   # Data pipeline & masking unit tests
│   ├── test_grader.py                     # Strict & normalized grader unit tests
│   └── test_rl_rewards.py                 # GRPO reward unit tests
├── data/reports/                          # Small JSON audit summaries (datasets gitignored)
├── outputs/
│   ├── benchmarks/*/                      # Saved summary.json & comparison.md reports
│   ├── charts/*.png                       # 11 clean paper-style benchmark plots
│   ├── inference/runtime_bench.json       # Raw CUDA-event timing measurements
│   └── runs/*/                            # Saved configs, eval_summary.json & train_metrics.json
└── requirements-unsloth.txt
```

</details>

---

## Dataset Audit & Leakage Control

<details>
<summary><b>V2 NuminaMath-CoT cleaning, conflict quarantine &amp; split counts</b></summary>

| Stage / Split | Rows | Notes |
|---|---:|---|
| Raw `train` | 859,494 | Untouched raw dataset |
| Cleaned (`Step 3`) | 846,810 | `boxed`: 814,622, `proof`: 29,710, `unboxed_other`: 2,478 |
| Quarantined conflicts | 23,654 | 8,029 conflicting-answer groups dropped (no majority vote) |
| Deduplicated (`Step 4`) | 784,304 | `leaked_vs_test`: 75, exact dup: 6,817, collapsed: 31,960 |
| `train.parquet` | 782,304 | Independent split (`train_50k` is a strict stratified subset) |
| `val.parquet` | 2,000 | Independent split (`val_500` is a strict stratified subset) |
| `test.parquet` | 100 | Official test (`boxed`: 99, `proof`: 1); all leakage checks = `0` |
| `grpo_train.parquet` | 2,000 | Unseen RL Round 1 prompts (`0` overlap with `train_50k`/`val`/`test`) |
| `grpo_train_r2.parquet` | 2,000 | Unseen RL Round 2 prompts (`0` overlap with R1/`train_50k`/`val`/`test`) |

</details>

---

## Quickstart & Reproducibility

```bash
# 0. Install local package in editable mode (once per environment)
pip install -e . --no-deps

# 1. Run unit tests (29 tests)
pytest -q tests/

# 2. QLoRA SFT (dry-run then 1,000-step pilot)
python scripts/03_train_qlora_unsloth.py --config configs/qlora_pilot_8gb.yaml --dry-run
python scripts/03_train_qlora_unsloth.py --config configs/qlora_pilot_8gb.yaml --run-name pilot_8gb_1k_v2

# 3. Build unseen RL prompt set & run GRPO Round 1
python rl/prepare_data.py
python rl/train_grpo.py --config configs/grpo_8gb.yaml --run-name grpo_1ep_sft_250

# 4. Fast adapter-only MATH-500 evaluation (paired vs Round 1)
python scripts/eval_adapter.py \
    --backend unsloth \
    --adapter outputs/runs/grpo_1ep_sft_250/checkpoints/checkpoint-200 \
    --run-name ext_grpo200_math500

# 5. Merge GRPO-200 to bf16 & run CUDA-event inference benchmarks
python inference/merge_adapter.py
python inference/bench_runtime.py

# 6. Regenerate all 11 PNG charts
python scripts/make_charts.py && python inference/make_inference_charts.py
```

---

## Key Findings & Future Work

1. **SFT plateaus early on the same data:** `0.32 ep` (`38.4%`) and `1.0 ep` (`38.6%`) tied on `MATH-500`; RLVR (`GRPO`) broke the plateau (`+3.4 pp` norm, `p = 0.0396`).
2. **Decode speed dominates RL wall-clock time:** Over 80% of GRPO runtime goes into autoregressive rollout generation (`model.generate`), motivating fast inference runtimes (`vLLM` / `llama.cpp`).
3. **Next high-leverage steps:**
   - Benchmark `GGUF Q8_0` / `Q4_K_M` via `llama.cpp` against PyTorch `bf16`/`NF4`.
   - Measure `bf16_merged` latent ceiling on `MATH-500` at `max_new_tokens=2048` + `maj@8`.
   - Apply **KL-anchored GRPO** ($\beta \in [0.02, 0.05]$) against a merged SFT reference model on `Qwen2.5-Math-1.5B`.

> *Model weights (`models/`), datasets (`data/*.parquet`), checkpoints/adapters, merged weights, and per-example `*.jsonl` prediction logs are excluded via `.gitignore`; all summary metrics, resolved configs, charts, and unit tests are tracked for reproducibility.*
