# LLM-Inference: Qwen2.5-1.5B Math Post-Training (SFT + GRPO + DoRA/QDoRA)

End-to-end math reasoning post-training and evaluation pipeline for `Qwen/Qwen2.5-1.5B` (base) trained on a single **NVIDIA GeForce RTX 5050 Laptop GPU (8 GB VRAM)** using `project-numina/NuminaMath-CoT`.

> **Pipeline progression:** Audited NuminaMath-CoT data (`859k → 782k` clean train, zero leakage) → **4-bit QLoRA SFT** (Unsloth) → **GRPO / RLVR** with verifiable `\boxed{}` rewards → **DoRA / QDoRA** controlled ablation + fast adapter evaluator.

---

## Verified Benchmark Results

All external evaluations use greedy decoding (`do_sample=False`, `max_new_tokens=1024`, `batch_size=48`), identical 4-bit NF4 base weights, and dual grading (`strict` exact match + `normalized` LaTeX/SymPy equivalence).

### `MATH-500` (`n = 500`, zero overlap with `train_50k`)

| Model | Strict Acc | Norm Acc | `\boxed{}` Rate | EOS Stop | Mean Tokens |
|---|---:|---:|---:|---:|---:|
| Base (`Qwen2.5-1.5B`) | 19.8% (99) | 20.4% (102) | 50.6% | 79.4% | 503.3 |
| `pilot_8gb_1k_v2` (0.32 ep QLoRA) | 36.8% (184) | 38.4% (192) | 90.4% | 90.8% | 398.4 |
| `train50k_1ep_r16` (1.0 ep QLoRA) | 37.0% (185) | 38.6% (193) | **92.6%** | **93.0%** | **394.0** |
| **`grpo_1ep_sft_250` (`checkpoint-200`, `bf16` merged)** | **42.2% (211)** | **44.2% (221)** | **93.2%** | **93.8%** | 419.9 |
| `grpo_1ep_sft_250` (`checkpoint-200`, `nf4+LoRA`) | 40.8% (204) | 42.0% (210) | 90.2% | 90.6% | 406.7 |
| `grpo_1ep_sft_250` (`checkpoint-200`, `nf4` merged) | 38.8% (194) | 40.2% (201) | 90.4% | 90.4% | 413.3 |
| `grpo_r2_300` (`checkpoint-150`, `beta=0.0`) | 38.4% (192) | 40.0% (200) | 90.0% | 90.2% | 413.9 |

- **GRPO Round 1 vs `1ep-SFT` (paired exact McNemar):**
  - Strict: `40` vs `21` (`both=164, neither=275`) → **`+3.80 pp`**, `95% CI [+0.76, +6.84]`, **`p = 0.0204`**
  - Normalized: `39` vs `22` (`both=171, neither=268`) → **`+3.40 pp`**, `95% CI [+0.35, +6.45]`, **`p = 0.0396`**
- **Reasoning vs formatting:** In `GRPO-200`, `451 / 453` (**`99.6%`**) of EOS-stopped responses emitted `\boxed{}` (vs `462 / 465` for `1ep-SFT`); all remaining misses came from hitting the `1024`-token cutoff (`35 → 47`). Accuracy conditioned on `\boxed{}` jumped **`41.7% → 46.6%` (`+4.9 pp`)**.
- **GRPO Round 2 finding (stopped at `ckpt-150`):** Hung at step `173→174` on a SymPy `simplify()` call (now guarded by a `2s` `SIGALRM` timeout). Evaluating `checkpoint-150` showed `-2.0 pp` norm vs Round 1 (`p = 0.193`, driven by `L2: -10` drift while `L1` hit `83.7%` and `L3` hit `52.4%`): textbook KL-free (`beta=0.0`) policy drift on a harder prompt mix. **`GRPO-200` remains the best checkpoint (`42.0%`).**

### `MATH-500` Per-Level Breakdown (Normalized Accuracy)

| Level | `n` | Base | `pilot_8gb_1k_v2` | `train50k_1ep_r16` | **`GRPO-200`** | `Δ (GRPO - 1ep)` |
|---|---:|---:|---:|---:|---:|---:|
| `L1` (easiest) | 43 | 39.5% (17) | **79.1% (34)** | 69.8% (30) | 76.7% (33) | +7.0 pp |
| `L2` | 90 | 32.2% (29) | 64.4% (58) | 62.2% (56) | **65.6% (59)** | +3.3 pp |
| `L3` | 105 | 25.7% (27) | 45.7% (48) | 44.8% (47) | **50.5% (53)** | +5.7 pp |
| `L4` | 128 | 14.1% (18) | 28.9% (37) | **32.0% (41)** | 30.5% (39) | -1.6 pp |
| **`L5` (hardest)** | 134 | 8.2% (11) | 11.2% (15) | 14.2% (19) | **19.4% (26)** | **+5.2 pp** |

### Additional Evaluations

| Benchmark | Model | `n` (boxed) | Strict Acc | Norm Acc | `\boxed{}` | EOS Stop |
|---|---|---:|---:|---:|---:|---:|
| `GSM8K test` | Base (`Qwen2.5-1.5B`) | 1,319 | 21.8% (288) | 21.8% (288) | 36.2% | 92.7% |
| `GSM8K test` | `pilot_8gb_1k_v2` (0.32 ep QLoRA) | 1,319 | 46.6% (615) | 66.0% (871) | 96.6% | **99.4%** |
| **`GSM8K test`** | **`GRPO-200` (`nf4+LoRA`)** | **1,319** | 48.9% (645) | **66.3% (875)** | **98.3%** | 99.3% |
| **`GSM8K test`** | **`GRPO-200` (`bf16` merged)** | **1,319** | **49.1% (647)** | 65.1% (859) | 98.1% | **99.4%** |
| `val.jsonl` (in-dist) | `pilot_8gb_1k_v2` (vs Base `14.6% / 17.3%`) | 1,913 | 27.6% (528) | 32.3% (618) | 86.9% | 89.4% |
| `test.jsonl` (official) | `pilot_8gb_1k_v2` (vs Base `8.1%`) | 99 | 30.3% (30) | - | 90.9% | 90.9% |

- **`GRPO-200` vs `pilot_8gb_1k_v2` on `GSM8K test` (paired exact McNemar):**
  - Strict (`nf4+LoRA`): `110` vs `80` (`both=535, neither=594`) → **`+2.27 pp`**, `95% CI [+0.23, +4.32]`, **`p = 0.0351`**
  - Normalized (`nf4+LoRA`): `111` vs `107` (`both=764, neither=337`) → `+0.30 pp`, `95% CI [-1.89, +2.50]`, `p = 0.839`
  - `bf16` merged vs `nf4+LoRA`: Strict `+0.15 pp` (`p = 0.950`), Norm `-1.21 pp` (`p = 0.372`, statistical tie)

### 8 GB VRAM Smoke Tests (2-Step Hardware Benchmarks)

| Method | Stack | Trainable Params | Peak Alloc | Peak Reserved | Speed / Step |
|---|---|---:|---:|---:|---:|
| QLoRA SFT (`pilot_8gb_1k_v2`) | Unsloth 4-bit NF4 | 18.46M (1.18%) | ~4.2 GB | ~4.6 GB | `~5.5s` |
| GRPO Round 2 (`max_comp=1024`) | Unsloth + TRL `GRPOTrainer` | 18.46M (1.18%) | **1.76 GB** | **1.97 GB** | `~25-29s` |
| QDoRA (`use_dora=True`) | HF + PEFT 4-bit NF4 | 19.11M (1.22%) | 4.76 GB | 7.66 GB* | `~31.4s` |
| DoRA (`use_dora=True`) | HF + PEFT `bf16` | 19.11M (1.22%) | 5.65 GB | 7.81 GB* | `~29.2s` |

*\*Hit recoverable `CUDACachingAllocator` retries; run with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.*

---

## Inference & Quantization Benchmarks (`GRPO-200` on `RTX 5050 8 GB`)

All timings are CUDA-event synchronized with warmup (`inference/bench_runtime.py`, `128` generated tokens for decode, `prompt=256 / gen=128` for KV-cache ablation).

| Variant | Weights | `bs=1` Decode | `bs=1` TPOT | `bs=48` Throughput | `bs=48` Peak VRAM | KV Speedup | `MATH-500` Norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`bf16_merged`** | `3.09 GB` | `44.5 tok/s` | `22.5 ms/tok` | **`1,639.8 tok/s`** | `5.18 GB` | `3.42x` | **`44.2%` (221)** |
| **`nf4_merged`** | **`1.19 GB`** | **`61.5 tok/s`** | **`16.3 ms/tok`** | `1,404.4 tok/s` | **`3.25 GB`** | **`5.40x`** | `40.2%` (201) |
| `nf4_lora` (unmerged) | `1.26 GB` | `25.1 tok/s` | `39.8 ms/tok` | `1,043.5 tok/s` | `3.32 GB` | `3.17x` | `42.0%` (210) |
| `int8_merged` (`LLM.int8`) | `1.81 GB` | `15.9 tok/s` | `63.1 ms/tok` | `792.9 tok/s` | `3.88 GB` | `1.49x` | - |

- **Key systems findings:**
  - Merging the LoRA adapter gave **`2.45x` faster `bs=1` decode** (`25.1 -> 61.5 tok/s`) and **`1.35x` faster `bs=48` decode** (`1,044 -> 1,404 tok/s`).
  - **Memory-bound vs compute-bound crossover:** `nf4_merged` beats `bf16` at `bs=1` (`61.5` vs `44.5 tok/s`, `2.6x` smaller weights), while `bf16_merged` wins at `bs=48` (`1,640` vs `1,404 tok/s`) once NF4 dequant overhead dominates.
  - **Quantization accuracy tax:** `bf16_merged` (`44.2%`) beats `nf4_merged` (`40.2%`) by **`+4.0 pp`** (`95% CI [+0.06, +7.94]`, `p = 0.059`, `61` vs `41`) and cuts `1024`-token cutoffs from `48 -> 31`.
  - `LLM.int8` (`MatMul8bitLt`) is `2.8x` slower than `bf16` at `bs=1` due to dynamic fp16/int8 outlier splitting.

### Visual Benchmarks

![MATH-500 Overall](outputs/charts/01_math500_overall.png)
![MATH-500 Levels](outputs/charts/02_math500_levels.png)
![GSM8K test](outputs/charts/03_gsm8k_test.png)
![SFT eval_loss](outputs/charts/04_sft_eval_loss.png)
![val_2000 Per-Source](outputs/charts/05_val2000_sources.png)
![8 GB VRAM and Speed](outputs/charts/06_vram_and_speed.png)
![Prefill TTFT](outputs/charts/08_inference_prefill_ttft.png)
![Decode Throughput](outputs/charts/09_inference_decode_throughput.png)
![KV-Cache Ablation](outputs/charts/10_inference_kv_cache.png)
![Precision Pareto](outputs/charts/11_inference_pareto.png)

---

## Project Layout

```text
.
├── configs/
│   ├── qlora_config.yaml                  # Full QLoRA config
│   ├── qlora_pilot_8gb.yaml               # Conservative pilot config (RTX 5050 8 GB)
│   ├── grpo_8gb.yaml                      # GRPO Round 1 config (from 1ep SFT)
│   ├── grpo_r2_8gb.yaml                   # GRPO Round 2 config (from ckpt-200, max_comp=1024)
│   └── dora_8gb.yaml                      # Apples-to-apples DoRA / QDoRA ablation config
├── mathllm/
│   ├── math_text.py                       # Normalization, \boxed{} extraction, strict & normalized SymPy grader
│   ├── stats.py                           # Wilson CI, exact McNemar, paired diff CI
│   ├── dedup.py                           # Math-safe dedup, ranking, and conflict quarantine
│   ├── sft_utils.py                       # Config, safetensors/model validation, collator, manifests
│   └── eval_core.py                       # Shared eval loop, summary JSON, markdown comparison builder
├── inference/
│   ├── merge_adapter.py                   # Merge GRPO-200 LoRA into verified bf16 safetensors
│   ├── bench_runtime.py                   # CUDA-event prefill, decode, and KV-cache profiler
│   ├── eval_merged.py                     # Accuracy retention eval (bf16 / int8 / nf4) on MATH-500
│   └── make_inference_charts.py           # Generate PNG charts 08 to 11
├── rl/
│   ├── prepare_data.py                    # Unseen boxed non-MCQ RL prompt builder (--exclude-rl, --quotas)
│   ├── rewards.py                         # Verifiable correctness & \boxed{} format rewards
│   └── train_grpo.py                      # Unsloth + TRL GRPOTrainer runner (DAPO loss, beta=0.0)
├── scripts/
│   ├── 01_inspect_and_analyze.py          # Raw dataset audit & quality report
│   ├── 02_clean_dedup_format_split.py     # Remediated v2 clean/dedup/quarantine/split pipeline
│   ├── 03_train_qlora_unsloth.py          # Unsloth QLoRA SFT trainer (completion-only loss, manifests)
│   ├── 04_benchmark_base_vs_sft.py        # Side-by-side base vs adapter eval (Wilson CI, McNemar)
│   ├── 05_prepare_external_eval.py        # External MATH-500 & GSM8K test JSONL builder
│   ├── train_dora.py                      # HF + PEFT DoRA / QDoRA trainer (--mode qdora|dora)
│   └── eval_adapter.py                    # Fast adapter-only evaluator (skips base re-run)
├── tests/
│   ├── test_pipeline.py                   # Data pipeline & masking unit tests
│   ├── test_grader.py                     # Strict & normalized grader unit tests
│   └── test_rl_rewards.py                 # GRPO reward unit tests
├── data/reports/                          # Small JSON audit summaries (datasets are gitignored)
├── outputs/
│   ├── benchmarks/*/                      # Saved summary.json & comparison.md reports
│   └── runs/*/                            # Saved configs, eval_summary.json & train_metrics.json
└── requirements-unsloth.txt
```

---

## V2 Dataset Counts (`NuminaMath-CoT`)

| Stage / Split | Rows | Notes |
|---|---:|---|
| Raw `train` | 859,494 | Untouched raw dataset |
| Cleaned (`Step 3`) | 846,810 | `boxed`: 814,622 · `proof`: 29,710 · `unboxed_other`: 2,478 |
| Quarantined conflicts | 23,654 | 8,029 unresolved conflicting-answer groups (no majority vote) |
| Deduplicated (`Step 4`) | 784,304 | `leaked_vs_test`: 75 · exact dup: 6,817 · collapsed: 31,960 |
| `train.parquet` | 782,304 | Independent split (`train_50k` is a strict stratified subset) |
| `val.parquet` | 2,000 | Independent split (`val_500` is a strict stratified subset) |
| `test.parquet` | 100 | Official test (`boxed`: 99 · `proof`: 1); all leakage checks = `0` |
| `grpo_train.parquet` | 2,000 | Unseen RL Round 1 prompts (`0` overlap with `train_50k`/`val`/`test`) |
| `grpo_train_r2.parquet` | 2,000 | Unseen RL Round 2 prompts (`0` overlap with R1/`train_50k`/`val`/`test`) |

---

## Quickstart Commands

```bash
# 1. Verify SFT setup (dry-run)
python scripts/03_train_qlora_unsloth.py --config configs/qlora_pilot_8gb.yaml --dry-run

# 2. Run QLoRA SFT (1,000-step pilot)
python scripts/03_train_qlora_unsloth.py --config configs/qlora_pilot_8gb.yaml --run-name pilot_8gb_1k_v2

# 3. Build unseen RL prompt set & run GRPO Round 1
python rl/prepare_data.py
python rl/train_grpo.py --config configs/grpo_8gb.yaml --run-name grpo_1ep_sft_250

# 4. Build fresh Round 2 RL set & continue GRPO from checkpoint-200
python rl/prepare_data.py \
    --output data/rl/grpo_train_r2.parquet --seed 102 \
    --exclude-rl data/rl/grpo_train.parquet \
    --quotas '{"synthetic_math":500,"orca_math":400,"synthetic_amc":350,"cn_k12":300,"math":250,"olympiads":150,"gsm8k":50}'
python rl/train_grpo.py --config configs/grpo_r2_8gb.yaml --run-name grpo_r2_300

# 5. Fast adapter-only MATH-500 evaluation (paired vs Round 1)
python scripts/eval_adapter.py \
    --backend unsloth \
    --adapter outputs/runs/grpo_r2_300/final_adapter \
    --compare-to outputs/benchmarks/ext_grpo200_math500/sft_predictions.jsonl \
    --run-name ext_grpo_r2_math500

# 6. Controlled QDoRA / DoRA ablation
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/train_dora.py \
    --config configs/dora_8gb.yaml --mode qdora --max-steps 500 --run-name qdora_8gb_500
```

## Notes
- GRPO disables KL penalty against raw base (`beta: 0.0`) because PEFT `disable_adapter()` reverts to the raw base model rather than the SFT policy.
- Model weights (`models/`), datasets (`data/*.parquet`), adapter weights, and per-example prediction logs are excluded via `.gitignore`; all summary metrics and resolved configs are tracked for reproducibility.
