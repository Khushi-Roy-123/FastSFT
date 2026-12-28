# Base vs Finetuned Validation Audit

- **Eval file**: `data/external/gsm8k_test.jsonl` (`1319` total, `1319` boxed scored)
- **Base model**: `/home/khushi/Desktop/Qwen2.5 1.5B sft on math/models/Qwen2.5-1.5B` (4-bit NF4, greedy)
- **Adapter**: `outputs/runs/pilot_8gb_1k_v2/final_adapter`
- **Decoding**: `do_sample=False`, `max_new_tokens=1024`, `batch_size=48`

## Overall Metrics

| Metric | Base (95% CI) | Finetuned (95% CI) | Delta (95% CI) |
|---|---:|---:|---:|
| Strict Accuracy (%) | 21.83 [19.69, 24.14] (288/1319) | 46.63 [43.95, 49.32] (615/1319) | +24.79 [+21.57, +28.01] |
| Normalized Accuracy (%) | 21.83 [19.69, 24.14] (288/1319) | 66.03 [63.44, 68.54] (871/1319) | +44.20 [+41.09, +47.31] |
| `\boxed{}` Rate (all) | 36.24% | 96.59% | +60.35 pp |
| `\boxed{}` Rate (boxed) | 36.24% | 96.59% | +60.35 pp |
| EOS Stop Rate | 92.72% | 99.39% | +6.67 pp |
| Mean / Median / P95 Tokens | 285.5 / 217 / 1024 | 206.4 / 190 / 356 | -79.1 mean |
| Throughput (tok/s) | 173.4 | 247.5 | — |

## Paired McNemar Tests (Boxed)
- **Strict**: SFT-only=439, Base-only=112, Both=176, Neither=592, exact p=`1.014e-46`
- **Normalized**: SFT-only=639, Base-only=56, Both=232, Neither=392, exact p=`2.724e-126`

## Per-Source Breakdown (Boxed)

| Source | n | Base Strict | SFT Strict | Base Norm | SFT Norm | Δ Norm (pp) | Base EOS | SFT EOS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gsm8k_test` | 1319 | 21.8% (288) | 46.6% (615) | 21.8% (288) | 66.0% (871) | +44.2 | 92.7% | 99.4% |
