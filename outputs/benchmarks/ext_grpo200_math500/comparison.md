# Base vs Finetuned Validation Audit

- **Eval file**: `data/external/math500_test.jsonl` (`500` total, `500` boxed scored)
- **Base model**: `/home/khushi/Desktop/Qwen2.5 1.5B sft on math/models/Qwen2.5-1.5B` (4-bit NF4, greedy)
- **Adapter**: `outputs/runs/grpo_1ep_sft_250/checkpoints/checkpoint-200`
- **Decoding**: `do_sample=False`, `max_new_tokens=1024`, `batch_size=48`

## Overall Metrics

| Metric | Base (95% CI) | Finetuned (95% CI) | Delta (95% CI) |
|---|---:|---:|---:|
| Strict Accuracy (%) | 19.8 [16.54, 23.52] (99/500) | 40.8 [36.58, 45.16] (204/500) | +21.00 [+16.41, +25.59] |
| Normalized Accuracy (%) | 20.4 [17.1, 24.15] (102/500) | 42.0 [37.75, 46.37] (210/500) | +21.60 [+17.02, +26.18] |
| `\boxed{}` Rate (all) | 50.6% | 90.2% | +39.60 pp |
| `\boxed{}` Rate (boxed) | 50.6% | 90.2% | +39.60 pp |
| EOS Stop Rate | 79.4% | 90.6% | +11.20 pp |
| Mean / Median / P95 Tokens | 503.3 / 408 / 1024 | 406.7 / 326 / 1024 | -96.6 mean |
| Throughput (tok/s) | 283.1 | 224.0 | — |

## Paired McNemar Tests (Boxed)
- **Strict**: SFT-only=132, Base-only=27, Both=72, Neither=269, exact p=`8.287e-18`
- **Normalized**: SFT-only=134, Base-only=26, Both=76, Neither=264, exact p=`9.917e-19`

## Per-Source Breakdown (Boxed)

| Source | n | Base Strict | SFT Strict | Base Norm | SFT Norm | Δ Norm (pp) | Base EOS | SFT EOS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `math500_L5` | 134 | 7.5% (10) | 19.4% (26) | 8.2% (11) | 19.4% (26) | +11.2 | 73.1% | 85.8% |
| `math500_L4` | 128 | 14.1% (18) | 30.5% (39) | 14.1% (18) | 30.5% (39) | +16.4 | 72.7% | 87.5% |
| `math500_L3` | 105 | 24.8% (26) | 48.6% (51) | 25.7% (27) | 50.5% (53) | +24.8 | 81.9% | 90.5% |
| `math500_L2` | 90 | 32.2% (29) | 62.2% (56) | 32.2% (29) | 65.6% (59) | +33.3 | 88.9% | 98.9% |
| `math500_L1` | 43 | 37.2% (16) | 74.4% (32) | 39.5% (17) | 76.7% (33) | +37.2 | 93.0% | 97.7% |
