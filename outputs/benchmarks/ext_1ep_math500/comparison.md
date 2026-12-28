# Base vs Finetuned Validation Audit

- **Eval file**: `data/external/math500_test.jsonl` (`500` total, `500` boxed scored)
- **Base model**: `/home/khushi/Desktop/Qwen2.5 1.5B sft on math/models/Qwen2.5-1.5B` (4-bit NF4, greedy)
- **Adapter**: `outputs/runs/train50k_1ep_r16/final_adapter`
- **Decoding**: `do_sample=False`, `max_new_tokens=1024`, `batch_size=48`

## Overall Metrics

| Metric | Base (95% CI) | Finetuned (95% CI) | Delta (95% CI) |
|---|---:|---:|---:|
| Strict Accuracy (%) | 19.8 [16.54, 23.52] (99/500) | 37.0 [32.88, 41.32] (185/500) | +17.20 [+12.71, +21.69] |
| Normalized Accuracy (%) | 20.4 [17.1, 24.15] (102/500) | 38.6 [34.44, 42.94] (193/500) | +18.20 [+13.69, +22.71] |
| `\boxed{}` Rate (all) | 50.6% | 92.6% | +42.00 pp |
| `\boxed{}` Rate (boxed) | 50.6% | 92.6% | +42.00 pp |
| EOS Stop Rate | 79.4% | 93.0% | +13.60 pp |
| Mean / Median / P95 Tokens | 503.3 / 408 / 1024 | 394.0 / 318 / 1024 | -109.3 mean |
| Throughput (tok/s) | 285.1 | 225.7 | — |

## Paired McNemar Tests (Boxed)
- **Strict**: SFT-only=116, Base-only=30, Both=69, Neither=285, exact p=`3.918e-13`
- **Normalized**: SFT-only=120, Base-only=29, Both=73, Neither=278, exact p=`2.364e-14`

## Per-Source Breakdown (Boxed)

| Source | n | Base Strict | SFT Strict | Base Norm | SFT Norm | Δ Norm (pp) | Base EOS | SFT EOS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `math500_L5` | 134 | 7.5% (10) | 14.2% (19) | 8.2% (11) | 14.2% (19) | +6.0 | 73.1% | 86.6% |
| `math500_L4` | 128 | 14.1% (18) | 32.0% (41) | 14.1% (18) | 32.0% (41) | +18.0 | 72.7% | 91.4% |
| `math500_L3` | 105 | 24.8% (26) | 41.9% (44) | 25.7% (27) | 44.8% (47) | +19.0 | 81.9% | 94.3% |
| `math500_L2` | 90 | 32.2% (29) | 58.9% (53) | 32.2% (29) | 62.2% (56) | +30.0 | 88.9% | 100.0% |
| `math500_L1` | 43 | 37.2% (16) | 65.1% (28) | 39.5% (17) | 69.8% (30) | +30.2 | 93.0% | 100.0% |
