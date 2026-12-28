# Base vs Finetuned Validation Audit

- **Eval file**: `data/external/math500_test.jsonl` (`500` total, `500` boxed scored)
- **Base model**: `/home/khushi/Desktop/Qwen2.5 1.5B sft on math/models/Qwen2.5-1.5B` (4-bit NF4, greedy)
- **Adapter**: `outputs/runs/pilot_8gb_1k_v2/final_adapter`
- **Decoding**: `do_sample=False`, `max_new_tokens=1024`, `batch_size=48`

## Overall Metrics

| Metric | Base (95% CI) | Finetuned (95% CI) | Delta (95% CI) |
|---|---:|---:|---:|
| Strict Accuracy (%) | 19.8 [16.54, 23.52] (99/500) | 36.8 [32.69, 41.11] (184/500) | +17.00 [+12.59, +21.41] |
| Normalized Accuracy (%) | 20.4 [17.1, 24.15] (102/500) | 38.4 [34.24, 42.74] (192/500) | +18.00 [+13.60, +22.40] |
| `\boxed{}` Rate (all) | 50.6% | 90.4% | +39.80 pp |
| `\boxed{}` Rate (boxed) | 50.6% | 90.4% | +39.80 pp |
| EOS Stop Rate | 79.4% | 90.8% | +11.40 pp |
| Mean / Median / P95 Tokens | 503.3 / 408 / 1024 | 398.4 / 310 / 1024 | -104.9 mean |
| Throughput (tok/s) | 270.3 | 212.6 | — |

## Paired McNemar Tests (Boxed)
- **Strict**: SFT-only=113, Base-only=28, Both=71, Neither=288, exact p=`2.642e-13`
- **Normalized**: SFT-only=116, Base-only=26, Both=76, Neither=282, exact p=`9.052e-15`

## Per-Source Breakdown (Boxed)

| Source | n | Base Strict | SFT Strict | Base Norm | SFT Norm | Δ Norm (pp) | Base EOS | SFT EOS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `math500_L5` | 134 | 7.5% (10) | 11.2% (15) | 8.2% (11) | 11.2% (15) | +3.0 | 73.1% | 88.8% |
| `math500_L4` | 128 | 14.1% (18) | 28.9% (37) | 14.1% (18) | 28.9% (37) | +14.8 | 72.7% | 87.5% |
| `math500_L3` | 105 | 24.8% (26) | 43.8% (46) | 25.7% (27) | 45.7% (48) | +20.0 | 81.9% | 91.4% |
| `math500_L2` | 90 | 32.2% (29) | 60.0% (54) | 32.2% (29) | 64.4% (58) | +32.2 | 88.9% | 93.3% |
| `math500_L1` | 43 | 37.2% (16) | 74.4% (32) | 39.5% (17) | 79.1% (34) | +39.5 | 93.0% | 100.0% |
