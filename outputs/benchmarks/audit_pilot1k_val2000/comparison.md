# Base vs Finetuned Validation Audit

- **Eval file**: `data/sft/val.jsonl` (`2000` total, `1913` boxed scored)
- **Base model**: `/home/khushi/Desktop/Qwen2.5 1.5B sft on math/models/Qwen2.5-1.5B` (4-bit NF4, greedy)
- **Adapter**: `outputs/runs/pilot_8gb_1k_v2/final_adapter`
- **Decoding**: `do_sample=False`, `max_new_tokens=1024`, `batch_size=48`

## Overall Metrics

| Metric | Base (95% CI) | Finetuned (95% CI) | Delta (95% CI) |
|---|---:|---:|---:|
| Strict Accuracy (%) | 14.64 [13.12, 16.29] (280/1913) | 27.6 [25.64, 29.65] (528/1913) | +12.96 [+10.82, +15.11] |
| Normalized Accuracy (%) | 17.25 [15.62, 19.01] (330/1913) | 32.31 [30.25, 34.43] (618/1913) | +15.05 [+12.79, +17.32] |
| `\boxed{}` Rate (all) | 54.45% | 85.5% | +31.05 pp |
| `\boxed{}` Rate (boxed) | 55.2% | 86.93% | +31.73 pp |
| EOS Stop Rate | 74.9% | 89.35% | +14.45 pp |
| Mean / Median / P95 Tokens | 553.6 / 457 / 1024 | 439.5 / 357 / 1024 | -114.1 mean |
| Throughput (tok/s) | 273.8 | 238.7 | - |

## Paired McNemar Tests (Boxed)
- **Strict**: SFT-only=360, Base-only=112, Both=168, Neither=1273, exact p=`2.134e-31`
- **Normalized**: SFT-only=410, Base-only=122, Both=208, Neither=1173, exact p=`2.123e-37`

## Per-Source Breakdown (Boxed)

| Source | n | Base Strict | SFT Strict | Base Norm | SFT Norm | Δ Norm (pp) | Base EOS | SFT EOS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cn_k12` | 675 | 18.8% (127) | 24.3% (164) | 23.9% (161) | 32.7% (221) | +8.9 | 72.3% | 93.9% |
| `orca_math` | 362 | 10.8% (39) | 47.0% (170) | 12.4% (45) | 47.8% (173) | +35.4 | 90.3% | 96.4% |
| `synthetic_math` | 346 | 23.1% (80) | 38.4% (133) | 23.7% (82) | 39.6% (137) | +15.9 | 76.0% | 89.9% |
| `olympiads` | 293 | 6.8% (20) | 6.8% (20) | 7.2% (21) | 8.5% (25) | +1.4 | 72.0% | 72.7% |
| `synthetic_amc` | 157 | 2.5% (4) | 14.6% (23) | 6.4% (10) | 24.8% (39) | +18.5 | 66.9% | 90.4% |
| `aops_forum` | 46 | 10.9% (5) | 6.5% (3) | 10.9% (5) | 6.5% (3) | -4.3 | 52.2% | 78.3% |
| `math` | 17 | 23.5% (4) | 47.1% (8) | 23.5% (4) | 52.9% (9) | +29.4 | 76.5% | 100.0% |
| `gsm8k` | 10 | 10.0% (1) | 70.0% (7) | 20.0% (2) | 70.0% (7) | +50.0 | 100.0% | 100.0% |
| `amc_aime` | 7 | 0.0% (0) | 0.0% (0) | 0.0% (0) | 57.1% (4) | +57.1 | 71.4% | 85.7% |
