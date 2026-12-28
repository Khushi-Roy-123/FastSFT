# Base vs Finetuned Benchmark Summary

- **Eval file**: `data/sft/test.jsonl` (`99` boxed examples)
- **Base model**: `/home/khushi/Desktop/Qwen2.5 1.5B sft on math/models/Qwen2.5-1.5B` (4-bit NF4, greedy)
- **Adapter**: `outputs/runs/pilot_8gb_1k_v2/final_adapter`
- **Decoding**: `do_sample=False`, `max_new_tokens=1024`, `batch_size=8`

| Metric | Base | Finetuned | Delta |
|---|---:|---:|---:|
| Accuracy (%) | 8.08 (8/99) | 30.3 (30/99) | +22.22 |
| `\boxed{}` Rate (%) | 46.46 | 90.91 | +44.45 |
| EOS Stop Rate (%) | 75.76 | 90.91 | +15.15 |
| Mean Gen Tokens | 530.8 | 424.8 | -106.0 |
| P95 Gen Tokens | 1024 | 1024 | +0 |
| Tokens / sec | 138.9 | 112.8 | — |

## Pairwise Outcomes
- **SFT only correct**: 25
- **Base only correct**: 3
- **Both correct**: 5
- **Both wrong**: 66
