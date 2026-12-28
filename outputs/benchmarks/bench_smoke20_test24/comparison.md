# Base vs Finetuned Benchmark Summary

- **Eval file**: `data/sft/test.jsonl` (`24` boxed examples)
- **Base model**: `/home/khushi/Desktop/Qwen2.5 1.5B sft on math/models/Qwen2.5-1.5B` (4-bit NF4, greedy)
- **Adapter**: `outputs/runs/smoke_20_v2/final_adapter`
- **Decoding**: `do_sample=False`, `max_new_tokens=1024`, `batch_size=8`

| Metric | Base | Finetuned | Delta |
|---|---:|---:|---:|
| Accuracy (%) | 8.33 (2/24) | 8.33 (2/24) | +0.00 |
| `\boxed{}` Rate (%) | 41.67 | 66.67 | +25.00 |
| EOS Stop Rate (%) | 70.83 | 87.5 | +16.67 |
| Mean Gen Tokens | 534.6 | 487.1 | -47.5 |
| P95 Gen Tokens | 1024 | 1024 | +0 |
| Tokens / sec | 141.2 | 127.6 | - |

## Pairwise Outcomes
- **SFT only correct**: 2
- **Base only correct**: 2
- **Both correct**: 0
- **Both wrong**: 20
