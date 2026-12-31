#!/usr/bin/env python3
"""Unit tests covering remediated dataset pipeline and Unsloth QLoRA training setup."""

import json
import struct
from pathlib import Path

import pandas as pd
import pytest

from mathllm import PROJECT_DIR
from mathllm.dedup import compute_ranking_columns, deduplicate_and_quarantine, sort_ranked
from mathllm.math_text import (
    answers_equivalent,
    classify_and_extract,
    extract_last_valid_boxed,
    norm_math_safe,
    strip_trailing_empty_boxed,
)
from mathllm.sft_utils import (
    REQUIRED_MODEL_FILES,
    CompletionOnlyDataCollator,
    compute_warmup_steps,
    make_run_dir,
    persist_run_artifacts,
    probe_cuda_environment,
    select_precision,
    tokenize_and_filter_completion_only,
    validate_local_model_dir,
)

SCRIPTS_DIR = PROJECT_DIR / "scripts"


# ---------------------------------------------------------------------------
# 1. Math-preserving normalization
# ---------------------------------------------------------------------------
def test_norm_math_safe_merges_pure_formatting():
    assert norm_math_safe(r"Compute $\dfrac{1}{2} + x^2$.") == norm_math_safe(
        r"Compute \(\frac{1}{2} + x^2\)"
    )
    assert norm_math_safe(r"Set $\{1,\ 2,\ 3,\ldots,\ 100\}$") == norm_math_safe(
        r"Set \(\{1, 2, 3, \ldots, 100\}\)"
    )
    assert norm_math_safe(r"Solve $f(x) \geqslant 1$.") == norm_math_safe(
        r"Solve $f(x) \ge 1$"
    )
    assert norm_math_safe(r"Find $p \cdot q = 9!$") == norm_math_safe(
        r"Find $p \times q = 9!$"
    )


@pytest.mark.parametrize(
    "a,b",
    [
        (r"Rotate $8 - 4i$ by $90^\circ$.", r"Rotate $-8 - 4i$ by $90^\circ$."),
        (r"Foci at $(3, -2)$ and $(11, 6)$.", r"Foci at $(3, 2)$ and $(11, 6)$."),
        (r"Line has slope $-3$ through $(5,2)$.", r"Line has slope $3$ through $(5,2)$."),
        (r"Compute $\dbinom{10}{3}$.", r"Compute $[(\dbinom{10}{3})!]$."),
        (r"Evaluate $x^2 + 1$.", r"Evaluate $x2 + 1$."),
        (r"Round $3.14$ to integer.", r"Round $314$ to integer."),
        (r"Compute $a + b$.", r"Compute $a - b$."),
        (r"Compute $5!$.", r"Compute $5$."),
    ],
)
def test_norm_math_safe_preserves_distinct_math(a, b):
    assert norm_math_safe(a) != norm_math_safe(b)


# ---------------------------------------------------------------------------
# 2. Final-answer extraction & proof preservation
# ---------------------------------------------------------------------------
def test_earlier_empty_or_unbalanced_boxed_does_not_invalidate_later_answer():
    sol = r"Draft step \boxed{} and more work \boxed{42}."
    ans, pos = extract_last_valid_boxed(sol)
    assert ans == "42"
    assert sol[pos:].startswith(r"\boxed{42}")

    sol_unbal = r"Broken \boxed{123 then correct final \boxed{7}."
    ans2, _ = extract_last_valid_boxed(sol_unbal)
    assert ans2 == "7"

    sol_placeholder = r"First try \boxed{?}, corrected answer is \boxed{\frac{3}{4}}."
    ans3, _ = extract_last_valid_boxed(sol_placeholder)
    assert ans3 == r"\frac{3}{4}"


def test_classify_boxed_proof_and_unboxed_other():
    # Boxed with earlier empty boxed
    at, fa, pos, csol = classify_and_extract("Find x.", r"Check \boxed{} therefore \boxed{5}.")
    assert at == "boxed" and fa == "5" and pos > 0

    # Olympiad proof with trailing spurious empty \boxed{}
    proof_sol = ("Suppose for contradiction that n is composite. " * 6) + "Hence proved.\n\n\\[\n\\boxed{}\n\\]"
    at, fa, pos, csol = classify_and_extract("Prove that there are infinitely many primes.", proof_sol)
    assert at == "proof" and fa is None and pos == -1
    assert r"\boxed{}" not in csol
    assert "Hence proved." in csol

    # Proof detected from \blacksquare without keyword in problem
    proof_sol2 = ("By induction on k, the claim holds for all positive integers. " * 5) + r" $\blacksquare$"
    at, fa, _pos, csol = classify_and_extract("For all integers k >= 1, establish the bound.", proof_sol2)
    assert at == "proof" and fa is None

    # Valid non-proof unboxed solution is preserved as unboxed_other
    other_sol = ("We compute the sum step by step and evaluate every term carefully. " * 4) + "Thus the value is 19."
    at, fa, _pos, csol = classify_and_extract("Find the value of the series.", other_sol)
    assert at == "unboxed_other" and fa is None and "19" in csol


# ---------------------------------------------------------------------------
# 3. Answer equivalence & quarantine (NO majority voting)
# ---------------------------------------------------------------------------
def test_answers_equivalent():
    assert answers_equivalent("0.5", r"\frac{1}{2}")
    assert answers_equivalent(r"\dfrac{2}{4}", "1/2")
    assert answers_equivalent(r"2\sqrt{2}", r"\sqrt{8}")
    assert answers_equivalent(r"\frac{\pi}{2}", r"pi/2")
    assert not answers_equivalent("14", "-10")
    assert not answers_equivalent(r"\frac{1}{2}", r"\frac{1}{3}")
    assert not answers_equivalent("(7, 2)", "(7, 4)")


def test_dedup_resolves_equivalent_and_quarantines_conflicts_without_majority_vote():
    rows = [
        # Group A: mathematically equivalent answers (0.5 vs \frac{1}{2}) -> KEEP 1
        {
            "source": "cn_k12",
            "problem": "Compute 1/2.",
            "solution": "We divide 1 by 2 carefully. " * 25 + r" The answer is $\boxed{0.5}$.",
            "answer_type": "boxed",
            "final_answer": "0.5",
            "_boxed_pos": 640,
        },
        {
            "source": "olympiads",
            "problem": "Compute $1/2$.",
            "solution": "We divide 1 by 2 carefully. " * 25 + r" The answer is $\boxed{\frac{1}{2}}$.",
            "answer_type": "boxed",
            "final_answer": r"\frac{1}{2}",
            "_boxed_pos": 640,
        },
        # Group B: 3 rows say "14" vs 1 row says "-10" -> MUST QUARANTINE ALL 4 (NO majority vote!)
        *[
            {
                "source": "synthetic_math",
                "problem": "Find the value of k.",
                "solution": f"Variant {i}. " + ("Working step. " * 40) + r" $\boxed{14}$.",
                "answer_type": "boxed",
                "final_answer": "14",
                "_boxed_pos": 560,
            }
            for i in range(3)
        ],
        {
            "source": "math",
            "problem": "Find the value of k.",
            "solution": "Alt work. " + ("Working step. " * 40) + r" $\boxed{-10}$.",
            "answer_type": "boxed",
            "final_answer": "-10",
            "_boxed_pos": 560,
        },
        # Group C: distinct problems that old norm_strict would falsely merge!
        {
            "source": "synthetic_math",
            "problem": "Rotate $8 - 4i$ by $90^\\circ$.",
            "solution": "Step by step. " * 40 + r" $\boxed{4 + 8i}$.",
            "answer_type": "boxed",
            "final_answer": "4 + 8i",
            "_boxed_pos": 560,
        },
        {
            "source": "synthetic_math",
            "problem": "Rotate $-8 - 4i$ by $90^\\circ$.",
            "solution": "Step by step. " * 40 + r" $\boxed{4 - 8i}$.",
            "answer_type": "boxed",
            "final_answer": "4 - 8i",
            "_boxed_pos": 560,
        },
    ]
    df = pd.DataFrame(rows)
    df_dedup, df_quarantine, stats = deduplicate_and_quarantine(df, set(), set())

    # Group A merged to 1, Group B quarantined (all 4), Group C kept as 2 distinct rows
    assert len(df_dedup) == 3
    assert len(df_quarantine) == 4
    assert stats["equiv_resolved_via_math"] == 1
    assert stats["quarantined_conflict_groups"] == 1
    assert stats["quarantined_rows"] == 4


# ---------------------------------------------------------------------------
# 4. Ranking: source priority must be FINAL tie-breaker
# ---------------------------------------------------------------------------
def test_ranking_prefers_validity_cleanliness_moderate_length_before_source():
    base_mid = "Step " * 200  # ~1000 chars
    short_s = "Step " * 50  # ~250 chars
    long_s = "Step " * 800  # ~4000 chars

    df = pd.DataFrame(
        [
            # High-priority source with rubric artifact + ultra-short
            {"source": "math", "answer_type": "boxed", "solution": "(The full score for this question is 14 points) " + short_s + r" \boxed{1}", "_boxed_pos": 300},
            # Low-priority source, clean, moderate length -> MUST WIN over math rubric/short
            {"source": "aops_forum", "answer_type": "boxed", "solution": base_mid + r" \boxed{1}", "_boxed_pos": len(base_mid) + 1},
            # Same clean/validity as winner, bloated length
            {"source": "math", "answer_type": "boxed", "solution": long_s + r" \boxed{1}", "_boxed_pos": len(long_s) + 1},
        ]
    )
    ranked = sort_ranked(compute_ranking_columns(df))
    assert ranked.iloc[0]["source"] == "aops_forum"

    # When validity, cleanliness, and exact length tie, source_priority decides
    df_tie = pd.DataFrame(
        [
            {"source": "orca_math", "answer_type": "boxed", "solution": base_mid + r" \boxed{2}", "_boxed_pos": len(base_mid) + 1},
            {"source": "math", "answer_type": "boxed", "solution": base_mid + r" \boxed{2}", "_boxed_pos": len(base_mid) + 1},
        ]
    )
    ranked_tie = sort_ranked(compute_ranking_columns(df_tie))
    assert ranked_tie.iloc[0]["source"] == "math"


# ---------------------------------------------------------------------------
# 5. EOS handling, completion-only masking & overlength dropping
# ---------------------------------------------------------------------------
class _DummyTokenizer:
    eos_token_id = 151643
    pad_token_id = 151643

    def __call__(self, text, add_special_tokens=False):
        toks = []
        for part in text.split():
            if part == "<|endoftext|>":
                toks.append(self.eos_token_id)
            else:
                toks.append(abs(hash(part)) % 10000 + 1)
        return {"input_ids": toks}


def test_tokenize_drops_overlength_and_preserves_eos_when_pad_eq_eos():
    pytest.importorskip("torch")
    tok = _DummyTokenizer()
    examples = {
        "prompt": ["p1 p2 p3", "p1 p2 p3 p4 p5 p6"],
        "response": ["r1 r2 <|endoftext|>", "r1 r2 r3 r4 r5 r6 <|endoftext|>"],
    }
    out = tokenize_and_filter_completion_only(
        examples, tok, "prompt", "response", max_seq_length=8, completion_only_loss=True, drop_overlength=True
    )
    # Only the first example fits (3 + 3 = 6 <= 8); second (6 + 7 = 13 > 8) is DROPPED, not truncated
    assert len(out["input_ids"]) == 1
    assert out["input_ids"][0][-1] == tok.eos_token_id
    assert out["labels"][0][:3] == [-100, -100, -100]
    assert out["labels"][0][-1] == tok.eos_token_id

    # Collator pads with pad_token_id == eos_token_id while keeping real trailing EOS unmasked
    collator = CompletionOnlyDataCollator(pad_token_id=tok.pad_token_id, pad_to_multiple_of=8)
    batch = collator([{"input_ids": out["input_ids"][0], "labels": out["labels"][0]}])
    assert batch["input_ids"].shape == (1, 8)
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 1, 1, 1, 0, 0]
    assert batch["labels"][0, 5].item() == tok.eos_token_id  # real EOS kept in loss
    assert batch["labels"][0, 6].item() == -100  # padding masked
    assert batch["labels"][0, 7].item() == -100  # padding masked

    # Missing EOS must raise ValueError
    with pytest.raises(ValueError):
        tokenize_and_filter_completion_only(
            {"prompt": ["p1"], "response": ["r1 r2"]},
            tok,
            "prompt",
            "response",
            max_seq_length=16,
        )


# ---------------------------------------------------------------------------
# 6. Model completeness validation, precision, import order, non-overwrite
# ---------------------------------------------------------------------------
def _write_dummy_safetensors(path: Path, payload_bytes: int = 16, truncate_by: int = 0):
    header = json.dumps({"w": {"dtype": "F16", "shape": [payload_bytes // 2], "data_offsets": [0, payload_bytes]}}).encode()
    raw = struct.pack("<Q", len(header)) + header + (b"\x00" * (payload_bytes - truncate_by))
    path.write_bytes(raw)


def test_validate_local_model_dir(tmp_path: Path):
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    for fn in REQUIRED_MODEL_FILES:
        (model_dir / fn).write_text("{}")

    # Missing weights
    ok, issues = validate_local_model_dir(model_dir, min_total_bytes=0)
    assert not ok and any("missing model weights" in i for i in issues)

    # Truncated safetensors detected
    _write_dummy_safetensors(model_dir / "model.safetensors", payload_bytes=32, truncate_by=8)
    ok, issues = validate_local_model_dir(model_dir, min_total_bytes=0)
    assert not ok and any("size mismatch" in i for i in issues)

    # Valid safetensors passes
    _write_dummy_safetensors(model_dir / "model.safetensors", payload_bytes=32, truncate_by=0)
    ok, issues = validate_local_model_dir(model_dir, min_total_bytes=0)
    assert ok and not issues

    # .incomplete download file fails validation even if weights exist
    dl = model_dir / ".cache" / "huggingface" / "download"
    dl.mkdir(parents=True)
    (dl / "abc.incomplete").write_bytes(b"partial")
    ok, issues = validate_local_model_dir(model_dir, min_total_bytes=0)
    assert not ok and any("incomplete download" in i for i in issues)


def test_precision_warmup_import_order_and_non_overwrite(tmp_path: Path):
    # fp16: false must NOT silently become True
    assert select_precision(cfg_bf16=True, cfg_fp16=False, bf16_supported=False) == (False, False)
    assert select_precision(cfg_bf16=True, cfg_fp16=False, bf16_supported=True) == (True, False)
    assert select_precision(cfg_bf16=False, cfg_fp16=True, bf16_supported=True) == (False, True)

    # Warmup calculation
    assert compute_warmup_steps(1000, 0.05) == 50
    assert compute_warmup_steps(10, 0.05) == 1

    # Unsloth MUST be imported before transformers / datasets / torch in main()
    src = (SCRIPTS_DIR / "03_train_qlora_unsloth.py").read_text()
    idx_unsloth = src.index("from unsloth import FastLanguageModel")
    idx_transformers = src.index("from transformers import Trainer")
    idx_datasets = src.index("from datasets import load_dataset")
    idx_torch = src.index("\n    import torch\n")
    assert idx_unsloth < idx_transformers
    assert idx_unsloth < idx_datasets
    assert idx_unsloth < idx_torch

    # make_run_dir refuses to overwrite an existing explicit run_name
    d1 = make_run_dir(tmp_path, "pilot", run_name="exp1")
    assert d1.exists()
    with pytest.raises(FileExistsError):
        make_run_dir(tmp_path, "pilot", run_name="exp1")


# ---------------------------------------------------------------------------
# 7. Dependency compatibility config, CUDA probe, failure artifacts, pilot yaml
# ---------------------------------------------------------------------------
def test_requirements_unsloth_compatibility_pins():
    req_path = PROJECT_DIR / "requirements-unsloth.txt"
    text = req_path.read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]

    assert any("--extra-index-url https://download.pytorch.org/whl/cu128" in ln for ln in lines)
    assert "torch==2.10.0+cu128" in lines
    assert "triton==3.6.0" in lines
    assert "bitsandbytes==0.49.2" in lines
    assert "transformers==4.57.6" in lines
    assert "unsloth" in lines
    assert "unsloth_zoo" in lines

    # Ensure Transformers 5.x and known-bad Unsloth exclusions cannot be pulled
    assert not any(ln.startswith("transformers>=4.49") for ln in lines)
    assert any(ln.startswith("trl>=") and "!=0.19.0" in ln for ln in lines)
    assert any(ln.startswith("datasets>=") and "<5.0.0" in ln for ln in lines)


def test_probe_cuda_environment_reports_sm120():
    class _Props:
        name = "NVIDIA GeForce RTX 5050 Laptop GPU"
        major = 12
        minor = 0
        total_memory = 8_082_096_128

    class _FakeCuda:
        def __init__(self, archs, avail=True):
            self._archs = archs
            self._avail = avail

        def get_arch_list(self):
            return self._archs

        def is_available(self):
            return self._avail

        def get_device_properties(self, idx):
            assert idx == 0
            return _Props()

        def is_bf16_supported(self):
            return True

    class _FakeVersion:
        cuda = "12.8"

    class _FakeTorch:
        version = _FakeVersion()

        def __init__(self, archs, avail=True):
            self.cuda = _FakeCuda(archs, avail)

    vers = {"torch": "2.10.0+cu128", "triton": "3.6.0", "bitsandbytes": "0.49.2"}
    ok = probe_cuda_environment(torch_mod=_FakeTorch(["sm_90", "sm_120"]), pkg_versions=vers)
    assert ok["cuda_available"] is True
    assert ok["gpu_name"] == "NVIDIA GeForce RTX 5050 Laptop GPU"
    assert ok["cuda_version"] == "12.8"
    assert ok["compute_capability"] == "12.0"
    assert ok["sm_120_supported"] is True
    assert ok["triton_version"] == "3.6.0"
    assert ok["bitsandbytes_version"] == "0.49.2"

    missing = probe_cuda_environment(torch_mod=_FakeTorch(["sm_80", "sm_90"]), pkg_versions=vers)
    assert missing["compute_capability"] == "12.0"
    assert missing["sm_120_supported"] is False


def test_failure_path_artifact_persistence(tmp_path: Path):
    run_dir = tmp_path / "failed_run"
    err = RuntimeError("CUDA out of memory")
    persist_run_artifacts(
        run_dir=run_dir,
        status="failed",
        peak_mem={"max_memory_allocated_gb": 7.82, "max_memory_reserved_gb": 7.99},
        log_history=[{"step": 10, "loss": 1.23}, {"step": 250, "eval_loss": 1.05}],
        error=err,
    )
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "failed"
    assert status["error_type"] == "RuntimeError"
    assert "CUDA out of memory" in status["error_message"]
    assert json.loads((run_dir / "peak_memory_stats.json").read_text())["max_memory_allocated_gb"] == 7.82
    assert len(json.loads((run_dir / "trainer_log_history.json").read_text())) == 2
    assert len(json.loads((run_dir / "eval_summary.json").read_text())["eval_entries"]) == 1
    assert not (run_dir / "train_metrics.json").exists()


def test_pilot_config_group_by_length_disabled_and_approved_values():
    import yaml

    cfg = yaml.safe_load((PROJECT_DIR / "configs" / "qlora_pilot_8gb.yaml").read_text(encoding="utf-8"))
    assert cfg["training"]["group_by_length"] is False
    assert cfg["model"]["max_seq_length"] == 1536
    assert cfg["model"]["load_in_4bit"] is True
    assert cfg["lora"]["r"] == 16
    assert cfg["lora"]["lora_alpha"] == 32
    assert cfg["lora"]["use_gradient_checkpointing"] == "unsloth"
    assert cfg["training"]["per_device_train_batch_size"] == 1
    assert cfg["training"]["per_device_eval_batch_size"] == 1
    assert cfg["training"]["gradient_accumulation_steps"] == 16
    assert cfg["training"]["bf16"] is True
    assert cfg["training"]["fp16"] is False
    assert cfg["training"]["optim"] == "adamw_8bit"
    assert cfg["training"]["learning_rate"] == 1.5e-4
    assert cfg["training"]["lr_scheduler_type"] == "cosine"
    assert cfg["training"]["max_steps"] == 1000
    assert cfg["data"]["drop_overlength"] is True


def test_active_configs_use_portable_relative_paths():
    for name in ("qlora_config.yaml", "qlora_pilot_8gb.yaml", "dora_8gb.yaml", "grpo_8gb.yaml", "grpo_r2_8gb.yaml"):
        text = (PROJECT_DIR / "configs" / name).read_text(encoding="utf-8")
        assert "/home/" not in text, f"Found hardcoded absolute path in configs/{name}"


def test_documented_dataset_edge_cases():
    # These tests document current v2 dataset behavior without modifying existing artifacts:
    # 1. Literal \boxed{None} is currently treated as invalid
    ans, _pos = extract_last_valid_boxed(r"The final answer is $\boxed{None}$.")
    assert ans is None

    # 2. Internal (non-trailing) empty \boxed{} is currently NOT stripped by strip_trailing_empty_boxed
    mid = r"Step 1.\n\[\n\boxed{}\n\]\nHence, we have proven the claim."
    assert r"\boxed{}" in strip_trailing_empty_boxed(mid)

    # 3. Conservative equivalence misses (safe: quarantined rather than falsely merged)
    assert not answers_equivalent("x = 33", "33")
    assert not answers_equivalent("e^2", "exp(2)")
    assert not answers_equivalent("2x", "2*x")

    # 4. Mixed "Show that ... and find ..." without boxed answer classifies as proof
    at, _fa, _p, _s = classify_and_extract(
        "Show that the sum of the roots is 5 and find their product.",
        "Detailed reasoning step. " * 10,
    )
    assert at == "proof"

    # 5. Trailing ellipsis dots are currently stripped by RE_TRAILING_PROSE_PUNCT
    assert norm_math_safe("What is $x=...$") == "what is x="
