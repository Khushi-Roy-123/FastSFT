"""End-to-end tests for configs, memory estimator, packing, patching, and SFTTrainer."""

import pytest
import torch

from examples.custom_llama import CustomDecoderLM, CustomLMConfig
from fastsft import (
    PROFILES,
    CompletionOnlyCollator,
    ModelSpec,
    SequencePacker,
    SFTTrainer,
    TrainConfig,
    estimate_memory,
    get_profile,
    patch_model,
    recommend_profile,
)
from fastsft.models import merge_lora_weights


def test_profiles_validate_and_overrides():
    for name in PROFILES:
        cfg = get_profile(name)
        cfg.validate()
    custom = get_profile("balanced", ce_chunk_size=256, lora_r=8, lora_alpha=16)
    assert custom.ce_chunk_size == 256 and custom.lora_r == 8
    with pytest.raises(ValueError):
        get_profile("balanced", ce_chunk_size=0)


def test_memory_estimator_monotonic_across_profiles():
    kwargs = dict(total_params=1_500_000_000, hidden_size=1536, num_layers=28, vocab_size=151936, seq_len=1024, batch_size=4)
    e_speed = estimate_memory(**kwargs, config=get_profile("max_speed"))
    e_bal = estimate_memory(**kwargs, config=get_profile("balanced"))
    e_low = estimate_memory(**kwargs, config=get_profile("low_vram"))
    e_ext = estimate_memory(**kwargs, config=get_profile("extreme_vram"))

    assert e_speed.peak_total_gb > e_bal.peak_total_gb > e_low.peak_total_gb > e_ext.peak_total_gb
    assert e_bal.logits_saved_gb > 2.0  # chunked CE saves >2 GB for large vocab!

    rec_tight = recommend_profile(**{**kwargs, "batch_size": 8, "seq_len": 2048}, vram_budget_gb=8.0)
    assert rec_tight.name in ("low_vram", "extreme_vram")
    rec_large = recommend_profile(**kwargs, vram_budget_gb=80.0)
    assert rec_large.name == "max_speed"


def test_completion_collator_and_sequence_packer():
    exs = [
        {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]},
        {"input_ids": [5, 6, 7], "labels": [-100, 6, 7]},
        {"input_ids": [8, 9, 10, 11], "labels": [-100, 9, 10, 11]},
    ]
    packer = SequencePacker(max_seq_len=8, pad_token_id=4)
    packed = packer.pack(exs)
    assert len(packed) == 2
    assert packed[0]["input_ids"] == [1, 2, 3, 4, 5, 6, 7]
    # First label token of second concatenated example must be masked!
    assert packed[0]["labels"] == [-100, -100, 3, 4, -100, 6, 7]
    # Document IDs and reset RoPE position IDs must separate packed documents
    assert packed[0]["doc_ids"] == [0, 0, 0, 0, 1, 1, 1]
    assert packed[0]["position_ids"] == [0, 1, 2, 3, 0, 1, 2]
    eff = SequencePacker.packing_efficiency(exs, packed, max_seq_len=8)
    assert 0.65 < eff <= 1.0

    # pad_token_id == eos_token_id (4) keeps real token 4 unmasked in labels
    col = CompletionOnlyCollator(pad_token_id=4, pad_to_multiple_of=8)
    batch = col([packed[0]])
    assert batch["input_ids"].shape == (1, 8)
    assert batch["labels"][0, 3].item() == 4
    assert batch["labels"][0, 7].item() == -100
    assert batch["doc_ids"][0].tolist() == [0, 0, 0, 0, 1, 1, 1, -1]
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 1, 1, 1, 1, 0]


def test_packed_attention_zero_cross_document_leakage():
    """Mutating document 0 tokens MUST NOT change document 1 logits."""
    torch.manual_seed(7)
    mcfg = CustomLMConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=32,
    )
    model = CustomDecoderLM(mcfg).eval()
    ids_a = torch.tensor([[10, 11, 12, 13, 20, 21, 22, 23]], dtype=torch.long)
    ids_b = torch.tensor([[99, 88, 77, 66, 20, 21, 22, 23]], dtype=torch.long)  # doc 0 completely changed
    doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.long)
    pos_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=torch.long)

    with torch.no_grad():
        out_a = model(ids_a, doc_ids=doc_ids, position_ids=pos_ids)
        out_b = model(ids_b, doc_ids=doc_ids, position_ids=pos_ids)
        # Doc 1 outputs must be strictly identical
        torch.testing.assert_close(out_a[:, 4:, :], out_b[:, 4:, :], atol=1e-6, rtol=1e-6)
        # Doc 0 outputs must differ
        assert not torch.allclose(out_a[:, :4, :], out_b[:, :4, :])


def test_patch_model_detects_layernorm_and_geglu():
    class _GeGLUMLP(torch.nn.Module):
        def __init__(self, d=32, i=64):
            super().__init__()
            self.gate_proj = torch.nn.Linear(d, i, bias=False)
            self.up_proj = torch.nn.Linear(d, i, bias=False)
            self.down_proj = torch.nn.Linear(i, d, bias=False)

        def forward(self, x):
            return self.down_proj(torch.nn.functional.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))

    class _Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = torch.nn.LayerNorm(32)
            self.mlp = _GeGLUMLP(32, 64)

        def forward(self, x):
            return self.mlp(self.ln(x))

    toy = _Toy()
    cfg = get_profile("balanced", use_triton=False, lora_r=4, lora_alpha=8)
    _, rep = patch_model(toy, cfg)
    assert rep.layernorm_patched == 1
    assert rep.geglu_patched == 1
    assert rep.lora_patched == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_custom_llama_patch_train_converges_and_merge():
    torch.manual_seed(42)
    mcfg = CustomLMConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=64,
        use_fast_rope=True,
        rope_inplace=True,
    )
    model = CustomDecoderLM(mcfg).cuda()
    trade = get_profile("balanced", ce_chunk_size=16, lora_r=8, lora_alpha=16, checkpoint_every_n=2)
    model, report = patch_model(model, trade, spec=ModelSpec(layers_attr="layers"))

    assert report.rmsnorm_patched == 9  # 4 * 2 + final norm
    assert report.swiglu_patched == 4
    assert report.lora_patched == 4 * 7
    assert report.checkpointed_layers == 2
    assert 0 < report.trainable_params < report.total_params

    # Fixed repeating synthetic sequence -> loss must decrease sharply
    seq = torch.randint(0, 256, (2, 32), device="cuda")
    labels = seq.clone()
    labels[:, :8] = -100
    batch = {"input_ids": seq, "labels": labels, "attention_mask": torch.ones_like(seq)}

    trainer = SFTTrainer(
        model,
        tradeoff=trade,
        train_cfg=TrainConfig(max_steps=20, learning_rate=5e-3, warmup_steps=2, log_every=10),
        patch=False,
    )
    res = trainer.train([batch])
    assert res.losses[-1] < res.losses[0] * 0.65

    merged = merge_lora_weights(model)
    assert merged == 4 * 7
    with torch.no_grad():
        out = model(seq)
    assert out.shape == (2, 32, 256)
