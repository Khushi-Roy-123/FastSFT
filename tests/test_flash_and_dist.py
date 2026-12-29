"""Tests for Triton FlashAttention-2 varlen kernel and DDP/FSDP distributed wrapper."""

import pytest
import torch

from examples.custom_llama import CustomDecoderLM, CustomLMConfig
from fastsft.distributed import (
    DistributedConfig,
    get_rank,
    get_world_size,
    is_main_process,
    make_distributed_sampler,
    no_sync_context,
    wrap_model_distributed,
)
from fastsft.kernels import HAS_TRITON, doc_ids_to_cu_seqlens, fast_flash_varlen_attn

requires_cuda_triton = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="CUDA + Triton required",
)


def test_doc_ids_to_cu_seqlens():
    doc_ids = torch.tensor([[0, 0, 0, 1, 1, 2, 2, 2, 2, -1, -1]], dtype=torch.long)
    cu, max_s = doc_ids_to_cu_seqlens(doc_ids)
    assert cu.tolist() == [0, 3, 5, 9]
    assert max_s == 4


@requires_cuda_triton
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("h_q,h_kv", [(8, 8), (8, 2)])  # MHA + GQA
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype,atol,rtol", [(torch.float32, 1e-4, 1e-3), (torch.bfloat16, 2.5e-2, 2.5e-2)])
def test_flash_varlen_fwd_bwd_parity(causal, h_q, h_kv, head_dim, dtype, atol, rtol):
    torch.manual_seed(123)
    # Mix of short, unaligned, and multi-tile document lengths
    cu = torch.tensor([0, 37, 130, 194, 323], device="cuda", dtype=torch.int32)
    T = int(cu[-1].item())

    q_base = torch.randn((T, h_q, head_dim), device="cuda", dtype=dtype) * 0.5
    k_base = torch.randn((T, h_kv, head_dim), device="cuda", dtype=dtype) * 0.5
    v_base = torch.randn((T, h_kv, head_dim), device="cuda", dtype=dtype) * 0.5
    do = torch.randn_like(q_base)

    # Exact per-document SDPA reference
    q_ref = q_base.clone().requires_grad_(True)
    k_ref = k_base.clone().requires_grad_(True)
    v_ref = v_base.clone().requires_grad_(True)
    o_ref = fast_flash_varlen_attn(q_ref, k_ref, v_ref, cu, causal=causal, use_triton=False)
    o_ref.backward(do)

    # Custom Triton FlashAttention-2 varlen
    q_tri = q_base.clone().requires_grad_(True)
    k_tri = k_base.clone().requires_grad_(True)
    v_tri = v_base.clone().requires_grad_(True)
    o_tri = fast_flash_varlen_attn(q_tri, k_tri, v_tri, cu, causal=causal, use_triton=True)
    o_tri.backward(do)

    torch.testing.assert_close(o_tri, o_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(q_tri.grad, q_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(k_tri.grad, k_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(v_tri.grad, v_ref.grad, atol=atol, rtol=rtol)


@requires_cuda_triton
def test_custom_lm_flash_varlen_zero_cross_doc_leakage():
    torch.manual_seed(9)
    mcfg = CustomLMConfig(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=128,
        use_flash_varlen=True,
    )
    model = CustomDecoderLM(mcfg).cuda().to(torch.bfloat16).eval()
    # Two packed documents: doc 0 = 40 tokens, doc 1 = 35 tokens
    ids_a = torch.randint(0, 128, (1, 75), device="cuda")
    ids_b = ids_a.clone()
    ids_b[:, :40] = torch.randint(0, 128, (1, 40), device="cuda")  # completely change doc 0
    doc_ids = torch.tensor([[0] * 40 + [1] * 35], device="cuda", dtype=torch.long)
    pos_ids = torch.tensor([list(range(40)) + list(range(35))], device="cuda", dtype=torch.long)

    with torch.no_grad():
        out_a = model(ids_a, doc_ids=doc_ids, position_ids=pos_ids)
        out_b = model(ids_b, doc_ids=doc_ids, position_ids=pos_ids)
        torch.testing.assert_close(out_a[:, 40:, :], out_b[:, 40:, :], atol=1e-3, rtol=1e-3)
        assert not torch.allclose(out_a[:, :40, :], out_b[:, :40, :])


def test_distributed_config_and_single_rank_safety():
    for strat in ("none", "ddp", "fsdp"):
        DistributedConfig(strategy=strat).validate()
    with pytest.raises(ValueError):
        DistributedConfig(strategy="invalid").validate()
    with pytest.raises(ValueError):
        DistributedConfig(strategy="fsdp", sharding_strategy="bad").validate()

    # Non-distributed launch stays cleanly single-rank
    assert get_rank() == 0
    assert get_world_size() == 1
    assert is_main_process() is True

    toy = torch.nn.Linear(16, 16)
    wrapped = wrap_model_distributed(toy, DistributedConfig(strategy="none"))
    assert wrapped is toy
    assert make_distributed_sampler(torch.utils.data.TensorDataset(torch.zeros(4, 2))) is None
    with no_sync_context(toy, should_sync=False):
        pass


def _ddp_gloo_worker(rank: int, world_size: int, port: int, out_dir: str) -> None:
    import os

    from fastsft import SFTTrainer, TrainConfig, cleanup_distributed, get_profile

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    mcfg = CustomLMConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_layers=2, num_heads=2, num_kv_heads=1, max_seq_len=16,
    )
    torch.manual_seed(0)
    model = CustomDecoderLM(mcfg)
    trade = get_profile(
        "balanced", use_triton=False, mixed_precision="fp32",
        ce_mode="eager", lora_r=4, lora_alpha=8,
    )
    torch.manual_seed(100 + rank)
    ids = torch.randint(0, 64, (2, 16))
    batch = {"input_ids": ids, "labels": ids.clone(), "attention_mask": torch.ones_like(ids)}

    trainer = SFTTrainer(
        model,
        tradeoff=trade,
        train_cfg=TrainConfig(max_steps=3, grad_accum_steps=2, warmup_steps=1, log_every=10, output_dir=out_dir),
        distributed=DistributedConfig(strategy="ddp", backend="gloo", mixed_precision="fp32"),
    )
    res = trainer.train([batch])
    assert res.steps == 3
    cleanup_distributed()


def test_ddp_two_rank_gloo_end_to_end(tmp_path):
    """Verify DDP wrapping, no_sync grad-accum, and rank-0-only checkpointing across 2 real ranks."""
    import socket

    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    mp.spawn(_ddp_gloo_worker, args=(2, port, str(tmp_path / "ddp_run")), nprocs=2, join=True)
    assert (tmp_path / "ddp_run" / "checkpoint_final.pt").is_file()
    assert (tmp_path / "ddp_run" / "metrics.jsonl").is_file()
    # Rank 0 only -> exactly 3 lines (one per step), not 6!
    lines = (tmp_path / "ddp_run" / "metrics.jsonl").read_text().strip().splitlines()
    assert len(lines) == 3
