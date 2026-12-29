"""Numerical forward + backward parity tests for all fastsft Triton kernels."""

import pytest
import torch
import torch.nn.functional as F

from fastsft.kernels import (
    HAS_TRITON,
    FusedLoRALinear,
    fast_add_rmsnorm,
    fast_cross_entropy,
    fast_geglu,
    fast_layernorm,
    fast_linear_cross_entropy,
    fast_rmsnorm,
    fast_rope,
    fast_swiglu,
)

requires_cuda_triton = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="CUDA + Triton required",
)


@requires_cuda_triton
@pytest.mark.parametrize("dtype,atol,rtol", [(torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 2e-2)])
@pytest.mark.parametrize("shape", [(4, 128, 768), (2, 64, 1536), (3, 37, 1025)])
def test_rmsnorm_fwd_bwd_parity(dtype, atol, rtol, shape):
    torch.manual_seed(0)
    x_ref = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    w_ref = torch.randn(shape[-1], device="cuda", dtype=dtype, requires_grad=True)
    dy = torch.randn(shape, device="cuda", dtype=dtype)

    y_ref = (x_ref.float() * torch.rsqrt(x_ref.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w_ref.float()).to(dtype)
    y_ref.backward(dy)

    x_tri = x_ref.detach().clone().requires_grad_(True)
    w_tri = w_ref.detach().clone().requires_grad_(True)
    y_tri = fast_rmsnorm(x_tri, w_tri, eps=1e-6, use_triton=True)
    y_tri.backward(dy)

    torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=atol, rtol=rtol)
    # Sum over hundreds of bf16 rows accumulates rounding slightly differently in fp32
    dw_atol = atol if dtype == torch.float32 else 0.15
    dw_rtol = rtol if dtype == torch.float32 else 0.05
    torch.testing.assert_close(w_tri.grad, w_ref.grad, atol=dw_atol, rtol=dw_rtol)


@requires_cuda_triton
@pytest.mark.parametrize("use_dz", [True, False])
@pytest.mark.parametrize("dtype,atol,rtol", [(torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2.5e-2, 2.5e-2)])
@pytest.mark.parametrize("shape", [(4, 128, 1536), (3, 37, 1025)])
def test_add_rmsnorm_fwd_bwd_parity(use_dz, dtype, atol, rtol, shape):
    torch.manual_seed(14)
    x_ref = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    r_ref = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    w_ref = torch.randn(shape[-1], device="cuda", dtype=dtype, requires_grad=True)
    dy = torch.randn(shape, device="cuda", dtype=dtype)
    dz = torch.randn(shape, device="cuda", dtype=dtype) if use_dz else None

    z_ref = x_ref + r_ref
    zf = z_ref.float()
    y_ref = (zf * torch.rsqrt(zf.pow(2).mean(-1, keepdim=True) + 1e-6) * w_ref.float()).to(dtype)
    loss_ref = (y_ref * dy).sum() + ((z_ref * dz).sum() if use_dz else 0.0)
    loss_ref.backward()

    x_tri = x_ref.detach().clone().requires_grad_(True)
    r_tri = r_ref.detach().clone().requires_grad_(True)
    w_tri = w_ref.detach().clone().requires_grad_(True)
    y_tri, z_tri = fast_add_rmsnorm(x_tri, r_tri, w_tri, eps=1e-6, use_triton=True)
    loss_tri = (y_tri * dy).sum() + ((z_tri * dz).sum() if use_dz else 0.0)
    loss_tri.backward()

    torch.testing.assert_close(z_tri, z_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(r_tri.grad, r_ref.grad, atol=atol, rtol=rtol)
    dw_atol = atol if dtype == torch.float32 else 0.25
    dw_rtol = rtol if dtype == torch.float32 else 0.08
    torch.testing.assert_close(w_tri.grad, w_ref.grad, atol=dw_atol, rtol=dw_rtol)


@requires_cuda_triton
@pytest.mark.parametrize("mode", ["fused_recompute", "fused_cache"])
@pytest.mark.parametrize("dtype,atol,rtol", [(torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 2e-2)])
def test_swiglu_fwd_bwd_parity(mode, dtype, atol, rtol):
    torch.manual_seed(1)
    shape = (4, 128, 1024)
    g_ref = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    u_ref = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    dy = torch.randn(shape, device="cuda", dtype=dtype)

    y_ref = F.silu(g_ref) * u_ref
    y_ref.backward(dy)

    g_tri = g_ref.detach().clone().requires_grad_(True)
    u_tri = u_ref.detach().clone().requires_grad_(True)
    y_tri = fast_swiglu(g_tri, u_tri, mode=mode, use_triton=True)
    y_tri.backward(dy)

    torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(g_tri.grad, g_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(u_tri.grad, u_ref.grad, atol=atol, rtol=rtol)


@requires_cuda_triton
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("dtype,atol,rtol", [(torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 2e-2)])
def test_rope_fwd_bwd_gqa_parity(inplace, dtype, atol, rtol):
    torch.manual_seed(2)
    B, HQ, HK, S, D = 2, 8, 2, 64, 64
    q_base = torch.randn((B, HQ, S, D), device="cuda", dtype=dtype)
    k_base = torch.randn((B, HK, S, D), device="cuda", dtype=dtype)
    cos = torch.randn((S, D // 2), device="cuda", dtype=dtype)
    sin = torch.randn((S, D // 2), device="cuda", dtype=dtype)
    dq_out = torch.randn_like(q_base)
    dk_out = torch.randn_like(k_base)

    q_ref = q_base.clone().requires_grad_(True)
    k_ref = k_base.clone().requires_grad_(True)
    qr, kr = fast_rope(q_ref, k_ref, cos, sin, inplace=False, use_triton=False)
    (qr * dq_out).sum().add((kr * dk_out).sum()).backward()

    # Use non-leaf clones for inplace safety (mirrors real q_proj/k_proj outputs)
    q_tri = (q_base.clone().requires_grad_(True))
    k_tri = (k_base.clone().requires_grad_(True))
    q_in = q_tri * 1.0 if inplace else q_tri
    k_in = k_tri * 1.0 if inplace else k_tri
    qt, kt = fast_rope(q_in, k_in, cos, sin, inplace=inplace, use_triton=True)
    (qt * dq_out).sum().add((kt * dk_out).sum()).backward()

    torch.testing.assert_close(qt, qr, atol=atol, rtol=rtol)
    torch.testing.assert_close(kt, kr, atol=atol, rtol=rtol)
    g_atol = atol if dtype == torch.float32 else 0.04
    g_rtol = rtol if dtype == torch.float32 else 0.04
    torch.testing.assert_close(q_tri.grad, q_ref.grad, atol=g_atol, rtol=g_rtol)
    torch.testing.assert_close(k_tri.grad, k_ref.grad, atol=g_atol, rtol=g_rtol)


@requires_cuda_triton
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("dtype,atol,rtol", [(torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 2e-2)])
def test_layernorm_fwd_bwd_parity(has_bias, dtype, atol, rtol):
    torch.manual_seed(10)
    shape = (4, 128, 769)  # non-power-of-two tests boundary masking
    x_ref = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    w_ref = torch.randn(shape[-1], device="cuda", dtype=dtype, requires_grad=True)
    b_ref = torch.randn(shape[-1], device="cuda", dtype=dtype, requires_grad=True) if has_bias else None
    dy = torch.randn(shape, device="cuda", dtype=dtype)

    y_ref = F.layer_norm(x_ref.float(), (shape[-1],), w_ref.float(), b_ref.float() if has_bias else None, 1e-5).to(dtype)
    y_ref.backward(dy)

    x_tri = x_ref.detach().clone().requires_grad_(True)
    w_tri = w_ref.detach().clone().requires_grad_(True)
    b_tri = b_ref.detach().clone().requires_grad_(True) if has_bias else None
    y_tri = fast_layernorm(x_tri, w_tri, b_tri, eps=1e-5, use_triton=True)
    y_tri.backward(dy)

    torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=atol, rtol=rtol)
    g_atol = atol if dtype == torch.float32 else 0.15
    g_rtol = rtol if dtype == torch.float32 else 0.05
    torch.testing.assert_close(w_tri.grad, w_ref.grad, atol=g_atol, rtol=g_rtol)
    if has_bias:
        torch.testing.assert_close(b_tri.grad, b_ref.grad, atol=g_atol, rtol=g_rtol)


@requires_cuda_triton
@pytest.mark.parametrize("mode", ["fused_recompute", "fused_cache"])
@pytest.mark.parametrize("dtype,atol,rtol", [(torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 2e-2)])
def test_geglu_fwd_bwd_parity(mode, dtype, atol, rtol):
    torch.manual_seed(11)
    shape = (4, 128, 1024)
    g_ref = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    u_ref = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    dy = torch.randn(shape, device="cuda", dtype=dtype)

    y_ref = F.gelu(g_ref.float(), approximate="tanh").to(dtype) * u_ref
    y_ref.backward(dy)

    g_tri = g_ref.detach().clone().requires_grad_(True)
    u_tri = u_ref.detach().clone().requires_grad_(True)
    y_tri = fast_geglu(g_tri, u_tri, mode=mode, use_triton=True)
    y_tri.backward(dy)

    torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(g_tri.grad, g_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(u_tri.grad, u_ref.grad, atol=atol, rtol=rtol)


@requires_cuda_triton
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("softcap", [0.0, 30.0])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
@pytest.mark.parametrize("dtype,atol,rtol", [(torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 2e-2)])
def test_cross_entropy_fwd_bwd_parity(inplace, softcap, label_smoothing, dtype, atol, rtol):
    torch.manual_seed(3)
    B, T, V = 2, 64, 5003  # prime vocab size tests boundary masking!
    logits_base = torch.randn((B, T, V), device="cuda", dtype=dtype)
    targets = torch.randint(0, V, (B, T), device="cuda")
    targets[:, :20] = -100  # completion-only masking

    l_ref = logits_base.clone().requires_grad_(True)
    loss_ref = fast_cross_entropy(l_ref, targets, ignore_index=-100, softcap=softcap, label_smoothing=label_smoothing, use_triton=False)
    loss_ref.backward()

    l_tri = logits_base.clone().requires_grad_(True)
    loss_tri = fast_cross_entropy(l_tri, targets, ignore_index=-100, softcap=softcap, label_smoothing=label_smoothing, inplace=inplace, use_triton=True)
    loss_tri.backward()

    torch.testing.assert_close(loss_tri, loss_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(l_tri.grad, l_ref.grad, atol=atol, rtol=rtol)


@requires_cuda_triton
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("softcap", [0.0, 30.0])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
def test_cross_entropy_2d_chunked_large_vocab_parity(inplace, softcap, label_smoothing):
    """Explicitly exercise the 2D-parallel chunked kernel path (V > 32768)."""
    torch.manual_seed(21)
    B, T, V = 2, 16, 40003  # prime vocab > 32768 tests partial last 8192 chunk
    logits_base = torch.randn((B, T, V), device="cuda", dtype=torch.bfloat16)
    targets = torch.randint(0, V, (B, T), device="cuda")
    targets[:, :5] = -100

    l_ref = logits_base.clone().requires_grad_(True)
    loss_ref = fast_cross_entropy(l_ref, targets, ignore_index=-100, softcap=softcap, label_smoothing=label_smoothing, use_triton=False)
    loss_ref.backward()

    l_tri = logits_base.clone().requires_grad_(True)
    loss_tri = fast_cross_entropy(l_tri, targets, ignore_index=-100, softcap=softcap, label_smoothing=label_smoothing, inplace=inplace, use_triton=True)
    loss_tri.backward()

    torch.testing.assert_close(loss_tri, loss_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(l_tri.grad, l_ref.grad, atol=2e-2, rtol=2e-2)


@requires_cuda_triton
@pytest.mark.parametrize("recompute_logits", [True, False])
@pytest.mark.parametrize("softcap", [0.0, 30.0])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
def test_linear_cross_entropy_chunked_parity(recompute_logits, softcap, label_smoothing):
    torch.manual_seed(4)
    B, T, D, V = 2, 128, 256, 4099
    h_base = torch.randn((B, T, D), device="cuda", dtype=torch.float32) * 0.2
    w_base = torch.randn((V, D), device="cuda", dtype=torch.float32) * 0.2
    targets = torch.randint(0, V, (B, T), device="cuda")
    targets[0, :64] = -100  # whole first chunk fully masked tests fast-skip!

    h_ref = h_base.clone().requires_grad_(True)
    w_ref = w_base.clone().requires_grad_(True)
    logits_ref = h_ref @ w_ref.t()
    loss_ref = fast_cross_entropy(logits_ref, targets, ignore_index=-100, softcap=softcap, label_smoothing=label_smoothing, use_triton=False)
    loss_ref.backward()

    h_tri = h_base.clone().requires_grad_(True)
    w_tri = w_base.clone().requires_grad_(True)
    loss_tri = fast_linear_cross_entropy(
        h_tri, w_tri, targets, ignore_index=-100, chunk_size=64, softcap=softcap,
        label_smoothing=label_smoothing, recompute_logits=recompute_logits, use_triton=True,
    )
    loss_tri.backward()

    torch.testing.assert_close(loss_tri, loss_ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(h_tri.grad, h_ref.grad, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(w_tri.grad, w_ref.grad, atol=1e-5, rtol=1e-4)


@requires_cuda_triton
def test_cross_entropy_all_ignored_returns_zero():
    h = torch.randn((2, 16, 64), device="cuda", dtype=torch.float32, requires_grad=True)
    w = torch.randn((128, 64), device="cuda", dtype=torch.float32, requires_grad=True)
    t = torch.full((2, 16), -100, device="cuda", dtype=torch.long)
    loss = fast_linear_cross_entropy(h, w, t, chunk_size=8)
    assert loss.item() == 0.0
    loss.backward()


@pytest.mark.parametrize("fused", [True, False])
def test_fused_lora_linear_parity_and_merge(fused):
    torch.manual_seed(5)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = torch.nn.Linear(64, 128, bias=True, device=device, dtype=torch.float32)
    lora = FusedLoRALinear(base, r=8, alpha=16, fused=fused)
    with torch.no_grad():
        lora.lora_B.normal_(std=0.02)

    x_ref = torch.randn((3, 16, 64), device=device, requires_grad=True)
    a_ref = lora.lora_A.detach().clone().requires_grad_(True)
    b_ref = lora.lora_B.detach().clone().requires_grad_(True)
    y_ref = F.linear(x_ref, base.weight.detach(), base.bias.detach()) + 2.0 * F.linear(F.linear(x_ref, a_ref), b_ref)
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)

    x_l = x_ref.detach().clone().requires_grad_(True)
    y_l = lora(x_l)
    y_l.backward(dy)

    torch.testing.assert_close(y_l, y_ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(x_l.grad, x_ref.grad, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(lora.lora_A.grad, a_ref.grad, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(lora.lora_B.grad, b_ref.grad, atol=1e-5, rtol=1e-4)

    merged = lora.merge_to_linear()
    with torch.no_grad():
        y_m = merged(x_ref.detach())
    torch.testing.assert_close(y_m, y_ref.detach(), atol=1e-5, rtol=1e-4)
