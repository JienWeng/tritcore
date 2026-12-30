"""Tests for BitLinear QAT autograd, analytical RMSNorm backward, diagnostics, and Triton QAT."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from tritcore.diagnostics import TernaryVitalsTracker
from tritcore.kernels.ref_ops import bitlinear_ste_ref, rmsnorm_ref
from tritcore.kernels.triton_qat import fused_bitlinear_qat, has_triton
from tritcore.nn.bitlinear import BitLinear


@pytest.mark.parametrize("subln", [True, False])
@pytest.mark.parametrize("use_bias", [True, False])
@pytest.mark.parametrize("group_size", [None, 64])
@pytest.mark.parametrize("shape", [(13, 37), (16, 128)])
def test_fused_bitlinear_qat_matches_ste_ref(
    subln: bool,
    use_bias: bool,
    group_size: int | None,
    shape: tuple[int, int],
) -> None:
    torch.manual_seed(11)
    m, k = shape
    x_ref = torch.randn(3, 5, k, dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn(m, k, dtype=torch.float32, requires_grad=True)
    sw_ref = torch.randn(k, dtype=torch.float32, requires_grad=True) if subln else None
    b_ref = torch.randn(m, dtype=torch.float32, requires_grad=True) if use_bias else None

    x_op = x_ref.detach().clone().requires_grad_(True)
    w_op = w_ref.detach().clone().requires_grad_(True)
    sw_op = None if sw_ref is None else sw_ref.detach().clone().requires_grad_(True)
    b_op = None if b_ref is None else b_ref.detach().clone().requires_grad_(True)

    y_ref = bitlinear_ste_ref(x_ref, w_ref, subln_weight=sw_ref, bias=b_ref, subln=subln, group_size=group_size)
    y_op = fused_bitlinear_qat(x_op, w_op, subln_weight=sw_op, bias=b_op, subln=subln, group_size=group_size)
    assert torch.allclose(y_op, y_ref, atol=1e-5, rtol=1e-5)

    gy = torch.randn_like(y_ref)
    y_ref.backward(gy)
    y_op.backward(gy)

    assert x_op.grad is not None and x_ref.grad is not None
    assert w_op.grad is not None and w_ref.grad is not None
    assert torch.allclose(x_op.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_op.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
    if subln:
        assert sw_op is not None and sw_ref is not None
        assert sw_op.grad is not None and sw_ref.grad is not None
        assert torch.allclose(sw_op.grad, sw_ref.grad, atol=1e-5, rtol=1e-5)
    if use_bias:
        assert b_op is not None and b_ref is not None
        assert b_op.grad is not None and b_ref.grad is not None
        assert torch.allclose(b_op.grad, b_ref.grad, atol=1e-5, rtol=1e-5)


def test_analytical_rmsnorm_backward_matches_autograd() -> None:
    torch.manual_seed(17)
    x = torch.randn(7, 37, dtype=torch.float32, requires_grad=True)
    w = torch.randn(37, dtype=torch.float32, requires_grad=True)
    eps = 1e-6
    y = rmsnorm_ref(x, w, eps=eps)
    gy = torch.randn_like(y)
    dx_auto, dw_auto = torch.autograd.grad(y, (x, w), gy)

    inv_rms = torch.rsqrt(x.detach().pow(2).mean(dim=-1, keepdim=True) + eps)
    u = gy * w.detach()
    mean_ux = (u * x.detach()).mean(dim=-1, keepdim=True)
    dx_ana = inv_rms * (u - x.detach() * inv_rms.pow(2) * mean_ux)
    dw_ana = (gy * x.detach() * inv_rms).sum(dim=0)

    assert torch.allclose(dx_ana, dx_auto, atol=1e-6, rtol=1e-5)
    assert torch.allclose(dw_ana, dw_auto, atol=1e-6, rtol=1e-5)


def test_two_layer_bitlinear_mlp_overfit_one_batch() -> None:
    torch.manual_seed(42)
    model = nn.Sequential(
        BitLinear(32, 64, bias=True, mode="ste_ref", subln=True),
        nn.GELU(),
        BitLinear(64, 16, bias=True, mode="ste_ref", subln=True),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-2)
    x = torch.randn(16, 32)
    target = torch.randn(16, 16)

    loss_val = float("inf")
    for _ in range(250):
        opt.zero_grad()
        pred = model(x)
        loss = (pred - target).pow(2).mean()
        loss.backward()
        opt.step()
        loss_val = float(loss.item())

    assert loss_val < 0.05, f"Expected overfit loss < 0.05, got {loss_val}"


def test_bitlinear_fp32_master_weight_guard() -> None:
    layer = BitLinear(16, 8, mode="auto", subln=True)
    x = torch.randn(2, 16, dtype=torch.float32)

    layer.half()
    with pytest.raises(RuntimeError, match="float32"):
        layer(x)

    layer.to(torch.bfloat16)
    with pytest.raises(RuntimeError, match="float32"):
        layer(x)

    # bf16 mode explicitly permits non-FP32 master weights.
    layer_bf16 = BitLinear(16, 8, mode="bf16", subln=True).to(torch.bfloat16)
    out = layer_bf16(x.to(torch.bfloat16))
    assert out.shape == (2, 8)


def test_ternary_vitals_tracker_sanity() -> None:
    torch.manual_seed(5)
    model = nn.Sequential(
        BitLinear(16, 32, mode="ste_ref", subln=True),
        nn.ReLU(),
        BitLinear(32, 8, mode="ste_ref", subln=True),
    )
    tracker = TernaryVitalsTracker()
    tracker.attach(model)

    x = torch.randn(4, 16)
    y = model(x)
    y.pow(2).mean().backward()
    snap1 = tracker.step()
    assert snap1.step == 1
    assert len(snap1.layers) == 2
    assert snap1.mean_flip_rate == 0.0
    for lv in snap1.layers.values():
        assert 0.0 <= lv.zero_weight_pct <= 100.0
        assert lv.act_outlier_ratio > 0.0
        assert 0.0 <= lv.dead_neuron_pct <= 100.0
        assert lv.grad_norm > 0.0

    # Perturb weights significantly so flip rate becomes > 0.
    with torch.no_grad():
        model[0].weight.add_(torch.randn_like(model[0].weight) * 2.0)  # type: ignore[operator]
    model.zero_grad()
    model(x).sum().backward()
    snap2 = tracker.step()
    assert snap2.step == 2
    assert snap2.layers["0"].flip_rate > 0.0
    assert "TernaryVitals step=2" in tracker.summary()
    tracker.detach()


@pytest.mark.skipif(not torch.cuda.is_available() or not has_triton(), reason="CUDA + Triton required")
def test_cuda_triton_qat_parity_and_torch_compile() -> None:
    torch.manual_seed(0)
    x_ref = torch.randn(8, 13, 128, device="cuda", dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn(256, 128, device="cuda", dtype=torch.float32, requires_grad=True)
    sw_ref = torch.randn(128, device="cuda", dtype=torch.float32, requires_grad=True)
    b_ref = torch.randn(256, device="cuda", dtype=torch.float32, requires_grad=True)

    x_tri = x_ref.detach().clone().requires_grad_(True)
    w_tri = w_ref.detach().clone().requires_grad_(True)
    sw_tri = sw_ref.detach().clone().requires_grad_(True)
    b_tri = b_ref.detach().clone().requires_grad_(True)

    y_ref = bitlinear_ste_ref(x_ref, w_ref, subln_weight=sw_ref, bias=b_ref, subln=True)
    y_tri = fused_bitlinear_qat(x_tri, w_tri, subln_weight=sw_tri, bias=b_tri, subln=True)
    assert torch.allclose(y_tri, y_ref, atol=1e-3, rtol=1e-3)

    gy = torch.randn_like(y_ref)
    y_ref.backward(gy)
    y_tri.backward(gy)
    assert torch.allclose(x_tri.grad, x_ref.grad, atol=1e-3, rtol=1e-3)  # type: ignore[arg-type]
    assert torch.allclose(w_tri.grad, w_ref.grad, atol=1e-3, rtol=1e-3)  # type: ignore[arg-type]
    assert torch.allclose(sw_tri.grad, sw_ref.grad, atol=1e-3, rtol=1e-3)  # type: ignore[arg-type]
    assert torch.allclose(b_tri.grad, b_ref.grad, atol=1e-3, rtol=1e-3)  # type: ignore[arg-type]

    compiled = torch.compile(fused_bitlinear_qat, fullgraph=True)
    y_c = compiled(x_tri.detach(), w_tri.detach(), sw_tri.detach(), b_tri.detach(), True, None, 1e-6)
    assert torch.allclose(y_c, y_tri.detach(), atol=1e-4, rtol=1e-4)
