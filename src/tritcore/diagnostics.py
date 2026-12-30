"""Training diagnostics tracker for 1.58-bit ternary layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from tritcore.nn.bitlinear import BitLinear


@dataclass
class LayerVitals:
    """Snapshot of diagnostic metrics for a single tracked ``BitLinear`` layer."""

    flip_rate: float = 0.0
    zero_weight_pct: float = 0.0
    act_outlier_ratio: float = 0.0
    dead_neuron_pct: float = 0.0
    grad_norm: float = 0.0


@dataclass
class VitalsSnapshot:
    """Aggregated snapshot emitted by :meth:`TernaryVitalsTracker.snapshot`."""

    step: int
    layers: dict[str, LayerVitals] = field(default_factory=dict)

    @property
    def mean_flip_rate(self) -> float:
        if not self.layers:
            return 0.0
        return sum(v.flip_rate for v in self.layers.values()) / len(self.layers)

    @property
    def mean_zero_weight_pct(self) -> float:
        if not self.layers:
            return 0.0
        return sum(v.zero_weight_pct for v in self.layers.values()) / len(self.layers)


class TernaryVitalsTracker:
    """Track ternary weight flip rates, sparsity, activation outliers, dead neurons, and grad norms."""

    def __init__(self) -> None:
        self._layers: dict[str, BitLinear] = {}
        self._prev_ternary: dict[str, Tensor] = {}
        self._last_flip_rate: dict[str, float] = {}
        self._last_zero_pct: dict[str, float] = {}
        self._last_act_outlier: dict[str, float] = {}
        self._last_dead_neuron_pct: dict[str, float] = {}
        self._last_grad_norm: dict[str, float] = {}
        self._handles: list[Any] = []
        self.step_count: int = 0

    def attach(self, model: nn.Module, *, prefix: str = "") -> None:
        """Attach forward hooks to all ``BitLinear`` submodules in ``model``."""
        self.detach()
        if isinstance(model, BitLinear):
            name = prefix or model.__class__.__name__
            self._register_layer(name, model)
            return

        for name, module in model.named_modules():
            if isinstance(module, BitLinear):
                full_name = f"{prefix}.{name}".strip(".") if prefix else (name or "root")
                self._register_layer(full_name, module)

    def _register_layer(self, name: str, layer: BitLinear) -> None:
        self._layers[name] = layer

        def _hook(_mod: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            if inputs and isinstance(inputs[0], Tensor):
                self.record_activation(name, inputs[0])
            if isinstance(output, Tensor):
                self.record_ffn_activation(name, output)

        self._handles.append(layer.register_forward_hook(_hook))

    def detach(self) -> None:
        """Remove all registered forward hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._layers.clear()

    def record_activation(self, name: str, x: Tensor) -> None:
        """Record activation outlier ratio ``max(|x|) / rms(x)``."""
        with torch.no_grad():
            xf = x.detach().float()
            rms = xf.pow(2).mean().sqrt().clamp(min=1e-8)
            ratio = float((xf.abs().max() / rms).item())
            self._last_act_outlier[name] = ratio

    def record_ffn_activation(self, name: str, h: Tensor) -> None:
        """Record percentage of output channels that are zero across all tokens."""
        with torch.no_grad():
            if h.ndim < 2 or h.numel() == 0:
                self._last_dead_neuron_pct[name] = 0.0
                return
            h_2d = h.detach().reshape(-1, h.shape[-1])
            dead = h_2d.eq(0).all(dim=0)
            self._last_dead_neuron_pct[name] = float(dead.float().mean().item() * 100.0)

    def step(self) -> VitalsSnapshot:
        """Update ternary flip rate, zero-weight %, and grad norm for all attached layers."""
        self.step_count += 1
        with torch.no_grad():
            for name, layer in self._layers.items():
                w_q, _ = layer.get_ternary_weights()
                w_q_cpu = w_q.detach().cpu()

                prev = self._prev_ternary.get(name)
                if prev is not None and prev.shape == w_q_cpu.shape:
                    flip_rate = float(w_q_cpu.ne(prev).float().mean().item())
                else:
                    flip_rate = 0.0
                self._prev_ternary[name] = w_q_cpu.clone()
                self._last_flip_rate[name] = flip_rate
                self._last_zero_pct[name] = float(w_q_cpu.eq(0).float().mean().item() * 100.0)

                if layer.weight.grad is not None:
                    self._last_grad_norm[name] = float(layer.weight.grad.detach().float().norm().item())
                else:
                    self._last_grad_norm[name] = 0.0

        return self.snapshot()

    def snapshot(self) -> VitalsSnapshot:
        """Return the latest :class:`VitalsSnapshot`."""
        names = set(self._layers.keys()) | set(self._last_act_outlier.keys()) | set(self._last_dead_neuron_pct.keys())
        layer_metrics: dict[str, LayerVitals] = {}
        for name in sorted(names):
            layer_metrics[name] = LayerVitals(
                flip_rate=self._last_flip_rate.get(name, 0.0),
                zero_weight_pct=self._last_zero_pct.get(name, 0.0),
                act_outlier_ratio=self._last_act_outlier.get(name, 0.0),
                dead_neuron_pct=self._last_dead_neuron_pct.get(name, 0.0),
                grad_norm=self._last_grad_norm.get(name, 0.0),
            )
        return VitalsSnapshot(step=self.step_count, layers=layer_metrics)

    def summary(self) -> str:
        """Return a human-readable single-table summary of the latest metrics."""
        snap = self.snapshot()
        lines = [f"TernaryVitals step={snap.step} layers={len(snap.layers)}"]
        for name, m in snap.layers.items():
            lines.append(
                f"  {name}: flip={m.flip_rate:.4f} zero={m.zero_weight_pct:.2f}% "
                f"outlier={m.act_outlier_ratio:.2f} dead={m.dead_neuron_pct:.2f}% "
                f"grad_norm={m.grad_norm:.4f}"
            )
        return "\n".join(lines)
