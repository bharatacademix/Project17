"""Utility functions for reproducibility, profiling, FLOPs/MACs, and statistics."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_mps: bool = True) -> torch.device:
    """Select the best available compute device (CUDA -> MPS -> CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def estimate_macs_and_flops(
    model: nn.Module, input_size: Tuple[int, int, int, int] = (1, 3, 224, 224)
) -> Tuple[float, float]:
    """Compute exact Conv2d + Linear MACs (in G) and FLOPs (2*MACs, in G) via hooks."""
    total_macs = [0]
    hooks = []

    def conv_hook(mod: nn.Conv2d, _inp: Any, out: torch.Tensor) -> None:
        _, c_out, h_out, w_out = out.shape
        k_h, k_w = mod.kernel_size
        c_in_per_group = mod.in_channels // mod.groups
        macs = h_out * w_out * c_out * c_in_per_group * k_h * k_w
        total_macs[0] += int(macs)

    def linear_hook(mod: nn.Linear, _inp: Any, out: torch.Tensor) -> None:
        tokens = out.numel() // mod.out_features
        total_macs[0] += int(tokens * mod.in_features * mod.out_features)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    dummy = torch.zeros(input_size, device=device)
    with torch.no_grad():
        model(dummy)

    for h in hooks:
        h.remove()
    if was_training:
        model.train()

    gmacs = total_macs[0] / 1e9
    gflops = 2.0 * gmacs
    return gmacs, gflops


def measure_inference_latency(
    model: nn.Module,
    device: torch.device,
    batch_size: int = 1,
    warmup: int = 15,
    runs: int = 60,
) -> float:
    """Measure average inference latency in milliseconds per batch."""
    model_eval = model.to(device).eval()
    dummy = torch.randn(batch_size, 3, 224, 224, device=device)

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    with torch.no_grad():
        for _ in range(warmup):
            _ = model_eval(dummy)
        _sync()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model_eval(dummy)
        _sync()
        elapsed = time.perf_counter() - t0
    return (elapsed / runs) * 1000.0


def model_size_mb(model: nn.Module, tmp_path: str = "/tmp/_tmp_model_sz.pt") -> float:
    """Measure serialized state_dict size in megabytes."""
    torch.save(model.state_dict(), tmp_path)
    sz = os.path.getsize(tmp_path) / (1024.0 * 1024.0)
    os.remove(tmp_path)
    return sz


def save_json(data: Dict[str, Any], path: Path | str) -> None:
    """Write dictionary to JSON with indentation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: Path | str) -> Dict[str, Any]:
    """Load JSON dictionary."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
