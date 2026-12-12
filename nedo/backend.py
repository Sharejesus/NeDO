"""Backend and device selection.

NeDO ships two interchangeable implementations of its simulation kernels:

* ``warp``: the original NVIDIA Warp + Triton + CUDA Graph implementation. It is the fastest option, but
  it only runs on NVIDIA GPUs.
* ``portable``: a pure PyTorch reimplementation of the same kernels (same formulas, same float32
  precision). It runs on every device PyTorch supports: NVIDIA CUDA, AMD ROCm, Intel XPU, Apple MPS and
  CPU (x86-64 and ARM).

The backend is picked per device. Set ``NEDO_BACKEND`` to ``warp`` or ``portable`` to override the
automatic choice, and ``NEDO_DEVICE`` (e.g. ``cuda:1``, ``mps``, ``xpu``, ``cpu``) to choose the device.
"""
from functools import lru_cache
import importlib.util
import os

import torch

_BACKENDS = ("auto", "warp", "portable")


def requested_backend() -> str:
    value = os.environ.get("NEDO_BACKEND", "auto").strip().lower() or "auto"
    if value not in _BACKENDS:
        raise ValueError(f"NEDO_BACKEND must be one of {_BACKENDS}, got {value!r}")
    return value


def is_nvidia(device) -> bool:
    """True for NVIDIA CUDA devices (ROCm builds of PyTorch also report device type ``cuda``)."""
    device = torch.device(device)
    return device.type == "cuda" and torch.version.cuda is not None and getattr(torch.version, "hip", None) is None


@lru_cache(maxsize=1)
def warp_available() -> bool:
    return importlib.util.find_spec("warp") is not None and importlib.util.find_spec("triton") is not None


def use_portable(device) -> bool:
    """Whether kernels for tensors on ``device`` run through the portable PyTorch backend."""
    choice = requested_backend()
    device = torch.device(device)
    if choice == "portable":
        return True
    if choice == "warp":
        if not warp_available():
            raise RuntimeError("NEDO_BACKEND=warp requires the warp-lang and triton packages")
        if device.type not in ("cuda", "cpu") or (device.type == "cuda" and not is_nvidia(device)):
            raise RuntimeError(f"the warp backend does not support device {device}; use NEDO_BACKEND=portable")
        return False
    return not (is_nvidia(device) and warp_available())


def backend_name(device) -> str:
    return "portable" if use_portable(device) else "warp"


def _mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return backend is not None and backend.is_available()


def _xpu_available() -> bool:
    xpu = getattr(torch, "xpu", None)
    return xpu is not None and xpu.is_available()


def resolve_device() -> torch.device:
    """Pick the compute device: ``NEDO_DEVICE`` if set, else the first available accelerator, else CPU."""
    requested = os.environ.get("NEDO_DEVICE", "").strip()
    if requested:
        device = torch.device(requested)
        if device.type == "cuda" and device.index is None and torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        return device
    if torch.cuda.is_available():  # NVIDIA CUDA or AMD ROCm
        return torch.device("cuda", torch.cuda.current_device())
    if _xpu_available():  # Intel GPUs
        return torch.device("xpu", torch.xpu.current_device())
    if _mps_available():  # Apple Silicon
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device) -> None:
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xpu":
        torch.xpu.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def supports_float64(device) -> bool:
    return torch.device(device).type != "mps"
