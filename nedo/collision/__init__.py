"""Collision handling. Warp/Triton-backed classes are imported lazily so the package works without them."""
from importlib import import_module

from .joint import BodyDAT, JointBodyConfig

_LAZY = {
    "BodyContactQuery": ".body",
    "triangle_closest_point": ".body",
    "DAT": ".dat",
    "Detector": ".hash",
    "GridQuery": ".hash",
    "SurfaceDetector": ".hash",
    "pack": ".hash_kernels",
}

__all__ = ["BodyContactQuery", "triangle_closest_point", "DAT", "Detector", "GridQuery",
           "SurfaceDetector", "pack", "BodyDAT", "JointBodyConfig"]


def __getattr__(name):
    if name in _LAZY:
        return getattr(import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
