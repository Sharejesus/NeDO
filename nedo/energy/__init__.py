"""Physical energies. Warp-backed classes are imported lazily so the package works without Warp."""
from importlib import import_module

from .terms import TERM_NAMES, scalar_terms

_LAZY = {
    "cross_contact": ".contact",
    "Energy": ".physical",
    "StitchEnergy": ".stitch",
    "TetEnergy": ".tet",
}

__all__ = ["Energy", "StitchEnergy", "TetEnergy", "TERM_NAMES", "scalar_terms", "cross_contact"]


def __getattr__(name):
    if name in _LAZY:
        return getattr(import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
