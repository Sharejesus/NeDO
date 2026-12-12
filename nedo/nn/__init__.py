from .network import LearnedOptimizer, MeshGraph

__all__ = ["FusedOptimizer", "LearnedOptimizer", "MeshGraph"]


def __getattr__(name):
    if name == "FusedOptimizer":  # Triton-only fused inference kernels (NVIDIA backend)
        from .fused import FusedOptimizer

        return FusedOptimizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
