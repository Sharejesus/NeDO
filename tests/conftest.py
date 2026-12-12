"""Shared fixtures for backend parity tests.

The parity tests run the original Warp/Triton kernels on the CPU (Triton in interpreter mode) and the
portable PyTorch kernels on the same inputs. They are skipped when warp-lang or triton is not installed.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math

import numpy as np
import pytest
import torch

from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.model import ModelBuilder


def _patch_warp_cpu():
    """The original Warp launcher assumes CUDA streams; launch directly so it also runs on CPU."""
    import warp as wp

    from nedo import warp_utils

    def launch(self, kernel, count, inputs, *, device=None):
        dev = warp_utils._arg_device(inputs[0]) if device is None else device
        wp.launch(kernel, count, inputs=[warp_utils._to_warp_arg(v) for v in inputs], device=dev)

    warp_utils.KernelLauncher.launch = launch


@pytest.fixture(scope="session")
def warp_ns():
    pytest.importorskip("warp")
    pytest.importorskip("triton")
    import warp as wp

    wp.config.quiet = True
    _patch_warp_cpu()
    from nedo.kernels import _warp_namespace

    return _warp_namespace()


@pytest.fixture(scope="session")
def portable_ns():
    from nedo import portable

    return portable


def cloth_grid(n=12, layers=2, gap=0.004, seed=0, noise=0.002):
    u = np.linspace(-0.2, 0.2, n)
    x, z = np.meshgrid(u, u, indexing="ij")
    base = np.stack((x, np.zeros_like(x), z), axis=-1).reshape(-1, 3)
    rest = np.concatenate([base @ np.array([[math.cos(0.3 * i), 0, math.sin(0.3 * i)], [0, 1, 0],
                                            [-math.sin(0.3 * i), 0, math.cos(0.3 * i)]]).T + [0, i * gap, 0]
                           for i in range(layers)])
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b = a + n
    tri = np.stack((np.stack((a, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    faces = np.concatenate([tri + i * n * n for i in range(layers)])
    rng = np.random.default_rng(seed)
    rest = torch.tensor(rest, dtype=torch.float32)
    faces = torch.tensor(faces, dtype=torch.long)
    deformed = rest + torch.tensor(rng.normal(scale=noise, size=rest.shape), dtype=torch.float32)
    return rest, faces, deformed


@pytest.fixture(scope="session")
def cloth():
    rest, faces, deformed = cloth_grid()
    material = Material(density=0.4, tri_ke=20.0, tri_ka=40.0, edge_ke=0.003, friction=0.6)
    model = ModelBuilder(rest, faces).build(material, PhysicsConfig(), filter_rings=2)
    return model, deformed


@pytest.fixture(scope="session")
def solver_config():
    return SolverConfig(cuda_graph=False, query_radius=0.02)
