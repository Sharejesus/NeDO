"""End-to-end smoke test of the portable backend with Warp and Triton unavailable.

Runs in a subprocess whose import system refuses ``warp`` and ``triton``, so it checks
that the pure PyTorch path works on machines (AMD, Intel, Apple, CPU) where they are missing.
"""
import json
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = textwrap.dedent(
    """
    import builtins, json, sys
    _real = builtins.__import__
    def _blocked(name, *args, **kwargs):
        if name.split(".")[0] in ("warp", "triton"):
            raise ImportError(f"{name} blocked for the portable smoke test")
        return _real(name, *args, **kwargs)
    builtins.__import__ = _blocked
    sys.path.insert(0, ROOT)

    from dataclasses import replace
    from pathlib import Path
    import torch
    from examples.scenes import generated_scene
    from nedo.backend import backend_name
    from nedo.config import inference_weights, load_checkpoint, load_config
    from nedo.model import ModelBuilder
    from nedo.nn.network import LearnedOptimizer
    from nedo.solver.solver import Solver
    from nedo.state import Control, State

    device = torch.device("cpu")
    config = load_config(Path(ROOT) / "config.yaml")
    config = replace(config, solver=replace(config.solver, iterations=5))
    scene_cfg = dict(type="cloth_sphere", side=0.6, resolution=11, layers=2, layer_gap=0.008,
                     layer_rotation_step_degrees=18.0, height=0.1, sphere_radius=0.2,
                     sphere_subdivisions=2, ground_side=2.0, ground_thickness=0.1,
                     settle_seconds=0.05, rotation_seconds=0.3, hold_seconds=1.0)
    scene = generated_scene({"scene": scene_cfg}, Path(ROOT) / "examples/configs", config.physics.dt, device)
    weights = inference_weights(load_checkpoint(Path(ROOT) / "checkpoints/2026-12-05.pt"))
    network = LearnedOptimizer(**weights["config"]["network"]).eval()
    network.load_state_dict(weights["network"])
    model = ModelBuilder(scene.rest, scene.faces, pinned=scene.pin_mask).build(
        config.material, config.physics, filter_rings=config.solver.filter_rings)
    solver = Solver(model, network, scene.body_faces, config=config.solver)
    state = State(scene.positions.clone(), scene.velocity.clone())
    dt = config.physics.dt
    previous = scene.body_at(0)
    terms = None
    for frame in range(1, 6):
        body = scene.body_at(frame * dt)
        terms = solver.step(state, Control(previous, body), compute_energy=frame == 5)
        previous = body
    print(json.dumps({
        "backend": backend_name(device),
        "finite": bool(torch.isfinite(state.positions).all()),
        "moved": float((state.positions - scene.positions).norm(dim=-1).max()),
        "terms": terms,
        "warp_loaded": "warp" in sys.modules,
        "triton_loaded": "triton" in sys.modules,
    }))
    """
)


def test_portable_backend_runs_without_warp_or_triton():
    env = {"NEDO_BACKEND": "auto", "NEDO_COMPILE": "0", "PATH": "/usr/bin:/bin"}
    result = subprocess.run(
        [sys.executable, "-c", f"ROOT = {str(ROOT)!r}\n" + SCRIPT],
        capture_output=True, text=True, env=env, timeout=600,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["backend"] == "portable"
    assert report["finite"]
    assert 0.0 < report["moved"] < 0.1
    assert not report["warp_loaded"] and not report["triton_loaded"]
    assert all(value == value for value in report["terms"].values())


def test_diff_product_without_float64_is_exact(monkeypatch):
    """The Apple MPS path (no float64) must round ``a*b - c*d`` exactly like the float64 path."""
    import torch
    import nedo.portable.geometry as geometry

    generator = torch.Generator().manual_seed(0)
    a, b = torch.randn(2, 100_000, generator=generator)
    c, d = a * 1.0000001, b * 0.9999999  # heavy cancellation
    expected = geometry.diff_product(a, b, c, d)
    monkeypatch.setattr(geometry, "supports_float64", lambda device: False)
    assert torch.equal(geometry.diff_product(a, b, c, d), expected)
