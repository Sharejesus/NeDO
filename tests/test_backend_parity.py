"""Kernel-by-kernel parity between the Warp/Triton backend and the portable PyTorch backend."""
import math

import pytest
import torch
import trimesh

from nedo.state import ContactPlanes, ContactSnapshot

torch.manual_seed(0)


def close(a, b, *, rtol=1e-4, atol=1e-6):
    torch.testing.assert_close(a, b, rtol=rtol, atol=atol)


def test_detector_pairs_match(cloth, solver_config, warp_ns, portable_ns):
    model, x = cloth
    warp_pairs = warp_ns.Detector(model, solver_config).detect(x, 0.02, capture=False)
    torch_pairs = portable_ns.Detector(model, solver_config).detect(x, 0.02, capture=False)
    assert len(warp_pairs.vertex_ids) > 100 and len(warp_pairs.edge_a) > 100
    for a, b in zip(warp_pairs.tensors(), torch_pairs.tensors()):
        assert torch.equal(a.long(), b.long())


def test_detector_capped_rows_match(cloth, solver_config, warp_ns, portable_ns):
    from dataclasses import replace

    model, x = cloth
    config = replace(solver_config, vt_buffer_size=8, ee_buffer_size=16)
    warp_pairs = warp_ns.Detector(model, config).detect(x, 0.03, capture=False)
    torch_pairs = portable_ns.Detector(model, config).detect(x, 0.03, capture=False)
    for a, b in zip(warp_pairs.tensors(), torch_pairs.tensors()):
        assert torch.equal(a.long(), b.long())


def _body_contact(n, shapes=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    points = torch.randn(n, shapes, 3, generator=g) * 0.003
    normals = torch.nn.functional.normalize(torch.randn(n, shapes, 3, generator=g), dim=-1)
    disp = torch.randn(n, shapes, 3, generator=g) * 0.001
    return ContactPlanes(points, disp, normals)


@pytest.mark.parametrize("with_body", [False, True])
def test_energy_gradient_and_terms_match(cloth, solver_config, warp_ns, portable_ns, with_body):
    model, x = cloth
    pairs = portable_ns.Detector(model, solver_config).detect(x, 0.02)
    g = torch.Generator().manual_seed(2)
    inertial = x + torch.randn(x.shape, generator=g) * 1e-3
    current = x + torch.randn(x.shape, generator=g) * 1e-3
    candidate = x + torch.randn(x.shape, generator=g) * 1e-4
    body = _body_contact(len(x)) if with_body else None
    args = (candidate, inertial, current, body)
    kwargs = dict(cloth_pairs=pairs, cloth_stiffness=1000.0, body_stiffness=1000.0)
    we = warp_ns.Energy(model, solver_config)
    te = portable_ns.Energy(model, solver_config)
    gw = we.gradient(*args, **kwargs)
    gt = te.gradient(*args, **kwargs)
    scale = gw.abs().max()
    close(gt / scale, gw / scale, rtol=0, atol=2e-5)
    vw, tw = we.evaluate(*args, **kwargs)
    vt, tt = te.evaluate(*args, **kwargs)
    for name in tw:
        close(tt[name], tw[name], rtol=1e-4, atol=1e-9)
    if with_body:
        assert float(tw["body_contact"]) > 0
    assert float(tw["cloth_contact"]) > 0


def test_energy_autograd_matches(cloth, solver_config, warp_ns, portable_ns):
    model, x = cloth
    pairs = portable_ns.Detector(model, solver_config).detect(x, 0.02)
    results = []
    for ns in (warp_ns, portable_ns):
        candidate = x.clone().requires_grad_(True)
        energy = ns.Energy(model, solver_config)
        total, _ = energy.evaluate(candidate, x + 1e-3, x, None, cloth_pairs=pairs)
        total.backward()
        results.append(candidate.grad)
    scale = results[0].abs().max()
    close(results[1] / scale, results[0] / scale, rtol=0, atol=2e-5)


def test_dat_projection_matches(cloth, solver_config, warp_ns, portable_ns):
    model, x = cloth
    pairs = portable_ns.Detector(model, solver_config).detect(x, 0.02)
    snapshot = ContactSnapshot(x.clone(), pairs)
    g = torch.Generator().manual_seed(3)
    # Separating planes come from nearly cancelling float32 differences, so a few vertices are only
    # reproduced to rounding noise. Bound the difference by Warp's own sensitivity to a 1-ulp change.
    shifted = torch.nextafter(x, torch.full_like(x, 1.0))
    shifted_snapshot = ContactSnapshot(shifted.clone(), pairs)
    for scale in (1e-3, 4e-3):
        proposed = x + torch.randn(x.shape, generator=g) * scale
        pw = warp_ns.DAT(model, query_radius=0.02).project(snapshot, proposed, x)
        pt = portable_ns.DAT(model, query_radius=0.02).project(snapshot, proposed, x)
        noise = warp_ns.DAT(model, query_radius=0.02).project(shifted_snapshot, proposed, shifted)
        warp_noise = (noise.positions - pw.positions).norm(dim=-1).max()
        diff = (pt.positions - pw.positions).norm(dim=-1)
        assert diff.max() <= max(float(warp_noise), 1e-6), (diff.max(), warp_noise)
        assert (diff < 1e-7).float().mean() > 0.95
        assert torch.equal(pt.needs_refresh, pw.needs_refresh)
        assert (pw.positions != proposed).any()


def _collider():
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.2)
    ground = trimesh.creation.box(extents=[3.6, 0.1, 3.6]).subdivide().subdivide()
    ground.apply_translation([0, -0.05, 0])
    import numpy as np

    vertices = torch.tensor(np.concatenate((sphere.vertices + [0, 0.2, 0], ground.vertices)), dtype=torch.float32)
    faces = torch.tensor(np.concatenate((sphere.faces, ground.faces + len(sphere.vertices))), dtype=torch.long)
    return vertices, faces


@pytest.mark.parametrize("multi", [False, True])
def test_body_query_matches(warp_ns, portable_ns, multi):
    vertices, faces = _collider()
    if not multi:
        faces = faces[:-len(trimesh.creation.box().subdivide().subdivide().faces)]
    g = torch.Generator().manual_seed(4)
    points = torch.rand(3000, 3, generator=g) * torch.tensor([1.0, 0.6, 1.0]) - torch.tensor([0.5, 0.1, 0.5])
    moved = vertices + 0.001
    cw = warp_ns.BodyContactQuery(faces).query(points, moved, vertices)
    ct = portable_ns.BodyContactQuery(faces).query(points, moved, vertices)
    close(ct.clearance, cw.clearance, rtol=0, atol=2e-6)
    assert (cw.clearance < 0).any()  # some points are inside the sphere
    # Far from the collider several triangles can be equally close in float32; Warp's BVH and the portable
    # broadphase may then break the tie differently. Distances must agree everywhere, and closest points,
    # motion and normals wherever a contact can form (within 5 cm).
    gap_w = ((points[:, None] - cw.collision_points) * cw.collision_normals).sum(-1)
    gap_t = ((points[:, None] - ct.collision_points) * ct.collision_normals).sum(-1)
    close(gap_t, gap_w, rtol=0, atol=2e-6)
    near = cw.clearance.abs() < 0.05
    close(ct.points[near], cw.points[near], rtol=0, atol=2e-6)
    close(ct.displacement[near], cw.displacement[near], rtol=0, atol=2e-6)
    near_c = gap_w.abs() < 0.05
    close(ct.collision_points[near_c], cw.collision_points[near_c], rtol=0, atol=2e-6)
    # Normals are (point - closest) / distance: compare the plane tilt error times distance.
    tilt = (ct.collision_normals - cw.collision_normals).norm(dim=-1) * gap_w.abs()
    assert float(tilt[near_c].max()) < 1e-6, float(tilt[near_c].max())


def test_body_query_into_with_cache_matches(warp_ns, portable_ns):
    vertices, faces = _collider()
    g = torch.Generator().manual_seed(5)
    points = torch.rand(2000, 3, generator=g) * torch.tensor([1.0, 0.6, 1.0]) - torch.tensor([0.5, 0.02, 0.5])
    results = []
    for ns in (warp_ns, portable_ns):
        query = ns.BodyContactQuery(faces)
        planes = query.allocate_planes(len(points), points.device)
        prev = torch.full((len(points), len(query.components)), -1, dtype=torch.int32)
        for step in range(2):
            body = vertices + 0.002 * step
            query.query_into(points, body, vertices, planes, max_dist=0.05, cull_radius=0.05, prev_faces=prev)
        results.append(planes)
    warp_planes, torch_planes = results
    close(torch_planes.collision_points, warp_planes.collision_points, rtol=0, atol=2e-6)
    close(torch_planes.collision_displacement, warp_planes.collision_displacement, rtol=0, atol=2e-6)
    distance = (points[:, None] - warp_planes.collision_points).norm(dim=-1)
    tilt = (torch_planes.collision_normals - warp_planes.collision_normals).norm(dim=-1) * distance
    assert float(tilt.max()) < 1e-6, float(tilt.max())


def test_tet_and_stitch_match(warp_ns, portable_ns):
    from nedo.config import PhysicsConfig, SolverConfig, TetMaterial
    from nedo.model import TetModelBuilder

    g = torch.Generator().manual_seed(6)
    grid = torch.stack(torch.meshgrid(*(torch.linspace(0, 0.1, 4),) * 3, indexing="ij"), -1).reshape(-1, 3)
    import scipy.spatial
    tets = torch.tensor(scipy.spatial.Delaunay(grid.numpy()).simplices, dtype=torch.long)
    corners = grid[tets]
    volume = torch.linalg.det((corners[:, 1:] - corners[:, :1]).double())
    tets = tets[volume.abs() > 1e-12]
    flip = volume[volume.abs() > 1e-12] < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    model = TetModelBuilder(grid, tets).build(TetMaterial(), PhysicsConfig(), filter_rings=2)
    config = SolverConfig(cuda_graph=False)
    x = model.rest + torch.randn(model.rest.shape, generator=g) * 1e-3
    pairs = portable_ns.SurfaceDetector(model, config).detect(x, 0.005)
    stitch = (torch.tensor([[0, 1, 2], [5, 6, 7]]), torch.tensor([0.3, 0.6]))
    values = []
    for ns in (warp_ns, portable_ns):
        energy = ns.StitchEnergy(ns.TetEnergy(ns.Energy(model, config)), *stitch, 50.0,
                                 torch.tensor([3, 9]), 20.0)
        energy.targets = x[[3, 9]] + 0.01
        grad = energy.gradient(x, model.rest, model.rest, None, cloth_pairs=pairs)
        total, terms = energy.evaluate(x, model.rest, model.rest, None, cloth_pairs=pairs)
        values.append((grad, total, terms))
    (gw, tw, termw), (gt, tt, termt) = values
    scale = gw.abs().max()
    close(gt / scale, gw / scale, rtol=0, atol=2e-5)
    for name in termw:
        close(termt[name], termw[name], rtol=1e-4, atol=1e-9)


def test_separators_match(warp_ns, portable_ns):
    """Random near-contact VT/EE configurations through the DAT division planes."""
    import warp as wp

    from nedo.collision import separators
    from nedo.portable import geometry

    @wp.kernel
    def planes(x: wp.array2d[wp.vec3], out_n: wp.array2d[wp.vec3], out_p: wp.array2d[wp.vec3],
               valid: wp.array2d[wp.int32]):
        i = wp.tid()
        ok, n, p, _ = separators.vt_division_plane(x[i, 0], x[i, 4], x[i, 1], x[i, 5], x[i, 2], x[i, 6], x[i, 3], x[i, 7])
        out_n[i, 0] = n
        out_p[i, 0] = p
        valid[i, 0] = wp.int32(ok)
        ok, n, p, _ = separators.ee_division_plane(x[i, 0], x[i, 4], x[i, 1], x[i, 5], x[i, 2], x[i, 6], x[i, 3], x[i, 7])
        out_n[i, 1] = n
        out_p[i, 1] = p
        valid[i, 1] = wp.int32(ok)

    g = torch.Generator().manual_seed(7)
    n = 4000
    x = torch.randn(n, 8, 3, generator=g) * 0.01
    x[:, 4:] *= 0.1
    x[: n // 4, 1:4] = x[: n // 4, 1:4] * torch.tensor([1.0, 0.0, 1.0])  # planar triangles / edges
    x[n // 4: n // 2, 0, 1] = x[n // 4: n // 2, 1, 1]  # vertex in plane of the triangle
    out_n = torch.zeros(n, 2, 3)
    out_p = torch.zeros(n, 2, 3)
    valid = torch.zeros(n, 2, dtype=torch.int32)
    wp.launch(planes, n, inputs=[wp.from_torch(x, dtype=wp.vec3), wp.from_torch(out_n, dtype=wp.vec3),
                                 wp.from_torch(out_p, dtype=wp.vec3), wp.from_torch(valid)], device="cpu")
    c = [x[:, k] for k in range(8)]
    ok_vt, n_vt, p_vt, _ = geometry.vt_division_plane(c[0], c[4], c[1], c[5], c[2], c[6], c[3], c[7])
    ok_ee, n_ee, p_ee, _ = geometry.ee_division_plane(c[0], c[4], c[1], c[5], c[2], c[6], c[3], c[7])
    for k, (ok, nn, pp) in enumerate(((ok_vt, n_vt, p_vt), (ok_ee, n_ee, p_ee))):
        same = ok.int() == valid[:, k]
        assert same.float().mean() > 0.999
        both = same & ok
        aligned = ((nn[both] * out_n[both, k]).sum(-1) > 1 - 1e-4).float().mean()
        assert aligned > 0.995, aligned
