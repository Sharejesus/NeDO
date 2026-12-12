"""Pure PyTorch port of ``nedo.collision.body``: closest-point queries against collider meshes.

``TorchMesh`` reproduces Warp's ``mesh_query_point_sign_parity``: the closest non-sliver triangle strictly
within ``max_dist`` and the inside/outside sign from the parity of watertight ray-triangle hits along
Warp's fixed, deterministically perturbed ray direction. The BVH is replaced by an exact cluster
broadphase for distances and a 2D grid for ray casting.
"""
import math

import torch

from ..collision.mesh_components import components as _components
from ..state import BodyContact, ContactPlanes
from .geometry import closest_point_to_triangle, cross, diff_product, dot, length, length_sq, triangle_closest_point, where3

# Warp's mesh_query_inside_parity casts one ray along (1, 1, 1) perturbed by its rand_init(42) stream.
_PARITY_DIRECTION = (1.0297009944915771, 1.0864722728729248, 1.0346949100494385)
_CLUSTER = 32
_FAR = 1.0e8


def _morton(points):
    lo = points.amin(0)
    span = (points.amax(0) - lo).clamp_min(1e-12)
    q = ((points - lo) / span * 1023.0).clamp(0, 1023).to(torch.int64)

    def spread(n):
        n = (n | (n << 16)) & 0x030000FF
        n = (n | (n << 8)) & 0x0300F00F
        n = (n | (n << 4)) & 0x030C30C3
        return (n | (n << 2)) & 0x09249249

    return spread(q[:, 0]) | (spread(q[:, 1]) << 1) | (spread(q[:, 2]) << 2)


def _point_budget(per_point, limit=1 << 22):
    return max(1, limit // max(per_point, 1))


class TorchMesh:
    """Triangle mesh supporting refit and exact closest-point / parity queries."""

    def __init__(self, points, faces):
        self.faces = faces.long().contiguous()
        self.points = points
        count = len(self.faces)
        centers = points[self.faces].mean(1)
        order = torch.argsort(_morton(centers)) if count else torch.arange(0, device=points.device)
        clusters = max(1, math.ceil(count / _CLUSTER))
        padded = torch.cat((order, order[-1:].expand(clusters * _CLUSTER - count))) if count else order
        self.cluster_faces = padded.reshape(clusters, _CLUSTER)
        self.refit(points)

    def refit(self, points=None):
        if points is not None:
            self.points = points
        tri = self.points[self.faces]
        p, q, r = tri.unbind(1)
        e0, e1, e2 = q - p, r - p, r - q
        normal = cross(e0, e1)
        self.sliver = length(normal) / (dot(e0, e0) + dot(e1, e1) + dot(e2, e2)) < 1.e-6
        lo = tri.amin(1)
        hi = tri.amax(1)
        self.cluster_lo = lo[self.cluster_faces].amin(1)
        self.cluster_hi = hi[self.cluster_faces].amax(1)
        self._ray_grid = None

    # -- closest point ------------------------------------------------------------------------------
    def _face_distance(self, point, face):
        tri = self.points[self.faces[face]]
        p, q, r = tri.unbind(-2)
        u, v = closest_point_to_triangle(p, q, r, point)
        w = 1.0 - u - v
        c = u[..., None] * p + v[..., None] * q + w[..., None] * r
        d2 = length_sq(c - point)
        return torch.where(self.sliver[face], torch.full_like(d2, float("inf")), d2), u, v

    def _closest_chunk(self, point, max_sq):
        n = len(point)
        gap = torch.clamp_min(torch.maximum(self.cluster_lo[None] - point[:, None], point[:, None] - self.cluster_hi[None]), 0.0)
        box_sq = dot(gap, gap)
        nearest = box_sq.argmin(1)
        seed = self.cluster_faces[nearest]
        seed_sq, _, _ = self._face_distance(point[:, None].expand(-1, _CLUSTER, -1), seed)
        bound = torch.minimum(seed_sq.amin(1), max_sq)
        # Box and triangle distances round differently: keep the seed cluster and add a little slack so
        # rounding never prunes the cluster holding the closest triangle (the exact minimum is taken below).
        slack = bound * (1.0 + 1.0e-4) + 1.0e-12
        candidate = box_sq <= slack[:, None]
        candidate[torch.arange(n, device=point.device), nearest] = True
        rows, cols = torch.nonzero(candidate, as_tuple=True)
        faces = self.cluster_faces[cols].reshape(-1)
        rows = rows.repeat_interleave(_CLUSTER)
        d2, _, _ = self._face_distance(point[rows], faces)
        best = torch.full((n,), float("inf"), device=point.device, dtype=point.dtype)
        best = best.scatter_reduce(0, rows, d2, "amin")
        winner = d2 == best[rows]
        big = torch.iinfo(torch.int64).max
        face = torch.full((n,), big, device=point.device, dtype=torch.int64)
        face = face.scatter_reduce(0, rows[winner], faces[winner], "amin")
        found = best < max_sq
        face = torch.where(found, face, torch.zeros_like(face))
        _, u, v = self._face_distance(point, face)
        return found, face, u, v

    def closest(self, point, max_dist):
        """Returns (found, face, u, v) like Warp's mesh query (u, v weight the face's first two vertices)."""
        n = len(point)
        if not isinstance(max_dist, torch.Tensor):
            max_dist = torch.full((n,), float(max_dist), device=point.device, dtype=point.dtype)
        max_sq = max_dist * max_dist
        found = torch.zeros(n, dtype=torch.bool, device=point.device)
        face = torch.zeros(n, dtype=torch.int64, device=point.device)
        u = point.new_zeros(n)
        v = point.new_zeros(n)
        if not len(self.faces) or not n:
            return found, face, u, v
        step = _point_budget(len(self.cluster_faces) * 4)
        for start in range(0, n, step):
            chunk = slice(start, start + step)
            found[chunk], face[chunk], u[chunk], v[chunk] = self._closest_chunk(point[chunk], max_sq[chunk])
        return found, face, u, v

    # -- inside/outside parity ------------------------------------------------------------------------
    def _ray_setup(self, device, dtype):
        direction = torch.tensor(_PARITY_DIRECTION, dtype=torch.float32)
        kz = int(direction.abs().argmax())
        kx = (kz + 1) % 3
        ky = (kx + 1) % 3
        if direction[kz] < 0.0:
            kx, ky = ky, kx
        sx = float(direction[kx] / direction[kz])
        sy = float(direction[ky] / direction[kz])
        sz = float(1.0 / direction[kz])
        return kx, ky, kz, sx, sy, sz

    def _build_ray_grid(self):
        kx, ky, kz, sx, sy, _ = self._ray_setup(self.points.device, self.points.dtype)
        pts = self.points
        proj = torch.stack((pts[:, kx] - sx * pts[:, kz], pts[:, ky] - sy * pts[:, kz]), dim=-1)
        tri = proj[self.faces]
        lo = tri.amin(1)
        hi = tri.amax(1)
        scale = torch.clamp_min(proj.abs().amax(), 1.0)
        pad = 1.0e-4 * scale
        lo = lo - pad
        hi = hi + pad
        extent = (hi - lo).amax(1)
        cell = torch.clamp_min(extent.median() * 2.0, 1.0e-6)
        first = torch.floor(lo / cell).to(torch.int64)
        last = torch.floor(hi / cell).to(torch.int64)
        span = last - first + 1
        cells = span[:, 0] * span[:, 1]
        large = cells > 64
        small = (~large).nonzero().flatten()
        face_ids = small.repeat_interleave(cells[small])
        local = torch.arange(len(face_ids), device=pts.device) - torch.repeat_interleave(
            torch.cumsum(cells[small], 0) - cells[small], cells[small])
        sx_span = span[face_ids, 0]
        ix = first[face_ids, 0] + local % sx_span
        iy = first[face_ids, 1] + local // sx_span
        keys = ix * (1 << 31) + iy
        order = torch.argsort(keys)
        self._ray_grid = {
            "cell": cell,
            "keys": keys[order],
            "faces": face_ids[order],
            "large": large.nonzero().flatten(),
        }

    def _ray_hits(self, point, faces):
        kx, ky, kz, sx, sy, sz = self._ray_setup(point.device, point.dtype)
        tri = self.points[self.faces[faces]]
        a = tri[:, 0] - point
        b = tri[:, 1] - point
        c = tri[:, 2] - point
        ax, ay = a[:, kx] - sx * a[:, kz], a[:, ky] - sy * a[:, kz]
        bx, by = b[:, kx] - sx * b[:, kz], b[:, ky] - sy * b[:, kz]
        cx, cy = c[:, kx] - sx * c[:, kz], c[:, ky] - sy * c[:, kz]
        u = diff_product(cx, by, cy, bx)
        v = diff_product(ax, cy, ay, cx)
        w = diff_product(bx, ay, by, ax)
        outside = ((u < 0.0) | (v < 0.0) | (w < 0.0)) & ((u > 0.0) | (v > 0.0) | (w > 0.0))
        det = u + v + w
        t = u * (sz * a[:, kz]) + v * (sz * b[:, kz]) + w * (sz * c[:, kz])
        signed = torch.where(torch.signbit(det), -t, t)
        return ~outside & (det != 0.0) & ~(signed < 0.0)

    def inside(self, point):
        """Parity of ray hits along Warp's perturbed (1, 1, 1) direction: True when inside."""
        n = len(point)
        counts = torch.zeros(n, dtype=torch.int64, device=point.device)
        if not n or not len(self.faces):
            return counts.bool()
        if self._ray_grid is None:
            self._build_ray_grid()
        grid = self._ray_grid
        kx, ky, kz, sx, sy, _ = self._ray_setup(point.device, point.dtype)
        proj = torch.stack((point[:, kx] - sx * point[:, kz], point[:, ky] - sy * point[:, kz]), dim=-1)
        cell = torch.floor(proj / grid["cell"]).to(torch.int64)
        key = cell[:, 0] * (1 << 31) + cell[:, 1]
        start = torch.searchsorted(grid["keys"], key)
        end = torch.searchsorted(grid["keys"], key, right=True)
        span = end - start
        rows = torch.repeat_interleave(torch.arange(n, device=point.device), span)
        offset = torch.arange(len(rows), device=point.device) - torch.repeat_interleave(torch.cumsum(span, 0) - span, span)
        faces = grid["faces"][start[rows] + offset]
        if len(rows):
            hits = self._ray_hits(point[rows], faces)
            counts.index_add_(0, rows, hits.long())
        large = grid["large"]
        if len(large):
            step = _point_budget(len(large))
            for begin in range(0, n, step):
                chunk = point[begin:begin + step]
                pr = torch.arange(len(chunk), device=point.device).repeat_interleave(len(large))
                hits = self._ray_hits(chunk[pr], large.repeat(len(chunk)))
                counts[begin:begin + step] += hits.reshape(len(chunk), len(large)).sum(1)
        return counts % 2 == 1

    def query_sign_parity(self, point, max_dist):
        found, face, u, v = self.closest(point, max_dist)
        sign = torch.ones_like(u)
        if bool(found.any()):
            ids = found.nonzero().flatten()
            sign[ids] = torch.where(self.inside(point[ids]), -1.0, 1.0)
        return found, face, u, v, sign


def contact_point(point, current, next_points, faces, mesh, max_dist):
    """Port of ``nedo.collision.body.contact_point`` for a batch of points."""
    found, face, u, v, sign = mesh.query_sign_parity(point, max_dist)
    tri = faces[face].long()
    pa, pb, pc = next_points[tri[:, 0]], next_points[tri[:, 1]], next_points[tri[:, 2]]
    w = 1.0 - u - v
    closest = u[:, None] * pa + v[:, None] * pb + w[:, None] * pc
    relative = point - closest
    size = length(relative)
    far_normal = cross(pb - pa, pc - pa)
    far_normal = far_normal / length(far_normal)[:, None]
    normal = where3(size > 1.0e-7, sign[:, None] * (relative / size[:, None]), far_normal)
    motion = ((pa - current[tri[:, 0]]) * u[:, None] + (pb - current[tri[:, 1]]) * v[:, None]
              + (pc - current[tri[:, 2]]) * w[:, None])
    up = torch.zeros_like(point)
    up[:, 1] = 1.0
    if not isinstance(max_dist, torch.Tensor):
        max_dist = torch.full_like(u, float(max_dist))
    closest = where3(found, closest, point - _FAR * up)
    motion = where3(found, motion, torch.zeros_like(motion))
    normal = where3(found, normal, up)
    face = torch.where(found, face, torch.full_like(face, -1))
    bary = where3(found, torch.stack((u, v, w), dim=-1), torch.zeros_like(point))
    gap = torch.where(found, sign * size, max_dist)
    return closest, motion, face, bary, normal, gap


def _tighten_radius(point, next_points, faces, prev_faces, max_dist):
    valid = (prev_faces >= 0) & (prev_faces < len(faces))
    face = torch.where(valid, prev_faces, torch.zeros_like(prev_faces)).long()
    tri = faces[face].long()
    closest, _ = triangle_closest_point(next_points[tri[:, 0]], next_points[tri[:, 1]], next_points[tri[:, 2]], point)
    hint = torch.clamp_max(length(point - closest) * 1.001 + 1.0e-4, max_dist)
    return torch.where(valid, hint, torch.full_like(hint, max_dist))


class BodyContactQuery:
    """Closest-point signed-distance queries against a (possibly multi-component) collider mesh."""

    def __init__(self, faces):
        self.faces = faces.to(dtype=torch.int32).contiguous().clone()
        self.components = _components(self.faces)
        self.component_faces = [part.long().contiguous() for part in self.components]
        self.mesh = None
        self.component_meshes = []
        self.shapes = []
        self.points = None
        comp_verts = [part.unique().long() for part in self.components]
        self._comp_verts = comp_verts
        self._bounds_lo = None
        self._bounds_hi = None

    def reset_mesh(self):
        self.points = None
        self.mesh = None
        self.component_meshes = []

    def _update_bounds(self):
        self._bounds_lo = torch.stack([self.points[ids].amin(0) for ids in self._comp_verts])
        self._bounds_hi = torch.stack([self.points[ids].amax(0) for ids in self._comp_verts])

    def refit(self, body, *, merged=True, update_bounds=True):
        if self.points is None:
            self.points = body.contiguous().clone()
            if merged or len(self.components) == 1:
                self.mesh = TorchMesh(self.points, self.faces)
            if len(self.components) > 1:
                self.component_meshes = [TorchMesh(self.points, part) for part in self.component_faces]
        else:
            self.points = body.contiguous().clone()
            if merged:
                if self.mesh is None:
                    self.mesh = TorchMesh(self.points, self.faces)
                else:
                    self.mesh.refit(self.points)
            for mesh in self.component_meshes:
                mesh.refit(self.points)
        if update_bounds:
            self._update_bounds()
        return self.mesh

    def allocate_planes(self, n, device) -> ContactPlanes:
        shape = (n, len(self.components), 3)
        return ContactPlanes(torch.empty(shape, device=device), torch.empty(shape, device=device),
                             torch.empty(shape, device=device))

    def _component_planes(self, candidate, body_next, body_current, max_dist, *, cull_radius=0.0, prev_faces=None):
        points, motion, normals = [], [], []
        for index, (mesh, faces) in enumerate(zip(self.component_meshes, self.component_faces)):
            pf = None if prev_faces is None else prev_faces[:, index]
            p, d, n, face = self._planes(candidate, body_current, body_next, faces, mesh, max_dist,
                                         index, cull_radius, pf)
            if prev_faces is not None:
                prev_faces[:, index] = face.to(prev_faces.dtype)
            points.append(p)
            motion.append(d)
            normals.append(n)
        return torch.stack(points, 1), torch.stack(motion, 1), torch.stack(normals, 1)

    def _planes(self, candidate, current, next_points, faces, mesh, max_dist, component, cull_radius, prev_faces):
        search = torch.full((len(candidate),), float(max_dist), device=candidate.device, dtype=candidate.dtype)
        if prev_faces is not None:
            search = _tighten_radius(candidate, next_points, faces, prev_faces, float(max_dist))
        outside = torch.zeros(len(candidate), dtype=torch.bool, device=candidate.device)
        if cull_radius > 0.0 and self._bounds_lo is not None:
            lo = self._bounds_lo[component] - cull_radius
            hi = self._bounds_hi[component] + cull_radius
            outside = ((candidate < lo) | (candidate > hi)).any(-1)
        keep = (~outside).nonzero().flatten()
        up = torch.zeros_like(candidate)
        up[:, 1] = 1.0
        points = candidate - _FAR * up
        motion = torch.zeros_like(candidate)
        normals = up.clone()
        face = torch.full((len(candidate),), -1, dtype=torch.int64, device=candidate.device)
        if prev_faces is not None:
            face = prev_faces.long().clone()
        if len(keep):
            p, d, f, _, n, _ = contact_point(candidate[keep], current, next_points, faces, mesh, search[keep])
            points[keep], motion[keep], normals[keep], face[keep] = p, d, n, f
        return points, motion, normals, face

    @torch.no_grad()
    def query(self, candidate, body_next, body_current=None, *, max_dist=1.0e8):
        if body_current is None:
            body_current = body_next
        self.refit(body_next, merged=True)
        tensors = contact_point(candidate, body_current, body_next, self.faces, self.mesh, max_dist)
        if len(self.components) == 1:
            return BodyContact.single(*tensors)
        collisions = self._component_planes(candidate, body_next, body_current, max_dist)
        return BodyContact(*tensors, *collisions)

    @torch.no_grad()
    def query_into(self, candidate, body_next, body_current, target, *,
                   max_dist=1.0e8, cull_radius=0.0, prev_faces=None, refit=True):
        if cull_radius == 0.0 and max_dist < 1.0e7:
            cull_radius = max_dist
        if refit or self.points is None:
            self.refit(body_next, merged=len(self.components) == 1)
        if len(self.components) == 1:
            points, motion, normals, face = self._planes(
                candidate, body_current, body_next, self.faces, self.mesh, max_dist, 0, cull_radius, prev_faces)
            if prev_faces is not None:
                prev_faces.copy_(face.to(prev_faces.dtype))
            target.collision_points[:, 0] = points
            target.collision_displacement[:, 0] = motion
            target.collision_normals[:, 0] = normals
        else:
            points, motion, normals = self._component_planes(
                candidate, body_next, body_current, max_dist, cull_radius=cull_radius, prev_faces=prev_faces)
            target.collision_points.copy_(points)
            target.collision_displacement.copy_(motion)
            target.collision_normals.copy_(normals)


@torch.no_grad()
def query_body_batch(queries, candidate, body_next, body_current):
    return [query.query(candidate[row], body_next[row], body_current[row]) for row, query in enumerate(queries)]
