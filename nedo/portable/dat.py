"""Pure PyTorch port of Divide and Truncate (``nedo.collision.dat``)."""
import torch

from ..collision.projection import Projection
from ..state import ContactSnapshot
from .geometry import dot, ee_division_plane, length, length_sq, plane_truncation_t, separation_eps, vmax, vt_division_plane

_MARGIN_SCALE = 1.0 / 0.94


def _expand_box(lo, hi, motion):
    scale = torch.clamp_min(torch.maximum(vmax(lo.abs()), vmax(hi.abs())), 1.0)
    extent = vmax(hi - lo)
    pad = ((motion + 24.0 * separation_eps(scale) + 0.01 * extent) * _MARGIN_SCALE + 1.0e-5 * scale)[..., None]
    return lo - pad, hi + pad


def _prim_bounds(origin, displacement, prims):
    pts = origin[prims]
    lo = pts.amin(1)
    hi = pts.amax(1)
    motion = torch.sqrt(length_sq(displacement[prims]).amax(1))
    return _expand_box(lo, hi, motion)


def _overlap(lo0, hi0, lo1, hi1):
    separated = ((hi0 < lo1) | (hi1 < lo0)).any(-1)
    return ~separated


class DAT:
    """Divide and Truncate (DAT) to guarantee intersection-free vertex updates."""

    def __init__(self, model, *, query_radius=0.02, gamma=0.85):
        self.query_radius = query_radius
        self.gamma = gamma
        self.faces = model.faces.long().contiguous()
        self.edges = model.edges.long().contiguous()

    @property
    def radius(self):
        return self.gamma * self.query_radius * 0.5

    def _clip(self, fractions, vertices, positions, deltas, normals, plane, eps, valid):
        for vertex, pos, delta, normal in zip(vertices, positions, deltas, normals):
            t = plane_truncation_t(pos, delta, normal, plane, self.gamma, eps)
            keep = valid & (t < 1.0)
            fractions.scatter_reduce_(0, vertex[keep], t[keep], "amin")

    @torch.no_grad()
    def project(self, snapshot: ContactSnapshot, proposed: torch.Tensor, current: torch.Tensor,
                *, pair_counts=None, track_moved_from: int = -1) -> Projection:
        origin = current
        displacement = proposed - origin
        vert_lo, vert_hi = _expand_box(origin, origin, length(displacement))
        fractions = torch.ones(len(origin), device=origin.device, dtype=origin.dtype)
        pairs = snapshot.contacts
        vertex_ids, face_ids, edge_a, edge_b = pairs.tensors()
        if pair_counts is not None:
            vt, ee = (int(v) for v in pair_counts.tolist())
            vertex_ids, face_ids, edge_a, edge_b = vertex_ids[:vt], face_ids[:vt], edge_a[:ee], edge_b[:ee]

        if len(vertex_ids):
            face_lo, face_hi = _prim_bounds(origin, displacement, self.faces)
            v = vertex_ids.long()
            f = face_ids.long()
            keep = _overlap(vert_lo[v], vert_hi[v], face_lo[f], face_hi[f])
            v, f = v[keep], f[keep]
            tri = self.faces[f]
            ids = (v, tri[:, 0], tri[:, 1], tri[:, 2])
            deltas = [displacement[i] for i in ids]
            moving = torch.stack([length_sq(d) != 0.0 for d in deltas]).any(0)
            ids = [i[moving] for i in ids]
            deltas = [d[moving] for d in deltas]
            pos = [origin[i] for i in ids]
            valid, normal, plane, eps = vt_division_plane(pos[0], deltas[0], pos[1], deltas[1],
                                                          pos[2], deltas[2], pos[3], deltas[3])
            self._clip(fractions, ids, pos, deltas, (normal, -normal, -normal, -normal), plane, eps, valid)
        if len(edge_a):
            edge_lo, edge_hi = _prim_bounds(origin, displacement, self.edges)
            a = edge_a.long()
            b = edge_b.long()
            keep = _overlap(edge_lo[a], edge_hi[a], edge_lo[b], edge_hi[b])
            a, b = a[keep], b[keep]
            ea, eb = self.edges[a], self.edges[b]
            ids = (ea[:, 0], ea[:, 1], eb[:, 0], eb[:, 1])
            deltas = [displacement[i] for i in ids]
            moving = torch.stack([length_sq(d) != 0.0 for d in deltas]).any(0)
            ids = [i[moving] for i in ids]
            deltas = [d[moving] for d in deltas]
            pos = [origin[i] for i in ids]
            valid, normal, plane, eps = ee_division_plane(pos[0], deltas[0], pos[1], deltas[1],
                                                          pos[2], deltas[2], pos[3], deltas[3])
            self._clip(fractions, ids, pos, deltas, (normal, normal, -normal, -normal), plane, eps, valid)

        reference = snapshot.reference
        radius = self.radius
        point = origin
        direction = displacement * fractions[:, None]
        offset = point - reference
        qa = dot(direction, direction)
        qb = 2.0 * dot(offset, direction)
        qc = dot(offset, offset) - radius * radius
        disc = torch.sqrt(torch.clamp_min(qb * qb - 4.0 * qa * qc, 0.0))
        root = torch.where(qb >= 0.0, -2.0 * qc / torch.clamp_min(qb + disc, 1.0e-30),
                           (-qb + disc) / torch.clamp_min(2.0 * qa, 1.0e-30))
        limited = (length(offset + direction) > radius) & (qa > 0.0)
        budget = torch.where(limited, root.clamp(0.0, 1.0), torch.ones_like(root))
        positions = point + direction * budget[:, None]
        refresh_radius = radius * (1 - 1e-6)
        needs = ((budget < 1.0) | (length(positions - reference) >= refresh_radius)).any()
        flags = [needs]
        if track_moved_from >= 0:
            moved = (positions[track_moved_from:] != point[track_moved_from:]).any()
            flags.append(moved)
        refresh = torch.stack(flags).to(torch.int32)
        return Projection(positions.contiguous(), refresh)
