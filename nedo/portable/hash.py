"""Pure PyTorch port of the Triton spatial-hash contact detector (``nedo.collision.hash``).

The 64^3 wrapped hash grid, its stable cell ordering and the 18 x-range neighbour traversal are
reproduced exactly, so each query row visits candidates in the same order as the Triton kernels and
capped rows (``vt_buffer_size`` / ``ee_buffer_size``) keep the same pairs.
"""
from dataclasses import replace

import torch

from ..config import SolverConfig
from ..state import ContactPairs
from .geometry import segment_distance, triangle_distance

_GRID = 64
_ROW_BUDGET = 1 << 22


def _f32(value, like):
    return torch.as_tensor(value, dtype=torch.float32, device=like.device)


def _build_grid(positions, primitives, radius, pair_margin):
    pts = positions[primitives.long()]
    low = pts.amin(1)
    high = pts.amax(1)
    centers = (low + high) * 0.5
    extent = (high - low).amax() if len(primitives) else positions.new_zeros(())
    bound = extent if pair_margin else extent * 0.5
    cell = (_f32(radius, positions) + bound) * 1.001 + 1.0e-6
    k = torch.floor(centers / cell).to(torch.int32) & (_GRID - 1)
    keys = (k[:, 0] + _GRID * k[:, 1] + _GRID * _GRID * k[:, 2]).long()
    counts = torch.bincount(keys, minlength=_GRID ** 3)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    order = torch.argsort(keys, stable=True)
    return keys, cell, offsets, order


def _nearby_candidates(cx, cy, cz, offsets, min_row=None):
    """Candidate sorted rows for each query in Triton traversal order: returns (query ids, rows)."""
    device = cx.device
    seg = torch.arange(18, device=device)
    start_x = (cx[:, None] - 1) & (_GRID - 1)
    y = (cy[:, None] + (seg // 2 % 3) - 1) & (_GRID - 1)
    z = (cz[:, None] + (seg // 6) - 1) & (_GRID - 1)
    base = z * (_GRID * _GRID) + y * _GRID
    even = (seg & 1) == 0
    start = torch.where(even, start_x, torch.zeros_like(start_x))
    end = torch.where(even, torch.clamp_max(start_x + 3, _GRID), torch.clamp_min(start_x + 3 - _GRID, 0))
    first = offsets[base + start]
    last = offsets[base + end]
    if min_row is not None:
        first = torch.maximum(first, min_row[:, None])
    sizes = torch.clamp_min(last - first, 0).reshape(-1)
    query = torch.arange(len(cx), device=device).repeat_interleave(18).repeat_interleave(sizes)
    seg_start = first.reshape(-1).repeat_interleave(sizes)
    local = torch.arange(int(sizes.sum()), device=device) - torch.repeat_interleave(torch.cumsum(sizes, 0) - sizes, sizes)
    return query, seg_start + local


def _gap_sq(lo, hi, other_lo, other_hi):
    gap = torch.clamp_min(torch.maximum(lo - other_hi, other_lo - hi), 0.0)
    return (gap * gap).sum(-1)


def _is_filtered(filters, sources, others, width):
    if filters is None or not filters.numel():
        return torch.zeros_like(sources, dtype=torch.bool)
    keys = sources.long() * width + others.long()
    index = torch.searchsorted(filters, keys).clamp_max(len(filters) - 1)
    return filters[index] == keys


def _query_rows(positions, primitives, rows, radius, epsilon, *, is_vt, filters=None, sources=None,
                src_edges=None, bipartite=False):
    """Run the hash query for all rows; returns (counts per row, source rows, targets) in traversal order."""
    device = positions.device
    n = len(primitives)
    empty = torch.empty(0, dtype=torch.int64, device=device)
    if not n or not rows:
        return torch.zeros(rows, dtype=torch.int64, device=device), empty, empty
    prims = primitives.long()
    keys, cell, offsets, order = _build_grid(positions, prims, radius, pair_margin=not is_vt)
    sorted_prims = prims[order]
    radius_t = _f32(radius, positions)
    r_aabb_sq = (radius_t + 1e-6) * (radius_t + 1e-6)

    all_rows = torch.arange(rows, device=device)
    per_row = max(1, _ROW_BUDGET // 256)
    out_rows, out_targets = [], []
    for begin in range(0, rows, per_row):
        row = all_rows[begin:begin + per_row]
        min_row = None
        if is_vt:
            source = row
            p = positions[source]
            c = torch.floor(p / cell).to(torch.int32).long()
            cx, cy, cz = c.unbind(1)
        elif bipartite:
            source = row
            edge = src_edges[source].long()
            p, q = positions[edge[:, 0]], positions[edge[:, 1]]
            c = torch.floor((p + q) * 0.5 / cell).to(torch.int32).long()
            cx, cy, cz = c.unbind(1)
        else:
            source = order[row]
            key = keys[source]
            cx, cy, cz = key & 63, (key >> 6) & 63, (key >> 12) & 63
            edge = prims[source]
            min_row = row + 1
        query, other_row = _nearby_candidates(cx, cy, cz, offsets, min_row)
        other = sorted_prims[other_row]
        src = source[query]
        if is_vt:
            point = positions[src]
            tri = positions[other]
            gap = _gap_sq(point, point, tri.amin(1), tri.amax(1))
            valid = gap < r_aabb_sq
            valid &= (src[:, None] != other).all(1)
            idx = valid.nonzero().flatten()
            dist = triangle_distance(point[idx], tri[idx, 0], tri[idx, 1], tri[idx, 2])
        else:
            mine = edge[query]
            p0, p1 = positions[mine[:, 0]], positions[mine[:, 1]]
            q0, q1 = positions[other[:, 0]], positions[other[:, 1]]
            gap = _gap_sq(torch.minimum(p0, p1), torch.maximum(p0, p1), torch.minimum(q0, q1), torch.maximum(q0, q1))
            valid = gap < r_aabb_sq
            valid &= ((mine[:, 0] != other[:, 0]) & (mine[:, 0] != other[:, 1])
                      & (mine[:, 1] != other[:, 0]) & (mine[:, 1] != other[:, 1]))
            idx = valid.nonzero().flatten()
            dist = segment_distance(p0[idx], p1[idx], q0[idx], q1[idx], epsilon)
        hit = idx[dist < radius_t]
        target = order[other_row[hit]]
        hit_src = src[hit]
        if filters is not None:
            keep = ~_is_filtered(filters, hit_src, target, n)
            hit, target, hit_src = hit[keep], target[keep], hit_src[keep]
        out_rows.append(hit_src)
        out_targets.append(target)
    hit_src = torch.cat(out_rows)
    target = torch.cat(out_targets)
    # Stable sort by query source keeps each row's Triton traversal order.
    perm = torch.argsort(hit_src, stable=True)
    hit_src, target = hit_src[perm], target[perm]
    counts = torch.bincount(hit_src, minlength=rows)
    return counts, hit_src, target


def _apply_limit(counts, sources, targets, limit):
    if limit is None or not len(sources):
        return counts.clamp_max(limit) if limit is not None else counts, sources, targets
    starts = torch.cumsum(counts, 0) - counts
    rank = torch.arange(len(sources), device=sources.device) - starts[sources]
    keep = rank < limit
    return counts.clamp_max(limit), sources[keep], targets[keep]


def query_bipartite(positions, src_count, src_edges, dst_faces, dst_edges, radius, epsilon):
    """Query cloth vertices/edges against a separate primitive set (e.g. large static colliders)."""
    _, vt_v, vt_f = _query_rows(positions, dst_faces, src_count, radius, epsilon, is_vt=True)
    _, ee_a, ee_b = _query_rows(positions, dst_edges, len(src_edges), radius, epsilon, is_vt=False,
                                src_edges=src_edges, bipartite=True)
    return vt_v.int(), vt_f.int(), ee_a.int(), ee_b.int()


class Detector:
    """Spatial-hash contact detector (PyTorch implementation)."""

    def __init__(self, model, config: SolverConfig | None = None):
        self.model = model
        self.config = config or SolverConfig()
        self.buffers = {}
        self.captured_query = None

    @torch.no_grad()
    def detect(self, positions, radius, *, edge_eps=None, capture=True) -> ContactPairs:
        epsilon = self.config.edge_eps if edge_eps is None else edge_eps
        model = self.model
        positions = positions.float().contiguous()
        faces = model.faces
        edges = model.edges
        vt_counts, vt_src, vt_dst = _query_rows(positions, faces, len(positions), radius, epsilon, is_vt=True,
                                                filters=model.vertex_triangle_filter)
        ee_counts, ee_src, ee_dst = _query_rows(positions, edges, len(edges), radius, epsilon, is_vt=False,
                                                filters=model.edge_edge_filter)
        self.buffers["vt"] = (None, vt_counts.int())
        self.buffers["ee"] = (None, ee_counts.int())
        _, vt_src, vt_dst = _apply_limit(vt_counts, vt_src, vt_dst, self.config.vt_buffer_size)
        _, ee_src, ee_dst = _apply_limit(ee_counts, ee_src, ee_dst, self.config.ee_buffer_size)
        edge_a = torch.minimum(ee_src, ee_dst)
        edge_b = torch.maximum(ee_src, ee_dst)
        return ContactPairs(vt_src.int(), vt_dst.int(), edge_a.int(), edge_b.int())


class SurfaceDetector(Detector):
    """Run contact queries only on boundary vertices of a tetrahedral mesh."""

    def __init__(self, model, config: SolverConfig | None = None):
        ids = model.faces.unique()
        local = torch.full((len(model.rest),), -1, dtype=torch.long, device=ids.device)
        local[ids] = torch.arange(len(ids), device=ids.device)
        keys, nf = model.vertex_triangle_filter, len(model.faces)
        local_vt = (local[keys // nf] * nf + keys % nf).sort().values
        surface_model = replace(
            model,
            rest=model.rest[ids].contiguous(),
            faces=local[model.faces].contiguous(),
            edges=local[model.edges].contiguous(),
            vertex_triangle_filter=local_vt,
        )
        super().__init__(surface_model, config)
        self.surface_ids = ids.to(torch.int32).contiguous()
        rest_radius = self.config.rest_exclusion_radius
        if rest_radius > 0.0:
            self._add_rest_exclusions(rest_radius)

    @torch.no_grad()
    def _add_rest_exclusions(self, radius: float):
        uncapped = replace(self.config, vt_buffer_size=None, ee_buffer_size=None)
        pairs = Detector(self.model, uncapped).detect(self.model.rest, radius, capture=False)
        nf, ne = len(self.model.faces), len(self.model.edges)
        vt = pairs.vertex_ids.to(torch.int64) * nf + pairs.face_ids.to(torch.int64)
        ea, eb = pairs.edge_a.to(torch.int64), pairs.edge_b.to(torch.int64)
        ee = torch.cat((ea * ne + eb, eb * ne + ea))
        self.model = replace(
            self.model,
            vertex_triangle_filter=torch.cat((self.model.vertex_triangle_filter, vt)).unique(sorted=True),
            edge_edge_filter=torch.cat((self.model.edge_edge_filter, ee)).unique(sorted=True),
        )

    @torch.no_grad()
    def detect(self, positions, radius, *, edge_eps=None, capture=True) -> ContactPairs:
        surface = positions[self.surface_ids.long()]
        pairs = super().detect(surface, radius, edge_eps=edge_eps, capture=capture)
        return ContactPairs(self.surface_ids[pairs.vertex_ids.long()], pairs.face_ids, pairs.edge_a, pairs.edge_b)


@torch.no_grad()
def detect_batch(detectors, positions, radius):
    return [detector.detect(x, radius, capture=False) for detector, x in zip(detectors, positions)]
