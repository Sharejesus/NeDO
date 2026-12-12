from dataclasses import dataclass
import math

import torch
import os

from ..backend import use_portable
from ..nn.network import MeshGraph, forward_packed, packed_node_features
from ..solver.solver import StepResult
from ..state import ContactSnapshot, History

_MAX_STATIC_BUCKETS = 16


def _impl(device):
    """Batched energy/query implementation for ``device`` (Warp on NVIDIA, PyTorch elsewhere)."""
    if use_portable(device):
        from . import batch_portable as module
    else:
        from . import batch_warp as module
    return module


def _use_compile(device) -> bool:
    """torch.compile + CUDA Graph buckets need a CUDA/ROCm device; elsewhere run eagerly."""
    choice = os.environ.get("NEDO_COMPILE", "auto").strip().lower()
    if choice in ("0", "false", "off"):
        return False
    if choice in ("1", "true", "on"):
        return True
    return torch.device(device).type == "cuda"


def cache_episode_trajectory(episode):
    """Cache static per-frame energy data on an episode (no-op for the portable backend)."""
    return _impl(episode.state.positions.device).cache_episode_trajectory(episode)


def query_body_batch(queries, candidate, body_next, body_current):
    return _impl(candidate.device).query_body_batch(queries, candidate, body_next, body_current)


def detect_batch(detectors, positions, radius):
    if not detectors:
        return []
    return _impl(positions[0].device).detect_batch(detectors, positions, radius)


def BatchedEnergy(episodes, body_stiffness, cloth_stiffness):  # noqa: N802 - kept as the original class name
    return _impl(episodes[0].state.positions.device).BatchedEnergy(episodes, body_stiffness, cloth_stiffness)


@dataclass
class EpisodeCache:
    """Transient per-frame Warp trajectory template and reusable per-step gradient cache."""

    trajectory_ct: object = None
    bins: int = 0
    pair_count: int = 0
    refs: object = None
    grad: torch.Tensor | None = None
    grad_key: tuple[float, float] | None = None
    pending_grad: tuple[tuple[float, float], torch.Tensor] | None = None

    def commit_gradient(self):
        if self.pending_grad is not None:
            self.grad_key, self.grad = self.pending_grad
            self.pending_grad = None

    def clear_gradient(self):
        self.grad = None
        self.grad_key = None
        self.pending_grad = None


def join_graphs(graphs):
    neighbors = []
    rows = []
    vertices = 0
    edge_count = 0
    for graph in graphs:
        neighbors.append(graph.neighbors + vertices)
        rows.append(graph.row_ptr[:-1] + edge_count)
        vertices += len(graph.row_ptr) - 1
        edge_count += len(graph.neighbors)
    rows.append(graphs[-1].row_ptr.new_full((1,), edge_count))
    return MeshGraph(torch.cat(neighbors), torch.cat(rows))


def _valid_scales(log_scales: torch.Tensor) -> torch.Tensor:
    scales = log_scales.detach().exp()
    return (torch.isfinite(scales) & (scales >= torch.finfo(scales.dtype).tiny)).all(dim=(1, 2))


def _finite_proposals(proposal: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    return torch.segment_reduce(
        torch.isfinite(proposal).all(-1).float(), "min", lengths=lengths, unsafe=True).bool()


def _grads_finite_tensor(gradients) -> torch.Tensor:
    return torch.stack(torch._foreach_norm(gradients, float("inf"))).isfinite().all()


def _pack_episode_inputs(group, sizes):
    states = [e.state for e in group]
    candidate = torch.cat([s.candidate for s in states]).detach()
    all_cached = all(
        (cache := getattr(e, "_cache", None)) is not None and cache.trajectory_ct is not None
        for e in group
    )
    inertial = None if all_cached else torch.cat([s.inertial for s in states]).detach()
    current = None if all_cached else torch.cat([s.positions for s in states]).detach()

    offset = 0
    pin_indices = []
    pin_targets = []
    for episode, size in zip(group, sizes):
        if episode.solver.has_pins:
            pin_indices.append(episode.solver.pin_indices + offset)
            pin_targets.append(episode.control.pin_targets)
        offset += size
    pins = torch.cat(pin_indices) if pin_indices else None
    targets = torch.cat(pin_targets) if pin_targets else None
    if pins is not None:
        candidate[pins] = targets
    return states, candidate, inertial, current, pins, targets


def _compute_gradients(group, sizes, energy, candidate, inertial, current, *, out=None):
    keys = [(energy.body_stiffness, energy.cloth_stiffness if e.cloth_contact else 0.0) for e in group]
    missing = []
    for row, (episode, key) in enumerate(zip(group, keys)):
        cache = getattr(episode, "_cache", None)
        if cache is None or cache.grad_key != key or cache.grad is None:
            missing.append(row)

    if not missing:
        cached = [e._cache.grad for e in group]
        grad = torch.cat(cached) if out is None else torch.cat(cached, out=out)
    elif len(missing) == len(group):
        grad = energy.gradient(candidate, inertial, current, out=out)
    else:
        grad = energy.gradient(candidate, inertial, current, rows=missing, out=out)
        missing_set = set(missing)
        offset = 0
        for row, (episode, size) in enumerate(zip(group, sizes)):
            if row not in missing_set:
                grad[offset:offset + size].copy_(episode._cache.grad)
            offset += size
    return grad, keys


def _finalize_results(selected, group, sizes, keys, proposal, raw_gradients, updates,
                      log_scales, after, proposal_grad):
    positions = proposal.split(sizes)
    grad_slices = raw_gradients.split(sizes)
    update_slices = updates.split(sizes)
    next_grads = proposal_grad.split(sizes)
    for row, (episode, key) in enumerate(zip(group, keys)):
        cache = getattr(episode, "_cache", None)
        if cache is not None:
            cache.pending_grad = (key, next_grads[row])
    return [
        (index, StepResult(positions[row], History(grad_slices[row][None], update_slices[row][None],
                                                   log_scales[row:row + 1]), after[row]))
        for row, index in enumerate(selected)
    ]


class _StaticGraphBucket:
    """Bucketed static-shape compiled forward + backward CUDA Graphs for packed LearnedOptimizer."""

    def __init__(self, compiled, static_grads, batch_size: int, n_cap: int, e_cap: int,
                 device: torch.device, capture_stream):
        self.batch_size = batch_size
        self.n_cap = n_cap
        self.e_cap = e_cap

        self.gradient = torch.zeros(n_cap, 3, device=device)
        self.last_gradient = torch.zeros(n_cap, 3, device=device)
        self.last_update = torch.zeros(n_cap, 3, device=device)
        self.log_scale = torch.zeros(batch_size + 1, 1, 3, device=device)
        self.pinned = torch.ones(n_cap, dtype=torch.bool, device=device)
        self.lengths = torch.ones(batch_size + 1, dtype=torch.int64, device=device)
        self.node_ids = torch.full((n_cap,), batch_size, dtype=torch.int64, device=device)
        self.neighbors = torch.zeros(e_cap, dtype=torch.int64, device=device)
        self.row_ptr = torch.zeros(n_cap + 1, dtype=torch.int64, device=device)
        self.upstream_grad = torch.zeros(n_cap, 3, device=device)
        self._seg_range = torch.arange(batch_size, device=device, dtype=torch.int64)
        self._pad_v = torch.arange(n_cap + 1, device=device, dtype=torch.int64)
        self._pad_e = torch.arange(e_cap, device=device, dtype=torch.int64)
        self._lens_host = torch.empty(batch_size + 1, dtype=torch.int64, pin_memory=True)

        # Valid non-empty dummy inputs for warmup/capture (sum(lengths) == n_cap, edges evenly distributed).
        self.lengths.fill_(1)
        self.lengths[batch_size] = n_cap - batch_size
        self.node_ids[:batch_size].copy_(self._seg_range)
        self.node_ids[batch_size:].fill_(batch_size)
        self.pinned[:batch_size].fill_(False)
        self.row_ptr.copy_((self._pad_v * e_cap) // n_cap)
        self.neighbors.copy_((self._pad_e * n_cap) // e_cap)

        capture_stream.wait_stream(torch.cuda.current_stream(device))
        override_fn = getattr(torch.autograd.graph, "set_override_stale_capture_stream", None)
        if override_fn is not None:
            override_fn(True)
        warn_fn = getattr(torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch", None)
        if warn_fn is not None:
            warn_fn(False)

        graph_pool = torch.cuda.graph_pool_handle()
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                torch._foreach_zero_(static_grads)
                u, ls, rg = compiled(self.gradient, self.last_gradient, self.last_update, self.log_scale,
                                     self.pinned, self.lengths, self.node_ids, self.neighbors, self.row_ptr)
                u.backward(self.upstream_grad)
            del u, ls, rg

            self.fwd_graph = torch.cuda.CUDAGraph()
            self.bwd_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.fwd_graph, pool=graph_pool, stream=capture_stream):
                self.updates, self.next_log_scale, self.raw_gradient = compiled(
                    self.gradient, self.last_gradient, self.last_update, self.log_scale,
                    self.pinned, self.lengths, self.node_ids, self.neighbors, self.row_ptr)
            with torch.cuda.graph(self.bwd_graph, pool=graph_pool, stream=capture_stream):
                torch._foreach_zero_(static_grads)
                self.updates.backward(self.upstream_grad)
            torch._foreach_zero_(static_grads)
        torch.cuda.current_stream(device).wait_stream(capture_stream)

    def pack_inputs(self, states, group, sizes, graphs, n_verts: int) -> torch.Tensor:
        batch_size = self.batch_size
        torch.cat([s.history.last_gradient[0] for s in states], out=self.last_gradient[:n_verts])
        torch.cat([s.history.last_update[0] for s in states], out=self.last_update[:n_verts])
        torch.cat([s.history.log_scale for s in states], out=self.log_scale[:batch_size])
        torch.cat([e.solver.model.pinned for e in group], out=self.pinned[:n_verts])
        if n_verts < self.n_cap:
            self.pinned[n_verts:].fill_(True)

        for row, size in enumerate(sizes):
            self._lens_host[row] = size
        self._lens_host[batch_size] = self.n_cap - n_verts
        self.lengths.copy_(self._lens_host, non_blocking=True)
        lengths = self.lengths[:batch_size]
        self.node_ids[:n_verts].copy_(torch.repeat_interleave(self._seg_range, lengths, output_size=n_verts))
        if n_verts < self.n_cap:
            self.node_ids[n_verts:].fill_(batch_size)

        v_off = 0
        e_off = 0
        for graph in graphs:
            nv = len(graph.row_ptr) - 1
            ne = len(graph.neighbors)
            torch.add(graph.neighbors, v_off, out=self.neighbors[e_off:e_off + ne])
            torch.add(graph.row_ptr[:-1], e_off, out=self.row_ptr[v_off:v_off + nv])
            v_off += nv
            e_off += ne
        n_pad = self.n_cap - v_off
        e_pad = self.e_cap - e_off
        if e_pad > 0:
            # Spread padded edges evenly across dummy vertices to avoid single-vertex hotspot/contention.
            self.neighbors[e_off:].copy_(v_off + (self._pad_e[:e_pad] * n_pad) // e_pad)
            self.row_ptr[v_off:].copy_(e_off + (self._pad_v[:n_pad + 1] * e_pad) // n_pad)
        else:
            self.row_ptr[v_off:].fill_(e_off)
        return lengths

    def backward(self, proposal_grad: torch.Tensor, n_verts: int, *, has_pins: bool):
        self.upstream_grad[:n_verts].copy_(proposal_grad)
        if has_pins:
            self.upstream_grad[:n_verts].masked_fill_(self.pinned[:n_verts, None], 0.0)
        if n_verts < self.n_cap:
            self.upstream_grad[n_verts:].zero_()
        self.bwd_graph.replay()


class TrainingBatch:
    def __init__(self, network):
        self.network = network
        self._compiled = None
        self._compiled_combined = None
        self._buckets = {}
        self._capture_stream = None
        self._static_grads = None

    def _kernels(self, device):
        """(features, forward) callables: compiled on CUDA/ROCm, eager elsewhere."""
        if not _use_compile(device):
            return packed_node_features, lambda *args: forward_packed(self.network, *args)
        if self._compiled is None:
            network = self.network
            self._compiled = (torch.compile(packed_node_features, dynamic=True),
                              torch.compile(lambda *args: forward_packed(network, *args), dynamic=True))
        return self._compiled

    def _ensure_static_grads(self):
        if self._static_grads is None:
            grads = []
            for p in self.network.parameters():
                if p.requires_grad:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    grads.append(p.grad)
            self._static_grads = grads
        else:
            for p, grad in zip((p for p in self.network.parameters() if p.requires_grad), self._static_grads):
                if p.grad is not grad:
                    p.grad = grad
        return self._static_grads

    def _get_bucket(self, batch_size: int, n_verts: int, n_edges: int, device: torch.device):
        if not _use_compile(device) or not self.network.training:
            return None
        # Ensure n_cap > n_verts strictly (>= 64 dummy vertices) and tie e_cap to 8 * n_cap.
        n_cap = max(4096, ((n_verts + 64 + 4095) // 4096) * 4096)
        e_cap = max(8 * n_cap, ((n_edges + 32767) // 32768) * 32768)
        key = (batch_size, n_cap, e_cap)
        bucket = self._buckets.get(key)
        if bucket is not None or len(self._buckets) >= _MAX_STATIC_BUCKETS:
            return bucket
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=device)
        if self._compiled_combined is None:
            network = self.network

            def _combined(gradient, last_gradient, last_update, log_scale, pinned, lengths, node_ids,
                          neighbors, row_ptr):
                history = History(last_gradient, last_update, log_scale)
                features, raw_grad = packed_node_features(
                    gradient=gradient, history=history, pinned=pinned, lengths=lengths, node_ids=node_ids)
                updates, next_log_scale = forward_packed(
                    network, features, MeshGraph(neighbors, row_ptr), log_scale, lengths, node_ids)
                return updates, next_log_scale, raw_grad

            self._compiled_combined = torch.compile(_combined, mode="default", dynamic=True)
        bucket = _StaticGraphBucket(
            self._compiled_combined, self._ensure_static_grads(), batch_size, n_cap, e_cap,
            device, self._capture_stream)
        self._buckets[key] = bucket
        return bucket

    def _dynamic_iterate_and_backward(self, episodes, selected, *, body_stiffness, cloth_stiffness,
                                      static_grads=None):
        if static_grads is not None:
            torch._foreach_zero_(static_grads)
        else:
            self.network.zero_grad(set_to_none=True)
        completed = self.iterate(episodes, selected,
                                 body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)
        losses = torch.stack([r.energy for _, r in completed]) if completed else None
        if losses is not None:
            losses.sum().backward()
        grads = static_grads if static_grads is not None else [
            p.grad for p in self.network.parameters() if p.grad is not None
        ]
        finite = not grads or bool(_grads_finite_tensor(grads))
        return completed, (losses.detach() if losses is not None else None), finite

    def iterate_and_backward(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        """Fused forward + energy + optimistic backward with bucketed CUDA Graphs and single D2H sync."""
        if not selected:
            return [], None, True

        group = [episodes[i] for i in selected]
        sizes = [len(e.state.positions) for e in group]
        n_verts = sum(sizes)
        graphs = [e.solver.graph for e in group]
        n_edges = sum(len(g.neighbors) for g in graphs)
        device = group[0].state.positions.device

        bucket = self._get_bucket(len(selected), n_verts, n_edges, device)
        if bucket is None:
            return self._dynamic_iterate_and_backward(
                episodes, selected, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)

        static_grads = self._ensure_static_grads()
        states, candidate, inertial, current, pins, targets = _pack_episode_inputs(group, sizes)
        energy = BatchedEnergy(group, body_stiffness, cloth_stiffness)
        _, keys = _compute_gradients(group, sizes, energy, candidate, inertial, current,
                                     out=bucket.gradient[:n_verts])
        lengths = bucket.pack_inputs(states, group, sizes, graphs, n_verts)

        bucket.fwd_graph.replay()
        updates_slice = bucket.updates[:n_verts].detach()
        log_scales_slice = bucket.next_log_scale[:len(selected)].detach()
        proposal = candidate + updates_slice
        if pins is not None:
            proposal[pins] = targets
        after, proposal_grad = energy.total_and_gradient(proposal, inertial, current)
        bucket.backward(proposal_grad, n_verts, has_pins=pins is not None)

        episode_ok = torch.isfinite(after) & _finite_proposals(proposal, lengths) & _valid_scales(log_scales_slice)
        checks = torch.cat((episode_ok, _grads_finite_tensor(static_grads).reshape(1))).cpu().tolist()
        if not all(checks[:-1]):
            # Rare NaN fallback: re-run only the finite subset cleanly without poisoning grads.
            valid_selected = [idx for idx, ok in zip(selected, checks[:-1]) if ok]
            return self._dynamic_iterate_and_backward(
                episodes, valid_selected, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness,
                static_grads=static_grads)

        updates_out = (proposal - candidate) if pins is not None else updates_slice.clone()
        completed = _finalize_results(
            selected, group, sizes, keys, proposal, bucket.raw_gradient[:n_verts].clone(),
            updates_out, log_scales_slice.clone(), after, proposal_grad)
        return completed, after.detach(), bool(checks[-1])

    def iterate(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        if not selected:
            return []

        group = [episodes[i] for i in selected]
        sizes = [len(e.state.positions) for e in group]
        states, candidate, inertial, current, pins, targets = _pack_episode_inputs(group, sizes)
        pinned = torch.cat([e.solver.model.pinned for e in group])

        energy = BatchedEnergy(group, body_stiffness, cloth_stiffness)
        gradient, keys = _compute_gradients(group, sizes, energy, candidate, inertial, current)
        graph = join_graphs([e.solver.graph for e in group])
        lengths = torch.tensor(sizes).to(candidate.device, non_blocking=True)
        node_ids = torch.repeat_interleave(
            torch.arange(len(sizes), device=candidate.device), lengths, output_size=len(candidate))
        history = History(torch.cat([s.history.last_gradient[0] for s in states]),
                          torch.cat([s.history.last_update[0] for s in states]),
                          torch.cat([s.history.log_scale for s in states]))

        features_fn, forward_fn = self._kernels(candidate.device)
        features, raw_gradient = features_fn(
            gradient=gradient, history=history, pinned=pinned,
            lengths=lengths, node_ids=node_ids)
        updates, log_scales = forward_fn(features, graph, history.log_scale, lengths, node_ids)
        proposal = candidate + updates
        if pins is not None:
            proposal[pins] = targets

        after, proposal_grad = energy.total_energy(proposal, node_ids, inertial, current)
        episode_ok = torch.isfinite(after) & _finite_proposals(proposal, lengths) & _valid_scales(log_scales)
        flags = episode_ok.cpu().tolist()
        if not all(flags):
            # Re-run only the finite subset as a clean batch; zeroing weights does not isolate NaN grads.
            valid_selected = [index for index, ok in zip(selected, flags) if ok]
            return self.iterate(episodes, valid_selected,
                                body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)

        return _finalize_results(
            selected, group, sizes, keys, proposal, raw_gradient, proposal - candidate,
            log_scales, after, proposal_grad)


@torch.no_grad()
def prepare_batch(episodes):
    groups = {}
    for episode in episodes:
        groups.setdefault((episode.sequence.garment, episode.solver.has_pins), []).append(episode)
    for group in groups.values():
        solver = group[0].solver
        positions = torch.stack([e.state.positions for e in group])
        velocity = torch.stack([e.state.velocity for e in group])
        contacts = query_body_batch([e.solver.body_query for e in group], positions,
                                    torch.stack([e.control.body_next for e in group]),
                                    torch.stack([e.control.body_current for e in group]))
        timesteps = positions.new_tensor([e.solver.model.config.dt for e in group])[:, None, None]
        damping = positions.new_tensor([
            math.exp(-e.solver.model.config.damping_rate * e.solver.model.config.dt)
            if e.solver.model.config.damping_rate else 1.0
            for e in group
        ])[:, None, None]
        inertial = positions + timesteps * damping * velocity
        gravity_step = positions.new_tensor([
            e.solver.model.config.gravity * (e.solver.model.config.dt ** 2) for e in group
        ])[:, None]
        mode = solver.config.initialization
        if mode == "inertial" or not bool((gravity_step != 0).any()):
            target = inertial
        elif mode == "gravity":
            target = inertial.clone()
            target[..., 1] -= gravity_step
        else:
            prev_vel = torch.stack([
                e.state.velocity if e.state.previous_velocity is None else e.state.previous_velocity
                for e in group
            ])
            dy = torch.minimum(((prev_vel[..., 1] - velocity[..., 1]) * timesteps[..., 0]).clamp_min(0.0), gravity_step)
            target = inertial.clone()
            target[..., 1] -= dy
        if solver.has_pins:
            pin_targets = torch.stack([e.control.pin_targets for e in group])
            inertial[:, solver.pin_indices] = pin_targets
            if target is not inertial:
                target[:, solver.pin_indices] = pin_targets

        reference = target.clone()
        pairs = detect_batch([e.solver.detector for e in group], reference, solver.config.query_radius)
        for row, episode in enumerate(group):
            state = episode.state
            state.body_contact = contacts[row]
            state.inertial = inertial[row]
            state.candidate = target[row]
            state.collision_snapshot = ContactSnapshot(reference[row], pairs[row])
            state.iteration = 0
            if state.history is None:
                state.history = solver.network.initial_history(state.positions[None])
            cache_episode_trajectory(episode)
