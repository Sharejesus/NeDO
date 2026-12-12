"""Warp kernels for batched training energies, body queries and contact detection (NVIDIA backend)."""
import torch
import warp as wp

from ..collision.body import BodyShape, allocate_contact_outputs, contact_point, query_components
from ..energy.kernels import EnergyTrajectory, trajectory_energy, trajectory_gradient, trajectory_total_energy
from ..energy.physical import EnergyTerms, set_trajectory_state
from ..state import BodyContact
from ..warp_utils import from_torch, warp_stream
from .batch_common import _TOTAL_ENERGY_BINS, _TotalEnergy

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.kernel
def _physical_energy_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_energy(index, t, True)


@wp.kernel
def _physical_gradient_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_gradient(index, t)


@wp.kernel
def _physical_total_energy_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_total_energy(index, t)


class _TrajectoryBatchBuffer:
    """Ring buffer of pinned host + device EnergyTrajectory arrays to avoid per-step alloc/ctypes churn."""

    def __init__(self, slots: int = 4):
        self._slots = slots
        self._cursor = 0
        self._capacity = 0
        self._device = None
        self._ring = []

    def _ensure(self, count: int, device: torch.device):
        if count <= self._capacity and device == self._device:
            return
        self._capacity = max(count, self._capacity * 2, 8)
        self._device = device
        c_type = EnergyTrajectory.ctype
        dev_str = str(device)
        self._ring = []
        for _ in range(self._slots):
            host = wp.empty(self._capacity, dtype=EnergyTrajectory, device="cpu", pinned=device.type == "cuda")
            dev = wp.empty(self._capacity, dtype=EnergyTrajectory, device=dev_str)
            buf = (c_type * self._capacity).from_address(host.ptr)
            self._ring.append((host, dev, buf))

    def upload(self, device: torch.device, ctype_list) -> wp.array:
        n = len(ctype_list)
        self._ensure(n, device)
        host, dev, buf = self._ring[self._cursor]
        self._cursor = (self._cursor + 1) % self._slots
        for i, ct in enumerate(ctype_list):
            buf[i] = ct
        wp.copy(dev, host, count=n)
        return dev


_TRAJECTORY_BUFFER = _TrajectoryBatchBuffer()


def _patch_vec3_1d(arr, ptr: int, n: int):
    arr.data = ptr
    arr.grad = 0
    arr.shape[0] = n
    arr.strides[0] = 12
    arr.ndim = 1


def _patch_f32_2d(arr, ptr: int, rows: int, cols: int):
    arr.data = ptr
    arr.grad = 0
    arr.shape[0] = rows
    arr.shape[1] = cols
    arr.strides[0] = cols * 4
    arr.strides[1] = 4
    arr.ndim = 2


def cache_episode_trajectory(episode):
    """Build and cache the static per-frame EnergyTrajectory ctypes template on an episode."""
    cache = getattr(episode, "_cache", None)
    if cache is None:
        return
    state = episode.state
    inertial = state.inertial.contiguous()
    current = state.positions.contiguous()
    trajectory = episode.solver.energy.build_trajectory(
        state.body_contact, state.collision_snapshot.contacts, 0.0, 0.0)
    trajectory.inertial = from_torch(inertial, dtype=wp.vec3)
    trajectory.current = from_torch(current, dtype=wp.vec3)
    cache.trajectory_ct = trajectory.__ctype__()
    cache.bins = episode.solver.energy.bins
    cache.pair_count = len(trajectory.vertices) + len(trajectory.first_edges)
    cache.refs = (state.body_contact, state.collision_snapshot, inertial, current)
    cache.clear_gradient()


@wp.kernel
def _closest_batch(candidate: wp.array2d[wp.vec3], current: wp.array2d[wp.vec3], next: wp.array2d[wp.vec3],
                   faces: wp.array2d[wp.int32], meshes: wp.array[wp.uint64],
                   points: wp.array2d[wp.vec3], motion: wp.array2d[wp.vec3], ids: wp.array2d[wp.int64],
                   bary: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], clearance: wp.array2d[float]):
    row, i = wp.tid()
    p, d, face, weights, n, gap = contact_point(candidate[row, i], current[row], next[row], faces, meshes[row], 1.0e8)
    points[row, i] = p
    motion[row, i] = d
    ids[row, i] = face
    bary[row, i] = weights
    normals[row, i] = n
    clearance[row, i] = gap


@torch.no_grad()
def query_body_batch(queries, candidate, body_next, body_current):
    with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
        ids = [query.refit(body_next[row], update_bounds=False) for row, query in enumerate(queries)]
        meshes = torch.tensor(ids, dtype=torch.int64).to(candidate.device, non_blocking=True)
        tensors, outputs = allocate_contact_outputs(candidate)
        wp.launch(_closest_batch, candidate.shape[:2], inputs=[
            from_torch(candidate, dtype=wp.vec3), from_torch(body_current, dtype=wp.vec3),
            from_torch(body_next, dtype=wp.vec3), from_torch(queries[0].faces),
            from_torch(meshes, dtype=wp.uint64)], outputs=outputs)
        shape_count = len(queries[0].components)
        if shape_count == 1:
            return [BodyContact.single(*(tensor[row] for tensor in tensors)) for row in range(len(candidate))]
        shapes = wp.array([shape for query in queries for shape in query.shapes],
                          dtype=BodyShape, device=str(candidate.device))
        collisions = query_components(candidate, body_next, body_current, shapes, shape_count)
    return [BodyContact(*(tensor[row] for tensor in (*tensors, *collisions))) for row in range(len(candidate))]


@torch.no_grad()
def detect_batch(detectors, positions, radius):
    if not detectors:
        return []
    if len(set(detectors)) != len(detectors):
        return [detector.detect(x, radius, capture=False) for detector, x in zip(detectors, positions)]
    queries = [detector.get_query(x.float(), radius, detector.config.edge_eps, capture=False)
               for detector, x in zip(detectors, positions)]
    summaries = torch.stack([query.run(x) for query, x in zip(queries, positions)]).tolist()
    return [detector.collect_pairs(query, counts) for detector, query, counts in zip(detectors, queries, summaries)]


class BatchedEnergy:
    def __init__(self, episodes, body_stiffness, cloth_stiffness):
        self.episodes = episodes
        self.sizes = [len(e.solver.model.rest) for e in episodes]
        self.bins = max(e.solver.energy.bins for e in episodes)
        self.body_stiffness = float(body_stiffness)
        self.cloth_stiffness = float(cloth_stiffness)
        self.ctypes = []
        self.counts = []
        for episode in episodes:
            cache = getattr(episode, "_cache", None)
            ct = None if cache is None else cache.trajectory_ct
            if ct is None:
                trajectory = episode.solver.energy.build_trajectory(
                    episode.state.body_contact, episode.state.collision_snapshot.contacts,
                    self.body_stiffness, self.cloth_stiffness if episode.cloth_contact else 0.0)
                ct = trajectory.__ctype__()
                bins = episode.solver.energy.bins
                pair_count = len(trajectory.vertices) + len(trajectory.first_edges)
            else:
                bins = cache.bins
                pair_count = cache.pair_count
            cloth_k = self.cloth_stiffness if episode.cloth_contact else 0.0
            count = max(bins, pair_count) if cloth_k else bins
            ct.body_k = self.body_stiffness
            ct.cloth_k = cloth_k
            ct.count = count
            self.ctypes.append(ct)
            self.counts.append(count)
        self.count = max(self.counts)

    def _patch_io(self, candidate, grad, inertial, current, *, rows=None, values=None):
        cand_ptr = candidate.data_ptr()
        grad_ptr = grad.data_ptr()
        in_ptr = None if inertial is None else inertial.data_ptr()
        cur_ptr = None if current is None else current.data_ptr()
        val_ptr = None if values is None else values.data_ptr()
        val_row_bytes = _TOTAL_ENERGY_BINS * 4
        selected_set = None if rows is None else set(rows)
        active = []
        max_count = 0
        offset = 0
        for row, (ct, size, count) in enumerate(zip(self.ctypes, self.sizes, self.counts)):
            if selected_set is None or row in selected_set:
                byte_off = offset * 12
                _patch_vec3_1d(ct.x, cand_ptr + byte_off, size)
                if in_ptr is not None:
                    _patch_vec3_1d(ct.inertial, in_ptr + byte_off, size)
                if cur_ptr is not None:
                    _patch_vec3_1d(ct.current, cur_ptr + byte_off, size)
                if val_ptr is not None:
                    _patch_f32_2d(ct.values, val_ptr + row * val_row_bytes, 1, _TOTAL_ENERGY_BINS)
                _patch_vec3_1d(ct.summed_gradient, grad_ptr + byte_off, size)
                active.append(ct)
                if count > max_count:
                    max_count = count
            offset += size
        return active, max_count

    @torch.no_grad()
    def gradient(self, candidate, inertial=None, current=None, rows=None, out=None):
        grad = torch.zeros_like(candidate) if out is None else out.zero_()
        active, max_count = self._patch_io(candidate, grad, inertial, current, rows=rows)
        if active:
            with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
                dev_arr = _TRAJECTORY_BUFFER.upload(candidate.device, active)
                wp.launch(_physical_gradient_batch, (len(active), max_count), inputs=[dev_arr])
        return grad

    @torch.no_grad()
    def total_and_gradient(self, candidate, inertial=None, current=None):
        values = candidate.new_zeros((len(self.sizes), _TOTAL_ENERGY_BINS))
        grad = torch.zeros_like(candidate)
        active, max_count = self._patch_io(candidate, grad, inertial, current, values=values)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            dev_arr = _TRAJECTORY_BUFFER.upload(candidate.device, active)
            wp.launch(_physical_total_energy_batch, (len(active), max_count), inputs=[dev_arr])
        return values.sum(-1), grad

    def total_energy(self, candidate, node_ids, inertial=None, current=None):
        total, grad = self.total_and_gradient(candidate, inertial, current)
        return _TotalEnergy.apply(candidate, total, grad, node_ids), grad

    @torch.no_grad()
    def raw(self, candidate, inertial, current):
        values = candidate.new_zeros((len(self.sizes), 8, self.bins))
        gradients = candidate.new_zeros((8, len(candidate), 3))
        trajectories = [
            e.solver.energy.build_trajectory(
                e.state.body_contact, e.state.collision_snapshot.contacts,
                self.body_stiffness, self.cloth_stiffness if e.cloth_contact else 0.0)
            for e in self.episodes]
        offset = 0
        for row, (trajectory, size) in enumerate(zip(trajectories, self.sizes)):
            nodes = slice(offset, offset + size)
            set_trajectory_state(trajectory, candidate[nodes], inertial[nodes], current[nodes],
                                 values[row], gradients[:, nodes])
            offset += size
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            dev_arr = wp.array(trajectories, dtype=EnergyTrajectory, device=str(candidate.device))
            wp.launch(_physical_energy_batch, (len(self.sizes), self.count), inputs=[dev_arr])
        return values.sum(-1), gradients

    def terms(self, candidate, inertial, current, node_ids):
        values, gradients = self.raw(candidate, inertial, current)
        return EnergyTerms.apply(candidate, values, gradients, node_ids)
