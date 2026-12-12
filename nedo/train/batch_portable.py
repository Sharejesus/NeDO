"""PyTorch implementation of batched training energies, body queries and contact detection."""
import torch

from ..portable import EnergyTerms, detect_batch, query_body_batch  # noqa: F401 - re-exported
from .batch_common import _TotalEnergy


def cache_episode_trajectory(episode):
    """The portable energy needs no prebuilt trajectory: only reset the per-step gradient cache."""
    cache = getattr(episode, "_cache", None)
    if cache is not None:
        cache.trajectory_ct = None
        cache.clear_gradient()


class BatchedEnergy:
    """Evaluate each episode's physical energy on its slice of the packed candidate positions."""

    def __init__(self, episodes, body_stiffness, cloth_stiffness):
        self.episodes = episodes
        self.sizes = [len(e.solver.model.rest) for e in episodes]
        self.body_stiffness = float(body_stiffness)
        self.cloth_stiffness = float(cloth_stiffness)

    def _slices(self, candidate, inertial, current, rows=None):
        selected = None if rows is None else set(rows)
        offset = 0
        for row, (episode, size) in enumerate(zip(self.episodes, self.sizes)):
            nodes = slice(offset, offset + size)
            offset += size
            if selected is not None and row not in selected:
                continue
            state = episode.state
            yield row, nodes, episode, (
                candidate[nodes],
                state.inertial if inertial is None else inertial[nodes],
                state.positions if current is None else current[nodes],
                state.body_contact,
            )

    def _kwargs(self, episode):
        return dict(cloth_pairs=episode.state.collision_snapshot.contacts,
                    body_stiffness=self.body_stiffness,
                    cloth_stiffness=self.cloth_stiffness if episode.cloth_contact else 0.0)

    @torch.no_grad()
    def gradient(self, candidate, inertial=None, current=None, rows=None, out=None):
        grad = torch.zeros_like(candidate) if out is None else out.zero_()
        for _, nodes, episode, args in self._slices(candidate, inertial, current, rows):
            grad[nodes] = episode.solver.energy.gradient(*args, **self._kwargs(episode))
        return grad

    @torch.no_grad()
    def total_and_gradient(self, candidate, inertial=None, current=None):
        totals = candidate.new_zeros(len(self.sizes))
        grad = torch.zeros_like(candidate)
        for row, nodes, episode, args in self._slices(candidate, inertial, current):
            energy = episode.solver.energy
            values, _ = energy._evaluate(*args, compute_gradients=False, **self._kwargs(episode))
            totals[row] = values.sum()
            grad[nodes] = energy.gradient(*args, **self._kwargs(episode))
        return totals, grad

    def total_energy(self, candidate, node_ids, inertial=None, current=None):
        total, grad = self.total_and_gradient(candidate, inertial, current)
        return _TotalEnergy.apply(candidate, total, grad, node_ids), grad

    @torch.no_grad()
    def raw(self, candidate, inertial, current):
        values = candidate.new_zeros((len(self.sizes), 8))
        gradients = candidate.new_zeros((8, len(candidate), 3))
        for row, nodes, episode, args in self._slices(candidate, inertial, current):
            values[row], gradients[:, nodes] = episode.solver.energy._evaluate(
                *args, compute_gradients=True, **self._kwargs(episode))
        return values, gradients

    def terms(self, candidate, inertial, current, node_ids):
        values, gradients = self.raw(candidate, inertial, current)
        return EnergyTerms.apply(candidate, values, gradients, node_ids)
