"""Backend-independent pieces shared by the Warp and portable training batch implementations."""
import torch
from torch.autograd.function import once_differentiable

_TOTAL_ENERGY_BINS = 256


class _TotalEnergy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, candidate, total, summed_gradient, node_ids):
        ctx.save_for_backward(summed_gradient, node_ids)
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        summed_gradient, node_ids = ctx.saved_tensors
        return grad_output[node_ids, None] * summed_gradient, None, None, None
