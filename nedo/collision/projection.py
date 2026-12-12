from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Projection:
    positions: torch.Tensor
    needs_refresh: torch.Tensor
