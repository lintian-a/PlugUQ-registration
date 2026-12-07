"""Explicit contract for connecting a pretrained registration model."""
from dataclasses import dataclass
from typing import Optional, Protocol
import torch


@dataclass
class RegistrationOutput:
    """A target-to-source pullback map and optional model outputs.

    mapping: [B,3,D,H,W] full coordinates in the [0,1] convention, channels
    ordered by spatial tensor axis (D,H,W). Values may leave that interval.
    The map samples the source on the target lattice. Convert displacements,
    voxel coordinates, and other axis orders inside your adapter.
    warped_source: optional [B,C,D,H,W] source resampled onto the target.
    inverse_mapping: optional source-to-target map with the same conventions.
    """
    mapping: torch.Tensor
    warped_source: Optional[torch.Tensor] = None
    inverse_mapping: Optional[torch.Tensor] = None


class RegistrationModel(Protocol):
    def register(self, source: torch.Tensor, target: torch.Tensor,
                 *, return_inverse: bool = False) -> RegistrationOutput:
        """Predict maps on the input device and grid, preserving batch order.

        The caller configures model.eval() and places weights on the input
        device. Supply inverse predictions when requested.
        """
        ...
