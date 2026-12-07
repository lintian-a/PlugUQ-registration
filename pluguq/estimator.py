"""Source perturbation, left-hand composition, and population variance."""
from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn.functional as F
from .adapters import RegistrationModel, RegistrationOutput
from .composition import compose, identity_grid


@dataclass
class UncertaintyResult:
    uncertainty: torch.Tensor
    mean_mapping: torch.Tensor
    image_variance: torch.Tensor
    reference_mapping: torch.Tensor
    warped_source: torch.Tensor
    inverse_mapping: Optional[torch.Tensor] = None


def _prediction(model, source, target, return_inverse=False):
    output = model.register(source, target, return_inverse=return_inverse)
    if not isinstance(output, RegistrationOutput):
        raise TypeError("register() must return RegistrationOutput")
    expected = (source.shape[0], 3, *target.shape[2:])
    maps = [output.mapping]
    if return_inverse:
        if output.inverse_mapping is None:
            raise ValueError("Adapter did not provide the requested inverse mapping")
        maps.append(output.inverse_mapping)
    for mapping in maps:
        if mapping.shape != expected or mapping.device != source.device or mapping.dtype != source.dtype:
            raise ValueError("Adapter maps must have shape [B,3,D,H,W] and the input device/dtype")
    warped = output.warped_source
    if warped is None:
        grid = (output.mapping * 2.0 - 1.0).permute(0, 2, 3, 4, 1).flip(-1)
        warped = F.grid_sample(source, grid, align_corners=True)
    if warped.shape != source.shape or warped.device != source.device or warped.dtype != source.dtype:
        raise ValueError("warped_source must match the input shape, device, and dtype")
    return RegistrationOutput(output.mapping.detach(), warped.detach(),
                              output.inverse_mapping.detach() if return_inverse else None)


@torch.no_grad()
def estimate_uncertainty(model: RegistrationModel, source, target, perturbation,
                         *, samples=50, batch_size=1, take_square_root=True,
                         return_inverse=False, identity=None):
    """Estimate uncertainty for one same-grid 3D source/target image pair.

    source/target: floating tensors [1,C,D,H,W] on the model's device, with
    identical shape, dtype, and device. Model mode and image preprocessing
    are the caller's responsibility; this function disables autograd.

    perturbation(shape)(shape) returns one full [1,D,H,W,3] sampling grid
    in grid_sample order and [-1,1] units (as in the paper's generators).
    Grids retain their values during transfer to the input device.
    Optional identity has that same layout and must be an identity grid.

    The uncertainty is sqrt(mean(sum((map-mean_map)**2, channel), sample)),
    in [0,1] coordinate units, with population normalization by N. If
    take_square_root=False, return covariance [3,3,D*H*W], preserving the
    component layout. Spatial scalar outputs have shape [1,1,D,H,W].
    Samples and aggregates are stored on CPU. Reference and inverse maps
    retain the input device.
    """
    if not isinstance(samples, int) or not isinstance(batch_size, int) or samples < 1 or batch_size < 1:
        raise ValueError("samples and batch_size must be positive integers")
    if source.ndim != 5 or source.shape[0] != 1 or source.shape != target.shape:
        raise ValueError("Expected one source/target pair with identical [1,C,D,H,W] shape")
    if min(source.shape[2:]) < 2 or not source.is_floating_point():
        raise ValueError("Use floating images with at least two voxels per spatial axis")
    if source.dtype != target.dtype or source.device != target.device:
        raise ValueError("Source and target must share dtype and device")
    if identity is None:
        identity = identity_grid(source)
    else:
        identity = identity.to(device=source.device, dtype=source.dtype)
        if identity.shape != (1, *source.shape[2:], 3):
            raise ValueError("identity must have shape [1,D,H,W,3]")
    reference = _prediction(model, source, target, return_inverse)
    maps, images = [], []
    for start in range(0, samples, batch_size):
        count = min(batch_size, samples - start)
        grids = []
        for _ in range(count):
            grid = perturbation(source.shape)(source.shape).to(source.device)
            if grid.shape != identity.shape or grid.dtype != source.dtype:
                raise ValueError("Perturbation grids must have shape [1,D,H,W,3] and the image dtype")
            grids.append(grid)
        grid = torch.cat(grids, dim=0)
        moving = F.grid_sample(source.expand(count, -1, -1, -1, -1), grid, align_corners=True)
        prediction = _prediction(model, moving, target.expand(count, -1, -1, -1, -1))
        restored = compose((grid - identity).permute(0, 4, 1, 2, 3).flip(1),
                           prediction.mapping * 2.0 - 1.0)
        maps.append(((restored + 1.0) / 2.0).cpu())
        images.append(prediction.warped_source.cpu())
    all_images = torch.cat(images, dim=0)
    image_mean = torch.mean(all_images, dim=0, keepdim=True)
    image_variance = torch.mean((all_images - image_mean)**2, dim=0, keepdim=True)
    all_maps = torch.cat(maps, dim=0)
    mean = torch.mean(all_maps, dim=0, keepdim=True)
    if take_square_root:
        uncertainty = torch.sqrt(torch.mean(torch.sum((all_maps - mean)**2, dim=1, keepdim=True), dim=0, keepdim=True))
    else:
        residual = all_maps - mean
        residual = residual.reshape(residual.shape[0], residual.shape[1], -1)
        uncertainty = torch.einsum('ni...,nj...->ij...', residual, residual) / residual.shape[0]
    return UncertaintyResult(uncertainty, mean, image_variance, reference.mapping,
                             reference.warped_source.cpu(), reference.inverse_mapping)
