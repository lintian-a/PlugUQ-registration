"""Coordinate operations shared by the estimator and perturbations."""
import torch
import torch.nn.functional as F


def compose(disp1, phi2):
    """Return phi1 ∘ phi2, where phi1 = identity + disp1.

    Both tensors have shape [B, 3, D, H, W]. Coordinate channels follow
    spatial tensor axes (D, H, W), reversing grid_sample's (W, H, D) order.
    phi2 is a full map; disp1 is a displacement, in [-1,1] normalized
    coordinate units, with align_corners=True. Mapping values and outputs retain out-of-domain coordinates.
    Displacements are sampled with border padding.
    """
    grid = phi2.permute(0, 2, 3, 4, 1).flip(-1)
    return phi2 + F.grid_sample(disp1, grid, align_corners=True, padding_mode="border")


def identity_grid(image):
    """Return [B,D,H,W,3] identity in grid_sample order on image's device/dtype."""
    affine = torch.eye(3, 4, device=image.device, dtype=image.dtype)
    return F.affine_grid(affine.unsqueeze(0).expand(image.shape[0], -1, -1),
                         image.shape, align_corners=True)
