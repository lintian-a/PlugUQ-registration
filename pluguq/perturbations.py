"""Paper perturbation generators; TorchIO/SimpleITK are loaded only for elastic deformation."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import logging
from typing import Tuple


def gaussian_kernel_3d(size: int, sigma: float):
    """Creates a 3D Gaussian kernel."""
    coords = torch.arange(size) - size // 2
    z, y, x = torch.meshgrid(coords, coords, coords, indexing='ij')
    g = torch.exp(-(x**2 + y**2 + z**2) / (2 * sigma**2))
    g /= g.sum()
    return g

def smooth_displacement_field_3d(shape=(64, 64, 64), sigma=4, device='cpu'):
    """
    Generate a smooth 3D displacement field of shape [3, D, H, W]
    """
    D, H, W = shape
    displacement = torch.randn(1, 3, D, H, W, device=device)  # 3 channels: dx, dy, dz

    # Create 3D Gaussian smoothing kernel
    kernel_size = int(2 * sigma + 1)
    kernel = gaussian_kernel_3d(kernel_size, sigma).to(device)
    kernel = kernel.view(1, 1, kernel_size, kernel_size, kernel_size)

    # Apply the kernel to each displacement channel
    smoothed_channels = []
    for i in range(3):
        channel = displacement[:, i:i+1]  # shape: [1, 1, D, H, W]
        smoothed = F.conv3d(channel, kernel, padding=kernel_size // 2)
        smoothed_channels.append(smoothed)

    # Concatenate along channel axis
    smoothed = torch.cat(smoothed_channels, dim=1)[0]  # shape: [3, D, H, W]
    return smoothed

from .composition import compose

class RandTranslation:
    def __init__(self, translate_range=(0, 0, 0)):
        self.translate_range = translate_range

    def __call__(self, image_shape):
        batch_size = image_shape[0]
        dim = len(image_shape)-2
        translation = torch.from_numpy(np.random.uniform(-np.array(self.translate_range), np.array(self.translate_range), (batch_size, dim)))
        affine = torch.eye(dim+1).unsqueeze(0).expand(batch_size, -1, -1) # b x 4 x 4
        affine[:, :-1, -1] =  translation
        return AffineMatrix(affine)

class RandAffineBiased:
    def __init__(self, translate_range=(0, 0, 0), translate_bias=(0,0,0), rotate_range=(0,0,0), rotate_bias=(0,0,0), shear_range=(0, 0, 0), shear_bias=(0,0,0), scale_range=(0., 0., 0.), scale_bias=(1.0, 1.0, 1.0)):
        self.translate_range = translate_range
        if np.any(np.asarray(rotate_range) != 0) or np.any(np.asarray(rotate_bias) != 0):
            raise NotImplementedError("Rotation perturbations are unavailable; use translation, scale, or shear")
        self.rotate_range = rotate_range
        self.scale_range = scale_range
        self.scale_bias = scale_bias
        self.rotate_bias = rotate_bias
        self.translate_bias = translate_bias
        self.shear_range = shear_range
        self.shear_bias = shear_bias
        mean_affine = torch.eye(4)
        for i in range(3):
            mean_affine[i, i] *= self.scale_bias[i]
            mean_affine[i, -1] = self.translate_bias[i]
            mean_affine[i, (i+1)%3] += self.shear_bias[i]
        self.mean_affine = mean_affine

    def __call__(self, image_shape):
        batch_size = image_shape[0]
        dim = len(image_shape)-2

        min_translation = np.array(self.translate_bias) - np.array(self.translate_range)
        max_translation = np.array(self.translate_bias) + np.array(self.translate_range)
        translation = torch.from_numpy(np.random.uniform(min_translation, max_translation, (batch_size, dim)))

        # Retain the zero-range draw to preserve the paper sampling sequence.
        min_rotation = np.array(self.rotate_bias) - np.array(self.rotate_range)
        max_rotation = np.array(self.rotate_bias) + np.array(self.rotate_range)
        rotation = torch.from_numpy(np.random.uniform(min_rotation, max_rotation, (batch_size, dim)))

        min_shear = np.array(self.shear_bias) - np.array(self.shear_range)
        max_shear = np.array(self.shear_bias) + np.array(self.shear_range)
        shear = torch.from_numpy(np.random.uniform(min_shear, max_shear, (batch_size, dim)))

        min_scale = np.array(self.scale_bias) - np.array(self.scale_range)
        max_scale = np.array(self.scale_bias) + np.array(self.scale_range)
        scale = torch.from_numpy(np.random.uniform(min_scale, max_scale, (batch_size, dim)))

        affine = torch.eye(dim+1).unsqueeze(0).expand(batch_size, -1, -1) # b x 4 x 4
        affine[:, :-1, -1] = translation

        for i in range(dim):
            affine[:, i, i] *= scale[:, i]
            affine[:, i, (i+1)%dim] += shear[:, i]

        return AffineMatrix(affine)

class RandAffine(RandAffineBiased):
    def __init__(self, translate_range=(0, 0, 0), rotate_range=(0, 0, 0), shear_range=(0,0,0), scale_range=(0, 0, 0)):
        super().__init__(translate_range=translate_range, rotate_range=rotate_range, shear_range=shear_range, scale_range=scale_range)

class AffineMatrix(nn.Module):
    def __init__(self, matrix):
        super().__init__()
        self.register_buffer("matrix", matrix)

    def forward(self, image_shape):
        return F.affine_grid(self.matrix[:, :-1], image_shape, align_corners=True)

    def inverse(self):
        return AffineMatrix(torch.inverse(self.matrix))

class RandomGaussianDeform:
    def __init__(self, shape=(10,10,10), sigma=2):
        self.sigma = sigma
        self.shape = shape

    def __call__(self, image_shape):
        displacement = smooth_displacement_field_3d(shape=self.shape, sigma=self.sigma, device="cpu")# shape: (3, d, h, w)
        # Normalize displacement to [-1, 1] space
        # Displacement is in voxel units; need to scale it to [-1, 1]
        disp_norm = torch.empty_like(displacement) # shape: (3, d, h, w)
        for i, dim in enumerate(self.shape):
            disp_norm[i] = 2 * displacement[i] / (dim - 1)
        return RandomGraussianDeformPhi(disp_norm)

class RandomGraussianDeformPhi(nn.Module):
    def __init__(self, displacement):
        super().__init__()
        self.disp = displacement

    def __call__(self, image_shape):

        identity_grid = F.affine_grid(
            torch.eye(4).unsqueeze(0)[:,:3,:4],  # identity matrix
            size=image_shape,  # (D, H, W)
            align_corners=True
        )

        # Upsample displacement to full resolution
        disp_norm = F.interpolate(
            self.disp.unsqueeze(0),  # add batch dim
            size=image_shape[2:],
            mode='trilinear',
            align_corners=True
        ) # shape: (1, 3, D, H, W)

        # Rearrange to shape (D, H, W, 3) and add to identity grid
        deformed_grid = identity_grid + disp_norm.permute(0, 2, 3, 4, 1).flip(-1) # shape: (D, H, W, 3)
        return deformed_grid

class RandomDeform:
    def __init__(self, device='cpu', num_control_points=(7, 7, 7), max_displacement=7, compose_nums=1):
        self.num_control_points = num_control_points
        self.max_displacement = max_displacement
        self.compose_nums = compose_nums

    def __call__(self, image_shape):

        from torchio import RandomElasticDeformation

        transform = RandomElasticDeformation(
                        num_control_points=self.num_control_points,  # or just 7
                        locked_borders=0,
                        max_displacement=self.max_displacement)
        return RandomDeformPhi(transform, self.compose_nums)

class RandomDeformPhi(nn.Module):
    def __init__(self, transform, compose_nums=1):
        super().__init__()
        self.transform = transform
        self.SPLINE_ORDER = 3
        self.max_displacement = transform.max_displacement
        self.compose_nums = compose_nums
        self.logger = logging.getLogger(__name__)

    def __call__(self, image_shape):
        '''
        Args:
            image_shape: tuple, (B, C, D, H, W)
        Returns:
            deformed_grid: torch.Tensor, shape (B, D, H, W, 3), in [-1, 1] range. It is compatible with F.grid_sample() thus is it [B, X, Y, Z, [z,y,x]] where the last dimension is in PyTorch (W,H,D) component order.
        '''
        # Create a dummy image with the given shape
        import torchio as tio
        import SimpleITK as sitk

        image = tio.ScalarImage(tensor=torch.zeros(image_shape[1:]), affine=torch.eye(4))
        subject = tio.Subject(img=image)
        transformed = self.transform(subject)
        control_points = transformed.get_applied_transforms()[0].control_points

        num_control_points = control_points.shape[:-1]
        mesh_shape = [n - self.SPLINE_ORDER for n in num_control_points]

        image = sitk.Image(image_shape[2:], sitk.sitkFloat32)
        bspline_transform = sitk.BSplineTransformInitializer(image, mesh_shape, order=self.SPLINE_ORDER)
        parameters = control_points.flatten(order='F').tolist()
        bspline_transform.SetParameters(parameters)

        grid_spacing = bspline_transform.GetCoefficientImages()[0].GetSpacing()
        for s, max_d in zip(grid_spacing, self.max_displacement):
            if s < 2*max_d:
                self.logger.warning(f"Control point spacing {grid_spacing} may be too small for max displacement {self.max_displacement}. Consider decrease num_control_points or max_displacement.")


        displacement_field = sitk.TransformToDisplacementField(
            bspline_transform,
            sitk.sitkVectorFloat64,  # Specify a vector pixel type for displacement
            image.GetSize(),
            image.GetOrigin(),
            image.GetSpacing(),
            image.GetDirection()
        )
        displacement_array = sitk.GetArrayFromImage(displacement_field) # Should be (D, H, W, 3)

        identity_grid = F.affine_grid(
            torch.eye(4).unsqueeze(0)[:,:3,:4],  # identity matrix
            size=image_shape,  # (D, H, W)
            align_corners=True
        )

        # Normalize displacement to [-1, 1] space
        displacement_array = torch.from_numpy(displacement_array.astype(np.float32)).permute(2,1,0,3) # Need to permute because sitk reversed the order. shape: (D, H, W, 3)
        disp_norm = torch.empty_like(displacement_array)
        for i, dim in enumerate(image_shape[2:]):
            disp_norm[:,:,:,i] = 2 * displacement_array[:,:,:,i] / (dim - 1)

        if self.compose_nums > 1:
            deformed_grid = identity_grid.permute(0,4,1,2,3).flip(1)  # b x 3 x D x H x W
            disp_norm_compatible = disp_norm.permute(3,0,1,2).unsqueeze(0) # 1 x 3 x D x H x W
            for _ in range(self.compose_nums):
                deformed_grid = compose(disp_norm_compatible, deformed_grid)
            deformed_grid = deformed_grid.permute(0,2,3,4,1).flip(-1)  # b x D x H x W x 3
        else:
            deformed_grid = identity_grid + disp_norm.flip(-1)[None]

        return deformed_grid

class RandomDeform_v2:
    def __init__(self, device='cpu', num_control_points=(7, 7, 7), max_displacement=7, locked_borders=0):
        self.num_control_points = num_control_points
        if isinstance(max_displacement, (tuple, list)):
            assert len(max_displacement) == 3, "max_displacement should be a scalar or a tuple/list of length 3."
            self.max_displacement = tuple(max_displacement)
        else:
            self.max_displacement = (max_displacement, max_displacement, max_displacement)
        self.num_locked_borders = locked_borders
        if locked_borders not in (0, 1, 2):
            raise ValueError('locked_borders must be 0, 1, or 2')
        self.device = device
        self.logger = logging.getLogger(__name__)

    def __call__(self, image_shape):

        grid_shape = self.num_control_points
        num_dimensions = 3
        coarse_field = torch.rand(*grid_shape, num_dimensions, device=self.device)  # [0, 1)
        coarse_field -= 0.5  # [-0.5, 0.5)
        coarse_field *= 2  # [-1, 1]
        for dimension in range(3):
            # [-max_displacement, max_displacement)
            coarse_field[..., dimension] *= self.max_displacement[dimension]

        # Set displacement to 0 at the borders
        for i in range(self.num_locked_borders):
            coarse_field[i, :] = 0
            coarse_field[-1 - i, :] = 0
            coarse_field[:, i] = 0
            coarse_field[:, -1 - i] = 0

        mesh_size = [n - 3 for n in grid_shape] # Since we use cubic B-splines and order = 3
        grid_spacing = [float(image_shape[2 + i]) / mesh_size[i] for i in range(3)]
        for s, max_d in zip(grid_spacing, self.max_displacement):
            if s < 2*max_d:
                self.logger.warning(f"Control point spacing {grid_spacing} may be too small for max displacement {self.max_displacement}. Consider decrease num_control_points or max_displacement.")

        return BSplineDisplacement3DForGridSample(coarse_field.permute(3,0,1,2), device=self.device)

# Random Bspline deformation
@torch.no_grad()
def _cubic_bspline_weights(u: torch.Tensor):
    # u in [0,1)
    w0 = ((1 - u) ** 3) / 6.0
    w1 = (3 * u**3 - 6 * u**2 + 4) / 6.0
    w2 = (-3 * u**3 + 3 * u**2 + 3 * u + 1) / 6.0
    w3 = (u**3) / 6.0
    return torch.stack([w0, w1, w2, w3], dim=-1)

class BSplineDisplacement3DForGridSample(torch.nn.Module):
    """
    Cubic B-spline displacement in voxel space evaluated on GPU.
    - Init with control-point coeffs: (3, Nx, Ny, Nz) in voxel units (x,y,z).
    - Sample returns normalized offsets compatible with torch.nn.functional.grid_sample.

    grid_sample shapes:
      input: (N, C, D, H, W)
      grid:  (N, D, H, W, 3) with last dim = (x, y, z) in [-1, 1]
    """

    def __init__(self, coeffs: torch.Tensor, order: int = 3, device=None, dtype=torch.float32):
        super().__init__()
        assert order == 3, "This implementation is cubic (order=3)."
        coeffs = torch.as_tensor(coeffs, dtype=dtype, device=device)
        assert coeffs.ndim == 4 and coeffs.shape[0] == 3, "coeffs must be (3, Nx, Ny, Nz)"
        self.register_buffer("coeffs", coeffs, persistent=False)
        Nx, Ny, Nz = coeffs.shape[1:]
        mesh = torch.tensor([Nx - order, Ny - order, Nz - order],
                            dtype=torch.int64, device=coeffs.device)
        if not torch.all(mesh > 0):
            raise ValueError("Each coeff dim must be > order (got {},{},{}).".format(Nx, Ny, Nz))
        self.register_buffer("mesh_size", mesh, persistent=False)
        self.order = order

    # ---- internal: mapping from target voxel coords to CP lattice coords ----
    @torch.no_grad()
    def _idx_to_lattice(self, pts_idx: torch.Tensor, image_size: Tuple[int, int, int]):
        dev, dty = self.coeffs.device, self.coeffs.dtype
        H, W, D = image_size
        img = torch.tensor([H, W, D], dtype=dty, device=dev)
        cp_spacing = img / self.mesh_size.to(dty)     # (3,)
        cp_origin  = -(self.order / 2.0) * cp_spacing # (3,)
        return (pts_idx.to(dev, dty) - cp_origin) / cp_spacing  # (N,3)

    @torch.no_grad()
    def _tricubic_eval(self, lattice_coords: torch.Tensor):
        C, Nx, Ny, Nz = self.coeffs.shape
        base = torch.floor(lattice_coords).to(torch.int64)
        frac = (lattice_coords - base.to(lattice_coords.dtype)).clamp(0, 1 - 1e-7)
        wx = _cubic_bspline_weights(frac[:, 0])  # (N,4)
        wy = _cubic_bspline_weights(frac[:, 1])  # (N,4)
        wz = _cubic_bspline_weights(frac[:, 2])  # (N,4)

        def clamp_idx(idx, limit): return idx.clamp(0, limit - 1)

        disp = torch.zeros((lattice_coords.shape[0], C),
                           device=self.coeffs.device, dtype=self.coeffs.dtype)
        for ox in range(4):
            ix = clamp_idx(base[:, 0] - 1 + ox, Nx)
            wxo = wx[:, ox].unsqueeze(1)
            for oy in range(4):
                iy = clamp_idx(base[:, 1] - 1 + oy, Ny)
                wyo = wy[:, oy].unsqueeze(1)
                wxy = wxo * wyo
                for oz in range(4):
                    iz = clamp_idx(base[:, 2] - 1 + oz, Nz)
                    wzo = wz[:, oz].unsqueeze(1)
                    w = (wxy * wzo).squeeze(1)  # (N,)
                    lin = (ix * (Ny * Nz) + iy * Nz + iz)
                    vals = torch.stack(
                        [torch.take(self.coeffs[c].reshape(-1), lin) for c in range(C)], dim=1
                    )  # (N,3)
                    disp.addcmul_(vals, w.unsqueeze(1))
        return disp  # (N,3) voxel units (x,y,z) w.r.t target grid indexing

    # ---- public: normalized displacement compatible with grid_sample ----
    @torch.no_grad()
    def sample_grid_offset(self, image_size: Tuple[int, int, int], align_corners: bool = False) -> torch.Tensor:
        """
        Returns normalized offsets Δ (D, H, W, 3) for grid_sample.
        Add this to an identity grid (same align_corners) to get the full sampling grid.

        align_corners=False (default):
          1 voxel shift -> 2/W (x), 2/H (y), 2/D (z)
        align_corners=True:
          1 voxel shift -> 2/(W-1), 2/(H-1), 2/(D-1)
        """
        H, W, D = image_size
        dev, dty = self.coeffs.device, self.coeffs.dtype

        # Build voxel-center coordinates of the *target* grid: (i+0.5, j+0.5, k+0.5)
        ii = torch.arange(H, device=dev, dtype=dty) + 0.5
        jj = torch.arange(W, device=dev, dtype=dty) + 0.5
        kk = torch.arange(D, device=dev, dtype=dty) + 0.5
        I, J, K = torch.meshgrid(ii, jj, kk, indexing="ij")          # (H, W, D)
        pts = torch.stack([I, J, K], dim=-1).reshape(-1, 3)          # (H*W*D, 3)

        # Evaluate B-spline displacement in voxel units (x,y,z) at those points
        lattice = self._idx_to_lattice(pts, image_size)               # (HWD, 3)
        disp_vox = self._tricubic_eval(lattice).T.reshape(3, H, W, D) # (3,H,W,D)

        # Convert voxel displacements -> normalized offsets for grid_sample
        if align_corners:
            sx = 2.0 / max(W - 1, 1)
            sy = 2.0 / max(H - 1, 1)
            sz = 2.0 / max(D - 1, 1)
        else:
            sx = 2.0 / float(W)
            sy = 2.0 / float(H)
            sz = 2.0 / float(D)

        # IMPORTANT: grid_sample uses (x,y,z) order where x aligns with width (W), y with height (H), z with depth (D).
        # disp_vox components are (x,y,z), with tensor layout (3,H,W,D).
        # Stack to (..., 3) and permute to (D, H, W, 3) for grid_sample.
        disp_norm = torch.stack([
            disp_vox[0] * sx,   # x
            disp_vox[1] * sy,   # y
            disp_vox[2] * sz    # z
        ], dim=-1)                   # (H, W, D, 3)
        disp_norm = disp_norm.permute(2, 0, 1, 3).contiguous()  # (D, H, W, 3)
        return disp_norm

    def forward(self, image_size: Tuple[int, int, int, int, int], align_corners: bool = False) -> torch.Tensor:
        """
        Returns the full sampling grid G = I + Δ with shape (D, H, W, 3), ready for grid_sample.
        """
        dev, dty = self.coeffs.device, self.coeffs.dtype

        identity_grid = F.affine_grid(
            torch.eye(4, device=dev).unsqueeze(0)[:,:3,:4],  # identity matrix
            size=image_size,  # (D, H, W)
            align_corners=True
        )

        # Offsets
        offset = self.sample_grid_offset(image_size[2:], align_corners)   # (D, H, W, 3)
        return identity_grid + offset
