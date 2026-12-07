# PlugUQ-registration
[![arXiv](https://img.shields.io/badge/arXiv-2403.05780-b31b1b.svg)](https://arxiv.org/abs/2509.23355)

This is the official repository for

**Uncertainty Estimation for Pretrained Medical Image Registration Models via Transformation Equivariance**\
Lin Tian, Xiaoling Hu, and Juan Eugenio Iglesias\
NeurIPS 2026

A training-free uncertainty estimator for pretrained 3D image registration models.

## Installation

Install a PyTorch build suitable for your CPU/GPU platform, then install from this checkout:

```bash
python -m pip install .
```

The library requires Python 3.9+, PyTorch, and NumPy. B-spline perturbations additionally require the optional elastic dependencies:

```bash
python -m pip install '.[elastic]'
```

## Connect your registration model

Provide an object implementing `register(source, target, *, return_inverse=False)`. It must return `RegistrationOutput(mapping=...)`:

```python
from pluguq import RegistrationOutput

class MyAdapter:
    def __init__(self, model):
        self.model = model

    def register(self, source, target, *, return_inverse=False):
        if return_inverse:
            raise NotImplementedError("Provide an inverse mapping before requesting it")
        mapping = self.model(source, target)  # Convert your model output as described below.
        return RegistrationOutput(mapping=mapping)
```

Load your pretrained model and convert its output inside the adapter. Prepare the input images, set the model to evaluation mode, and place its weights on the input device.

Inputs are floating tensors `[1,C,D,H,W]` with matching shape, dtype, and device. The returned mapping is a **transformation from the domain of the target image to the domain of the source image** `[B,3,D,H,W]`, with channels ordered by tensor axes `(D,H,W)`, expressed in the `[0,1]` coordinate convention with `align_corners=True`.

If your model returns voxel displacements in the same direction and channel order, convert them to a full map:

```python
from pluguq import identity_grid

identity = (identity_grid(source).permute(0, 4, 1, 2, 3).flip(1) + 1) / 2
sizes = source.new_tensor(source.shape[2:]).view(1, 3, 1, 1, 1)
mapping = identity + voxel_displacement / (sizes - 1)
```

For a full PyTorch sampling grid `[B,D,H,W,3]` in `[-1,1]`, use `(grid.permute(0,4,1,2,3).flip(1) + 1) / 2`. PyTorch components follow `(W,H,D)` order; verify your model's convention explicitly. 

## Estimate uncertainty

```python
from pluguq import estimate_uncertainty
from pluguq.perturbations import RandTranslation

adapter = MyAdapter(pretrained_model)
result = estimate_uncertainty(
    adapter, source, target,
    RandTranslation(translate_range=(0.02, 0.02, 0.02)),
    samples=50,
    batch_size=1,
)
uncertainty = result.uncertainty  # [1,1,D,H,W], on CPU
```

Pass your pretrained model and preprocessed tensors to the estimator. Choose the perturbation range for your model and data. `batch_size` controls the number of perturbation samples per network call. CPU and CUDA inputs are supported.

## Outputs and conventions

`UncertaintyResult` contains:

- `uncertainty`: square root of summed component population variances, `[1,1,D,H,W]`.
- `mean_mapping`: mean restored map, `[1,3,D,H,W]`.
- `image_variance`: variance of the perturbed-registration warped images.
- `reference_mapping` and `warped_source`: the unperturbed registration outputs.
- `inverse_mapping`: optional reverse reference mapping supplied by the adapter.

Mapping uncertainty uses normalized `[0,1]` coordinate units. `take_square_root=False` returns component covariance with shape `[3,3,D*H*W]`. Aggregates and the reference warped source are on CPU; reference/inverse maps retain the input device.

If `warped_source` is omitted from `RegistrationOutput`, PlugUQ resamples the source with trilinear interpolation, zero padding, and `align_corners=True`.

## Optional integration examples

See [the examples directory](examples/README.md) for model-specific adapters, setup instructions, and runnable demonstrations.

## TODO

- [ ] Release paper experiment runners built on the library interface, including data preparation, fixed cohorts and evaluation metrics.
- [ ] Release scripts to regenerate the paper's figures and tables.

## License

MIT; see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
