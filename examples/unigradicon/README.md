# Example: pretrained uniGradICON

Estimate uncertainty for 3D image pairs using pretrained uniGradICON.

## Installation

Install a suitable PyTorch build, then run from the repository root:

```bash
python -m pip install ".[elastic]"
python -m pip install "icon-registration==1.1.6" "unigradicon @ git+https://github.com/uncbiag/uniGradICON.git@7678cebe3967ce506bfd2c92489b324c349cb1cc"
```

The `elastic` extra supplies TorchIO and SimpleITK for deformation perturbations. See [uniGradICON](https://github.com/uncbiag/uniGradICON/tree/7678cebe3967ce506bfd2c92489b324c349cb1cc) for model and input-preparation details.

## Run on image files

```bash
python examples/unigradicon/run.py \
  --source /path/to/moving.nii.gz --source-modality mri \
  --target /path/to/fixed.nii.gz --target-modality mri \
  --device cuda --samples 50 --batch-size 8 \
  --output-dir outputs/my_pair
```

Inputs are scalar 3D images readable by ITK, such as NIfTI files. Prepare images with compatible anatomical orientation and field of view. The loader normalizes intensities and resizes the image arrays to `[1,1,175,175,175]`.

Choose each image's modality:

- `mri`: upstream MRI intensity normalization.
- `ct`: upstream CT normalization for Hounsfield-unit images.
- `normalized`: prepared intensities in [0,1], preserved before resizing.

Add `--source-mask /path/to/moving_mask.nii.gz` and `--target-mask /path/to/fixed_mask.nii.gz` to use foreground masks. Each mask must match its image's shape, spacing, origin and direction. Positive labels define foreground. Background intensities are set to zero after normalization and before resizing.

Options:

- `--perturbation translation` (default): translation range 0.02 per axis in normalized [-1,1] coordinates.
- `--perturbation deformation`: B-spline perturbations with 10 control points per axis and maximum displacement 12.5 model-grid voxels.
- `--weights /path/to/Step_2_final.trch`: official pretrained checkpoint; downloaded and checksum-verified when absent.
- `--seed`: sampling seed.
- `--return-inverse`: include a reverse reference prediction in the model call.
- `--device cpu`: run on CPU.

## Outputs

The output directory contains:

- `uncertainty.npy`: `[175,175,175]` uncertainty array covering the model lattice.
- `outputs.npz`: source, target, warped source, reference mapping and uncertainty arrays.
- `summary.json`: input paths and geometry, sampling settings and runtime.

Array axes follow ITK array order `(z,y,x)`. Uncertainty uses normalized mapping-coordinate units. Restore physical geometry and units when exporting to medical-image formats.

## Adapter

`UniGradICONAdapter` evaluates `network.regis_net(source, target)` on `network.identity_map`. It returns the native `[B,3,D,H,W]` target-to-source map in normalized [0,1] coordinates. PlugUQ resamples the source using that map. Inputs must be normalized and resized to the model lattice.

## Synthetic example

```bash
python examples/unigradicon/run.py --device cuda
```

This generates a synthetic image pair and uses two uncertainty samples. The default output directory is `outputs/unigradicon/`.
