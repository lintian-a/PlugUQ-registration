"""Run pretrained uniGradICON + PlugUQ on image files or a synthetic image pair."""
import argparse
import hashlib
import importlib.metadata
import json
import random
from pathlib import Path
import sys
import time
import urllib.request
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pluguq import estimate_uncertainty
from pluguq.perturbations import RandTranslation, RandomDeform
from adapter import UniGradICONAdapter

CHECKPOINT_URL = 'https://github.com/uncbiag/uniGradICON/releases/download/unigradicon_weights/Step_2_final.trch'
CHECKPOINT_SHA256 = '1fcfa02214540915cad7b768570add2b4247c22c516d75a21e0e8258f50254a6'


def checkpoint(path):
    path = path.expanduser().resolve()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f'Downloading official pretrained weights (~270 MiB) to {path}', flush=True)
        urllib.request.urlretrieve(CHECKPOINT_URL, path)
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError('Checkpoint does not match the official weights used by this example')
    return path


def load_image(path, modality, device, mask_path=None):
    """Normalize an ITK image and resize its array to the model lattice."""
    import itk
    import unigradicon
    image = itk.imread(str(path))
    array = itk.array_from_image(image)
    if image.GetImageDimension() != 3 or array.ndim != 3:
        raise ValueError(f'{path}: expected a scalar 3D image')
    if not np.isfinite(array).all():
        raise ValueError(f'{path}: image contains nonfinite intensities')
    mask = None
    if mask_path is not None:
        mask = itk.imread(str(mask_path))
        mask_array = itk.array_from_image(mask)
        if mask.GetImageDimension() != 3 or mask_array.shape != array.shape:
            raise ValueError(f'{mask_path}: mask must match the scalar 3D image shape')
        if not np.isfinite(mask_array).all() or not (mask_array > 0).any():
            raise ValueError(f'{mask_path}: mask must be finite and contain positive foreground')
        for name, a, b in (
            ('spacing', image.GetSpacing(), mask.GetSpacing()),
            ('origin', image.GetOrigin(), mask.GetOrigin()),
            ('direction', itk.array_from_matrix(image.GetDirection()),
             itk.array_from_matrix(mask.GetDirection()))):
            if not np.allclose(a, b, rtol=0, atol=1e-5):
                raise ValueError(f'{mask_path}: mask {name} must match the image')
        binary_mask = itk.image_from_array((mask_array > 0).astype(np.float32))
        binary_mask.CopyInformation(image)
        mask = binary_mask
    if modality == 'normalized':
        if array.min() < -1e-6 or array.max() > 1 + 1e-6:
            raise ValueError(f'{path}: normalized inputs must be in [0,1]')
        normalized = itk.image_from_array(array.astype(np.float32))
        normalized.CopyInformation(image)
        if mask is not None:
            normalized = unigradicon.apply_mask(normalized, mask)
    else:
        normalized = unigradicon.preprocess(image, modality=modality, mask=mask)
    tensor = torch.from_numpy(itk.array_from_image(normalized).copy()).float()[None, None]
    tensor = torch.nn.functional.interpolate(
        tensor, size=(175, 175, 175), mode='trilinear', align_corners=False)
    if not torch.isfinite(tensor).all():
        raise ValueError(f'{path}: normalization produced nonfinite intensities')
    metadata = dict(path=str(path), modality=modality,
                    mask_path=str(mask_path) if mask_path is not None else None,
                    array_shape=list(array.shape), spacing=list(image.GetSpacing()),
                    origin=list(image.GetOrigin()),
                    direction=itk.array_from_matrix(image.GetDirection()).tolist())
    return tensor.to(device), metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Moving scalar 3D image (e.g. NIfTI)')
    parser.add_argument('--target', type=Path, help='Fixed scalar 3D image (e.g. NIfTI)')
    parser.add_argument('--source-modality', choices=['mri', 'ct', 'normalized'], help='Required with --source')
    parser.add_argument('--target-modality', choices=['mri', 'ct', 'normalized'], help='Required with --target')
    parser.add_argument('--source-mask', type=Path, help='Source foreground mask on the source image grid')
    parser.add_argument('--target-mask', type=Path, help='Target foreground mask on the target image grid')
    parser.add_argument('--perturbation', choices=['translation', 'deformation'], default='translation')
    parser.add_argument('--deterministic', action='store_true', help='Use deterministic kernels and disable TF32')
    parser.add_argument('--samples', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--weights', type=Path, help='Official checkpoint; downloaded here if absent')
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/unigradicon'))
    parser.add_argument('--return-inverse', action='store_true')
    args = parser.parse_args()
    if (args.source is None) != (args.target is None):
        parser.error('--source and --target must be supplied together')
    if args.source is not None:
        if args.source_modality is None or args.target_modality is None:
            parser.error('image inputs require --source-modality and --target-modality')
        for name in ('source', 'target'):
            path = getattr(args, name).expanduser().resolve()
            if not path.is_file():
                parser.error(f'{name} image does not exist: {path}')
            setattr(args, name, path)
    elif args.source_modality is not None or args.target_modality is not None:
        parser.error('modality options require --source and --target')
    for name in ('source_mask', 'target_mask'):
        path = getattr(args, name)
        if path is not None:
            if args.source is None:
                parser.error('mask options require --source and --target')
            path = path.expanduser().resolve()
            if not path.is_file():
                parser.error(f'{name} does not exist: {path}')
            setattr(args, name, path)
    if args.samples < 1 or args.batch_size < 1:
        parser.error('samples and batch-size must be positive')
    if not 0 <= args.seed < 2**32:
        parser.error('seed must be in 0..2**32-1')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; select --device cpu')
    import unigradicon
    from icon_registration import config
    from icon_registration.mermaidlite import compute_warped_image_multiNC
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    config.device = device
    output = args.output_dir.expanduser().resolve()
    weights = checkpoint(args.weights or output / 'weights/Step_2_final.trch')
    network = unigradicon.get_unigradicon(weights_location=str(weights)).to(device).eval()
    if tuple(network.identity_map.shape[2:]) != (175, 175, 175):
        raise ValueError('This example expects the standard 175-cube model')
    inputs = None
    if args.source is not None:
        source, source_info = load_image(args.source, args.source_modality, device, args.source_mask)
        target, target_info = load_image(args.target, args.target_modality, device, args.target_mask)
        inputs = dict(source=source_info, target=target_info)
    else:
        axis = torch.linspace(-1, 1, 175, device=device)
        d, h, w = torch.meshgrid(axis, axis, axis, indexing='ij')
        source = (torch.exp(-6 * (d*d + h*h + w*w))
                  + .3 * torch.exp(-30 * ((w-.3)**2 + (h+.2)**2 + d*d)))[None, None]
        source = source / source.max()
        target = torch.roll(source, shifts=3, dims=2)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.perturbation == 'deformation':
        perturbation = RandomDeform(num_control_points=[10, 10, 10], max_displacement=12.5)
        perturbation_info = dict(type='deformation', num_control_points=[10, 10, 10], max_displacement=12.5)
    else:
        perturbation = RandTranslation((.02, .02, .02))
        perturbation_info = dict(type='translation', translate_range=[.02, .02, .02])
    started = time.perf_counter()
    result = estimate_uncertainty(
        UniGradICONAdapter(network), source, target,
        perturbation, samples=args.samples,
        batch_size=args.batch_size, return_inverse=args.return_inverse)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    for value in vars(result).values():
        if value is not None and not torch.isfinite(value).all():
            raise RuntimeError('A model output contains nonfinite values')
    expected = compute_warped_image_multiNC(
        source, result.reference_mapping, network.spacing, 1, zero_boundary=True)
    warp_error = float((expected.cpu() - result.warped_source).abs().max())
    if warp_error > 2e-5:
        raise RuntimeError(f'Warping conventions differ: max error {warp_error}')
    summary = dict(unigradicon=importlib.metadata.version('unigradicon'),
                   torch=torch.__version__, seed=args.seed, samples=args.samples,
                   batch_size=args.batch_size, device=str(device), return_inverse=args.return_inverse,
                   uncertainty_shape=list(result.uncertainty.shape),
                   uncertainty_min=float(result.uncertainty.min()),
                   uncertainty_max=float(result.uncertainty.max()),
                   official_warper_max_error=warp_error, seconds=elapsed,
                   checkpoint_sha256=CHECKPOINT_SHA256,
                   scope='Pretrained feedforward uncertainty on image files' if inputs else
                         'Pretrained feedforward integration on synthetic images',
                   inputs=inputs, output_lattice=[175, 175, 175],
                   uncertainty_units='normalized [0,1] mapping coordinates',
                   perturbation=perturbation_info, deterministic=args.deterministic)
    if device.type == 'cuda':
        summary['peak_gpu_mib'] = torch.cuda.max_memory_allocated() / 1024**2
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'outputs.npz', source=source.cpu().numpy(),
                        target=target.cpu().numpy(), warped_source=result.warped_source.numpy(),
                        uncertainty=result.uncertainty.numpy(),
                        reference_mapping=result.reference_mapping.cpu().numpy())
    np.save(output / 'uncertainty.npy', result.uncertainty.numpy()[0, 0])
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + chr(10))
    print(json.dumps(summary, indent=2))
    print(f'Saved {output / "outputs.npz"}')


if __name__ == '__main__':
    main()
