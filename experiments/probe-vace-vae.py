"""Compare CPU/MPS VAE reconstruction of one synthetic frame. No video generation."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.vace_trial import MODEL_ID, MODEL_REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    import torch
    from diffusers import AutoencoderKLWan
    if platform.machine() != 'arm64' or not torch.backends.mps.is_available():
        raise ValueError('Use native ARM64 Python with MPS available.')
    torch.set_num_threads(8)
    torch.manual_seed(42)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 240), torch.linspace(0, 1, 432), indexing='ij')
    image = torch.stack([xx, yy, .5+.5*torch.sin(xx*50)])[None, :, None]*2-1
    vae = AutoencoderKLWan.from_pretrained(ROOT/'models/wan-vace-1.3b', subfolder='vae',
        torch_dtype=torch.float32, local_files_only=True)
    vae.enable_tiling()
    report = {'model_id': MODEL_ID, 'revision': MODEL_REVISION,
        'torch': torch.__version__, 'diffusers': importlib.metadata.version('diffusers'),
        'input_shape': list(image.shape), 'dtype': 'float32', 'synthetic_input': True, 'tiling': True,
        'note': 'Single-frame numerical comparison. Does not isolate temporal sequences, FP16 denoising, identity or motion. Timings are not a controlled performance benchmark.'}
    def difference(a, b):
        a, b = a.float().cpu(), b.float().cpu()
        return {'mean_abs': float((a-b).abs().mean()), 'max_abs': float((a-b).abs().max()),
            'relative_l2': float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(a).clamp_min(1e-12))}
    with torch.inference_mode():
        started = time.monotonic()
        cpu_latents = vae.encode(image).latent_dist.mode()
        cpu_output = vae.decode(cpu_latents).sample
        report['cpu_seconds'] = time.monotonic()-started
        vae.to('mps')
        started = time.monotonic()
        mps_latents = vae.encode(image.to('mps')).latent_dist.mode()
        mps_output = vae.decode(mps_latents).sample
        torch.mps.synchronize()
        report['mps_seconds'] = time.monotonic()-started
        report['encoded_latents_cpu_vs_mps'] = difference(cpu_latents, mps_latents)
        report['roundtrip_cpu_vs_mps'] = difference(cpu_output, mps_output)
        cross_output = vae.decode(cpu_latents.to('mps')).sample
        torch.mps.synchronize()
        report['cpu_latents_decode_cpu_vs_mps'] = difference(cpu_output, cross_output)
        report['finite'] = bool(torch.isfinite(mps_output).all().cpu())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
