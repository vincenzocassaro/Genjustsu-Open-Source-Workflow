"""Load the pinned VACE pipeline on MPS without generating images or video."""
import argparse
import json
from pathlib import Path
import platform
import resource
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.vace_trial import MODEL_ID, MODEL_REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path, help='Private output JSON under runs/')
    args = parser.parse_args()
    import torch
    from diffusers import AutoencoderKLWan, WanVACEPipeline, UniPCMultistepScheduler
    if platform.machine() != 'arm64' or not torch.backends.mps.is_available():
        raise ValueError('Use native ARM64 Python with MPS available.')
    started = time.monotonic()
    report = {'model_id': MODEL_ID, 'revision': MODEL_REVISION, 'device': 'mps',
              'stage': 'load', 'torch': torch.__version__}
    try:
        # Wan's optional text dependency is needed even when model loading works.
        # Exercise the real prompt-cleaning path before loading gigabytes of weights.
        from diffusers.pipelines.wan.pipeline_wan_vace import prompt_clean
        if prompt_clean('  A man in a blue shirt.  ') != 'A man in a blue shirt.':
            raise ValueError('Wan prompt preprocessing failed.')
        report['prompt_preprocessing'] = 'passed'
        model = ROOT/'models/wan-vace-1.3b'
        vae = AutoencoderKLWan.from_pretrained(model, subfolder='vae', torch_dtype=torch.float32, local_files_only=True)
        pipe = WanVACEPipeline.from_pretrained(model, vae=vae, torch_dtype=torch.float16, local_files_only=True)
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
        pipe.vae.enable_tiling()
        report['stage'] = 'move_to_mps'
        pipe.to('mps')
        torch.mps.synchronize()
        report['status'] = 'models_loaded_no_generation'
    except BaseException as error:
        report.update(status='failed', error_type=type(error).__name__, error=str(error))
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        report.update(elapsed_seconds=time.monotonic()-started,
            process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            mps_driver_bytes=torch.mps.driver_allocated_memory())
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
