"""Bounded local VACE experiment. No application backend or hosted preparation.

Run with .venv-vace/bin/python experiments/vace_trial.py --help.
Private media, models, logs and results belong in ignored runs/ and models/.
"""
import argparse
from fractions import Fraction
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

import av
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mask_review
import replacement_scope

MODEL_ID = 'Wan-AI/Wan2.1-VACE-1.3B-diffusers'
MODEL_REVISION = 'ec4d2cb062b548996b179d493fdd05340de702a1'
SAM_REVISION = '2b90b9f5ceec907a1c18123530e92e794ad901a4'
PACKAGES = ('torch', 'torchvision', 'diffusers', 'transformers', 'accelerate', 'SAM-2', 'av', 'numpy', 'Pillow', 'ftfy', 'wcwidth')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + '\n')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def runtime():
    import torch
    if platform.system() != 'Darwin' or platform.machine() != 'arm64' or not torch.backends.mps.is_available():
        raise ValueError('Requires native ARM64 macOS and an available PyTorch MPS device.')
    return {'machine': platform.machine(), 'macos': platform.mac_ver()[0], 'device': 'mps',
            'packages': {p: importlib.metadata.version(p) for p in PACKAGES},
            'worker_sha256': sha(__file__), 'sam_revision': SAM_REVISION,
            'sam_source': inventory(ROOT/'models/sam2-local/sam2', suffixes={'.py', '.yaml'})}


def inventory(directory, suffixes=None):
    return {str(p.relative_to(directory)): sha(p) for p in sorted(Path(directory).rglob('*'))
            if p.is_file() and '.cache' not in p.parts and (suffixes is None or p.suffix in suffixes)}


def source_info(path):
    rotation = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream_side_data=rotation', '-of', 'json', str(path)], text=True))
    if any(abs(d.get('rotation', 0)) > .01 for s in rotation.get('streams', []) for d in s.get('side_data_list', [])):
        raise ValueError('Rotated input is unsupported; do not silently normalize it.')
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1 or len(container.streams.audio) != 1:
            raise ValueError('This experiment requires one video and one original audio stream.')
        stream = container.streams.video[0]
        rate = stream.base_rate or stream.guessed_rate or stream.average_rate
        if not rate or not 1 <= float(rate) <= 120:
            raise ValueError('Unsupported frame rate.')
        pts = []
        for i, frame in enumerate(container.decode(video=0)):
            if frame.time is None or abs(float(frame.time)-i/float(rate)) > .001:
                raise ValueError('Requires CFR with timestamps starting at zero; no implicit resampling.')
            pts.append([frame.pts, str(frame.time_base)])
        return {'fps': str(rate), 'total_frames': len(pts), 'source_size': [stream.width, stream.height], 'source_pts': pts}


def validate(config):
    n, start = config['num_frames'], config['start_frame']
    rate = Fraction(config['fps'])
    if n % 4 != 1 or not 2 <= n/float(rate) <= 3:
        raise ValueError('Choose 2–3 seconds with 4k+1 frames, without a generated hold.')
    if start/float(rate) < 7 or start+n > config['total_frames']:
        raise ValueError('The bounded experiment must fit the source entirely after 7 seconds.')
    x, y, w, h = config['crop']
    sw, sh = config['source_size']
    if min(x, y) < 0 or min(w, h) <= 0 or x+w > sw or y+h > sh:
        raise ValueError('Crop exceeds source.')
    if any(s < 16 or s % 16 for s in config['size']):
        raise ValueError('Inference dimensions must be positive multiples of 16.')
    if not 1 <= config.get('steps', 20) <= 50 or max(config['size']) > 832:
        raise ValueError('Keep the experiment bounded to at most 50 steps and 832 pixels per side.')


def encode(path, frames, rate):
    with av.open(str(path), 'w') as out:
        stream = out.add_stream('libx264', rate=rate)
        stream.width, stream.height = frames[0].size
        stream.pix_fmt = 'yuv420p'
        stream.options = {'crf': '18'}
        for i, image in enumerate(frames):
            frame = av.VideoFrame.from_image(image.convert('RGB'))
            frame.pts, frame.time_base = i, 1/rate
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def prepare(args):
    folder = args.folder.resolve()
    if (folder/'vace-config.json').exists():
        raise ValueError('Use a new run directory; do not overwrite an existing attempt.')
    config = source_info(args.source)
    config.update({'schema': 1, 'model_id': MODEL_ID, 'revision': MODEL_REVISION,
        'conditioning_mode': 'inpaint_gray_127',
        'start_frame': args.start_frame, 'num_frames': args.frames, 'crop': args.crop,
        'size': args.size, 'steps': args.steps, 'seed': 42, 'guidance': 5.0,
        'dtype': 'float16', 'vae_dtype': 'float32', 'conditioning_scale': 1.0,
        'target': 'Only the individually prompted visible person; exclude foreground occluders and all other people.',
        'points': args.points, 'labels': args.labels, 'consent_recorded': args.consent,
        'negative_prompt': 'identity drift, gray hair, cap, glasses, red jersey, extra people, deformed hands, flicker, text, watermark'})
    validate(config)
    if not args.consent or not args.points or len(args.points)//2 != len(args.labels):
        raise ValueError('Record consent and supply paired point coordinates and labels for target selection.')
    folder.mkdir(parents=True, exist_ok=True)
    for name in ('frames', 'masks', 'sam-frames'):
        (folder/name).mkdir()
    shutil.copyfile(args.source, folder/'upload.mp4')
    if args.reference.resolve() != folder/'reference.png':
        Image.open(args.reference).convert('RGB').save(folder/'reference.png')
    (folder/'prompt.txt').write_text(args.prompt.read_text())
    write(folder/'vace-config.json', config)
    replacement_scope.configure(folder, 7)
    x, y, w, h = config['crop']
    with av.open(str(folder/'upload.mp4')) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if args.start_frame <= i < args.start_frame+args.frames:
                image = frame.to_image().crop((x, y, x+w, y+h)).resize(tuple(args.size), Image.Resampling.LANCZOS)
                j = i-args.start_frame
                image.save(folder/'frames'/f'{j:05}.png')
                image.save(folder/'sam-frames'/f'{j:05}.jpg', quality=98)
            if i >= args.start_frame+args.frames:
                break
    segment_masks(folder, config)
    write(folder/'runtime.json', runtime())
    write(folder/'model-inventory.json', {'revision': MODEL_REVISION,
        'vace': inventory(ROOT/'models/wan-vace-1.3b'), 'sam_checkpoint': sha(ROOT/'models/sam2.1_hiera_small.pt')})
    review_preview(folder, config)
    write(folder/'status.json', {'status': 'review_required', 'fingerprint': mask_review.fingerprint(folder)})
    print(json.dumps(mask_review.state(folder), indent=2))


def segment_masks(folder, config):
    import cv2
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    # The optional hole-filling extension is CUDA-only. This is mask
    # postprocessing, not a content analyzer. No model/content checks are removed.
    device = config.get('segmentation_device', 'mps')
    if device == 'cpu':
        torch.set_num_threads(8)
    predictor = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_s.yaml',
        str(ROOT/'models/sam2.1_hiera_small.pt'), device=device, apply_postprocessing=False)
    started = time.monotonic()
    with torch.inference_mode():
        state = predictor.init_state(str(folder/'sam-frames'), offload_video_to_cpu=True, offload_state_to_cpu=True)
        for anchor in config.get('segmentation_anchors', [{'frame': 0, 'points': config['points'], 'labels': config['labels']} ]):
            predictor.add_new_points_or_box(state, frame_idx=anchor['frame'], obj_id=1,
                points=np.array(anchor['points'], dtype=np.float32).reshape(-1, 2), labels=np.array(anchor['labels']),
                box=np.array(anchor['box'], dtype=np.float32) if 'box' in anchor else None)
        for idx, ids, logits in predictor.propagate_in_video(state):
            if ids != [1]:
                raise ValueError('Unexpected SAM object IDs.')
            mask = (logits[0, 0] > 0).cpu().numpy().astype(np.uint8)*255
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            count, components, stats, _ = cv2.connectedComponentsWithStats((mask == 0).astype(np.uint8))
            for component in range(1, count):
                left, top, width, height, area = stats[component]
                if area <= 128 and left > 0 and top > 0 and left+width < mask.shape[1] and top+height < mask.shape[0]:
                    mask[components == component] = 255
            if not mask.any():
                raise ValueError(f'Target lost at frame {idx}; repair and review before generation.')
            Image.fromarray(mask).save(folder/'masks'/f'{idx:05}.png')
    write(folder/'segmentation.json', {'seconds': time.monotonic()-started, 'device': device,
        'revision': SAM_REVISION, 'cuda_postprocessing': False,
        'cpu_postprocessing': '3x3 close, fill enclosed holes <=128 model pixels',
        'method': 'SAM2.1 small video propagation, object 1 only'})


def review_preview(folder, config):
    frames = []
    inpaint = config.get('conditioning_mode') == 'inpaint_gray_127'
    if inpaint:
        (folder/'conditioning').mkdir(exist_ok=True)
    for i in range(config['num_frames']):
        source = Image.open(folder/'frames'/f'{i:05}.png').convert('RGB')
        mask = np.asarray(Image.open(folder/'masks'/f'{i:05}.png').convert('L'))
        overlay = np.asarray(source).copy()
        overlay[mask > 0] = (overlay[mask > 0]*.55 + np.array([0, 255, 100])*.45).astype(np.uint8)
        conditioning = inpaint_frame(source, mask) if inpaint else source
        if inpaint:
            conditioning.save(folder/'conditioning'/f'{i:05}.png')
        canvas = Image.new('RGB', (source.width*(4 if inpaint else 3), source.height+24))
        canvas.paste(source, (0, 24))
        canvas.paste(Image.fromarray(overlay), (source.width, 24))
        canvas.paste(Image.fromarray(mask).convert('RGB'), (source.width*2, 24))
        if inpaint:
            canvas.paste(conditioning, (source.width*3, 24))
        ImageDraw.Draw(canvas).text((5, 5), f'Frame {i:02} | source {(config["start_frame"]+i)/float(Fraction(config["fps"])):.3f}s | RGB / overlay / mask' + (' / inpainting input' if inpaint else ''), fill='white')
        frames.append(canvas)
    encode(folder/'review.mp4', frames, Fraction(config['fps']))
    # Every frame, not a temporal sample. These aid inspection, never approval.
    for start in range(0, len(frames), 8):
        sheet = Image.new('RGB', (frames[0].width, frames[0].height*8))
        for row, image in enumerate(frames[start:start+8]):
            sheet.paste(image, (0, image.height*row))
        sheet.save(folder/f'review-all-{start:03}.png')


def inpaint_frame(source, mask):
    """VACE inpainting expects missing content gray, not the old identity.

    The upstream guide specifies RGB 127 for missing regions. Retain raw RGB
    separately for selection, review and final composition.
    """
    rgb = np.asarray(source.convert('RGB'))
    mask = np.asarray(mask)
    if mask.shape != rgb.shape[:2] or not np.isin(mask, [0, 255]).all():
        raise ValueError('Inpainting requires an aligned binary generation mask.')
    return Image.fromarray(np.where((mask > 0)[..., None], 127, rgb).astype(np.uint8))


def inference_frames(folder, config):
    if config.get('conditioning_mode') != 'inpaint_gray_127':
        raise ValueError('Prepare and review gray inpainting inputs; raw person RGB is a repaint condition.')
    frames = []
    for i in range(config['num_frames']):
        source = Image.open(folder/'frames'/f'{i:05}.png').convert('RGB')
        mask = np.asarray(Image.open(folder/'masks'/f'{i:05}.png').convert('L'))
        conditioning = Image.open(folder/'conditioning'/f'{i:05}.png').convert('RGB')
        if not np.array_equal(np.asarray(conditioning), np.asarray(inpaint_frame(source, mask))):
            raise ValueError(f'Inpainting input differs from its reviewed source/mask at frame {i}.')
        frames.append(conditioning)
    return frames


def repair(args):
    """Add reviewed interior polygons, interpolated between explicit frame anchors.

    Intended for repairing face/clothing holes, never expanding across occluders.
    Anchors and polygons are saved in the hash-bound configuration.
    """
    import cv2
    folder = args.folder.resolve()
    if (folder/'attempt.json').exists():
        raise ValueError('Keep attempted runs immutable; prepare another run.')
    (folder/'mask-review.json').unlink(missing_ok=True)
    config = read(folder/'vace-config.json')
    anchors = read(args.polygons)
    keys = sorted(int(k) for k in anchors)
    if keys[0] != 0 or keys[-1] != config['num_frames']-1:
        raise ValueError('Repair needs anchors at both segment endpoints.')
    for i in range(config['num_frames']):
        lo = max(k for k in keys if k <= i)
        hi = min(k for k in keys if k >= i)
        a, b = np.array(anchors[str(lo)], dtype=float), np.array(anchors[str(hi)], dtype=float)
        if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2:
            raise ValueError('All polygons must have matching ordered vertices.')
        polygon = np.round(a if lo == hi else a+(b-a)*(i-lo)/(hi-lo)).astype(np.int32)
        path = folder/'masks'/f'{i:05}.png'
        mask = np.asarray(Image.open(path).convert('L')).copy()
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)
        cv2.fillPoly(mask, [polygon], 255)
        count, components, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
        if count > 1:
            mask[components != 1+np.argmax(stats[1:, cv2.CC_STAT_AREA])] = 0
        Image.fromarray(mask).save(path)
    config.setdefault('repairs', []).append({'method': 'Fill enclosed SAM holes, interpolate manually inspected interior polygons, retain target component', 'anchors': anchors})
    write(folder/'vace-config.json', config)
    write(folder/'runtime.json', runtime())
    review_preview(folder, config)
    print(json.dumps(mask_review.state(folder), indent=2))


def verify_runtime(folder):
    if runtime() != read(folder/'runtime.json'):
        raise ValueError('Runtime changed. Prepare a new review for this runtime.')
    expected = read(folder/'model-inventory.json')
    actual = {'revision': MODEL_REVISION, 'vace': inventory(ROOT/'models/wan-vace-1.3b'),
              'sam_checkpoint': sha(ROOT/'models/sam2.1_hiera_small.pt')}
    if expected != actual or not actual['vace']:
        raise ValueError('Model inventory changed or empty. Provision and review again.')


def infer(args):
    folder = args.folder.resolve()
    if (folder/'attempt.json').exists():
        raise ValueError('An attempt already exists. No automatic inference retries; prepare a separate run.')
    config = read(folder/'vace-config.json')
    validate(config)
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') != '0':
        raise ValueError('Disable implicit MPS CPU fallback for this measured experiment.')
    mask_review.require_approved(folder)
    verify_runtime(folder)
    if os.environ.get('VACE_NETWORK_DENIED') != '1':
        raise ValueError('Run via sandbox-exec with (deny network*) and VACE_NETWORK_DENIED=1. See documentation.')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    import resource
    import torch
    from diffusers import AutoencoderKLWan, WanVACEPipeline, UniPCMultistepScheduler
    started = time.monotonic()
    report = {'status': 'running', 'device': 'mps', 'steps_completed': 0, 'started_at': time.time(),
              'resolution': config['size'], 'frames_requested': config['num_frames'], 'mps_fallback': False}
    write(folder/'attempt.json', report)
    stage = 'load_models'
    try:
        model = ROOT/'models/wan-vace-1.3b'
        vae = AutoencoderKLWan.from_pretrained(model, subfolder='vae', torch_dtype=torch.float32, local_files_only=True)
        pipe = WanVACEPipeline.from_pretrained(model, vae=vae, torch_dtype=torch.float16, local_files_only=True)
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
        pipe.vae.enable_tiling()
        pipe.to('mps')
        report['load_seconds'] = time.monotonic()-started
        def progress(pipeline, i, timestep, data):
            torch.mps.synchronize()
            report.update(steps_completed=i+1, elapsed_seconds=time.monotonic()-started,
                mps_driver_bytes=torch.mps.driver_allocated_memory(), mps_current_bytes=torch.mps.current_allocated_memory())
            write(folder/'attempt.json', report)
            print(json.dumps(report), flush=True)
            return data
        stage = 'pipeline'
        frames = inference_frames(folder, config)
        masks = [Image.open(folder/'masks'/f'{i:05}.png').convert('RGB') for i in range(config['num_frames'])]
        with torch.inference_mode():
            output = pipe(prompt=(folder/'prompt.txt').read_text(), negative_prompt=config['negative_prompt'],
                video=frames, mask=masks, reference_images=[Image.open(folder/'reference.png').convert('RGB')],
                width=config['size'][0], height=config['size'][1], num_frames=config['num_frames'],
                num_inference_steps=config['steps'], guidance_scale=config['guidance'],
                conditioning_scale=config['conditioning_scale'], generator=torch.Generator(device='cpu').manual_seed(config['seed']),
                callback_on_step_end=progress, output_type='np').frames[0]
        torch.mps.synchronize()
        if len(output) != config['num_frames'] or not np.isfinite(output).all():
            raise ValueError('Invalid output length or nonfinite pixels; reject, do not pad or retime.')
        (folder/'generated').mkdir()
        for i, frame in enumerate(output):
            Image.fromarray((np.clip(frame, 0, 1)*255).round().astype(np.uint8)).save(folder/'generated'/f'{i:05}.png')
        encode(folder/'generated.mp4', [Image.open(p) for p in sorted((folder/'generated').glob('*.png'))], Fraction(config['fps']))
        report.update(status='generated', frames_returned=len(output))
    except BaseException as error:
        report.update(status='failed', stage=stage, error_type=type(error).__name__, error=str(error))
        (folder/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        report.update(elapsed_seconds=time.monotonic()-started,
            process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            mps_driver_bytes=torch.mps.driver_allocated_memory(), mps_current_bytes=torch.mps.current_allocated_memory())
        write(folder/'attempt.json', report)


def composite(source, generated, mask):
    """Binary alpha. Exact source RGB outside the current target silhouette."""
    if source.shape != generated.shape or mask.shape != source.shape[:2]:
        raise ValueError('Composition requires aligned dimensions.')
    return np.where((mask > 0)[..., None], generated, source).astype(np.uint8)


def assemble(args):
    folder = args.folder.resolve()
    config = read(folder/'vace-config.json')
    validate(config)
    mask_review.require_approved(folder)
    if read(folder/'attempt.json')['status'] != 'generated':
        raise ValueError('No completed generation to assemble.')
    if len(list((folder/'generated').glob('*.png'))) != config['num_frames']:
        raise ValueError('Reject generated short or long tails.')
    x, y, w, h = config['crop']
    rate = Fraction(config['fps'])
    master = folder/'composite-silent.nut'
    # RGB FFV1 master preserves decoded source pixels outside the binary mask.
    with av.open(str(folder/'upload.mp4')) as source, av.open(str(master), 'w') as out:
        stream = out.add_stream('ffv1', rate=rate)
        stream.width, stream.height = config['source_size']
        stream.pix_fmt = 'bgr0'
        stream.codec_context.time_base = Fraction(config['source_pts'][0][1])
        stream.time_base = stream.codec_context.time_base
        for i, frame in enumerate(source.decode(video=0)):
            rgb = frame.to_ndarray(format='rgb24')
            idx = i-config['start_frame']
            if 0 <= idx < config['num_frames']:
                generated = np.asarray(Image.open(folder/'generated'/f'{idx:05}.png').convert('RGB').resize((w, h), Image.Resampling.LANCZOS))
                mask = np.asarray(Image.open(folder/'masks'/f'{idx:05}.png').convert('L').resize((w, h), Image.Resampling.NEAREST))
                rgb[y:y+h, x:x+w] = composite(rgb[y:y+h, x:x+w], generated, mask)
            result = av.VideoFrame.from_ndarray(rgb, format='rgb24')
            result.pts, result.time_base = frame.pts, frame.time_base
            for packet in stream.encode(result):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    # Complete original source audio, copied once after full timeline assembly.
    video = folder/'composite-preview-silent.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(master),
        '-map', '0:v:0', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
        '-fps_mode', 'passthrough', '-enc_time_base:v', config['source_pts'][0][1],
        '-video_track_timescale', str(Fraction(config['source_pts'][0][1]).denominator),
        '-movflags', '+faststart', str(video)], check=True)
    from audio_workflow import finish_preview
    finish_preview(video, folder, restore_timing=False)
    write(folder/'composition.json', {'master': master.name, 'prefix_protected_until_seconds': 7,
        'edited_frames': [config['start_frame'], config['start_frame']+config['num_frames']],
        'audio': 'Complete original audio packet copy. Verify packet data and timestamps before delivery.',
        'limitation': 'Binary source silhouette constrains new hair/clothing extent. H264 preview is lossy.'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('folder', type=Path)
    prep.add_argument('--source', type=Path, required=True)
    prep.add_argument('--reference', type=Path, required=True)
    prep.add_argument('--prompt', type=Path, required=True)
    prep.add_argument('--start-frame', type=int, required=True)
    prep.add_argument('--frames', type=int, default=65)
    prep.add_argument('--crop', type=int, nargs=4, required=True, metavar=('X', 'Y', 'W', 'H'))
    prep.add_argument('--size', type=int, nargs=2, default=[432, 240])
    prep.add_argument('--points', type=float, nargs='+', required=True)
    prep.add_argument('--labels', type=int, choices=[0, 1], nargs='+', required=True)
    prep.add_argument('--steps', type=int, default=20)
    prep.add_argument('--consent', action='store_true')
    rev = sub.add_parser('review')
    rev.add_argument('folder', type=Path)
    rev.add_argument('--fingerprint', required=True)
    rev.add_argument('--note', required=True)
    rev.add_argument('--approve', action='store_true')
    fix = sub.add_parser('repair')
    fix.add_argument('folder', type=Path)
    fix.add_argument('--polygons', required=True, type=Path)
    for command in ('infer', 'assemble', 'status'):
        sub.add_parser(command).add_argument('folder', type=Path)
    args = parser.parse_args()
    if args.command == 'review':
        print(json.dumps(mask_review.review(args.folder, args.approve, args.note, args.fingerprint), indent=2))
    elif args.command == 'status':
        print(json.dumps(mask_review.state(args.folder), indent=2))
    else:
        {'prepare': prepare, 'repair': repair, 'infer': infer, 'assemble': assemble}[args.command](args)


if __name__ == '__main__':
    main()
