"""Local FaceFusion adapter. The official CLI keeps its content checks enabled."""
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import math
import os
import platform
import signal
import shutil
import subprocess
import threading
import uuid

import av
from PIL import Image, ImageOps
from config import ROOT, setting

REVISION = 'decc6c9d8f8e014878624452c6e8fe208726b4ec'
MODEL = 'inswapper_128_fp16'
OFFLINE_PROFILE = '(version 1)(allow default)(deny network*)'
_processes = {}
_lock = threading.Lock()


def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def runtime():
    directory = Path(setting('FACEFUSION_DIR', str(Path.home()/'Code'/'FaceFusion'))).expanduser().resolve()
    python = directory/'.venv/bin/python'
    if not python.is_file() or not (directory/'facefusion.py').is_file():
        raise ValueError('FaceFusion is not installed. Run bash setup-facefusion.sh first.')
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        raise ValueError('This FaceFusion profile requires native ARM64 Python on Apple Silicon.')
    if not shutil.which('sandbox-exec'):
        raise ValueError('macOS sandbox-exec is required to enforce offline inference.')
    revision = subprocess.check_output(['git', '-C', str(directory), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION or subprocess.run(['git', '-C', str(directory), 'diff', '--quiet', 'HEAD', '--']).returncode:
        raise ValueError('FaceFusion must use the unmodified pinned 3.9.2 source. Run setup-facefusion.sh.')
    try:
        manifest = json.loads((directory/'.tein-models.json').read_text())
        if manifest['revision'] != revision or not manifest['files']:
            raise ValueError('Invalid FaceFusion model inventory.')
        for name, expected in manifest['files'].items():
            path = directory/name
            if not path.is_file() or digest(path) != expected:
                raise ValueError('FaceFusion model inventory changed. Run setup-facefusion.sh --download-models.')
    except (OSError, KeyError, json.JSONDecodeError) as error:
        raise ValueError('Provision FaceFusion weights with setup-facefusion.sh --download-models.') from error
    probe = json.loads(subprocess.check_output([str(python), '-c',
        'import json,platform,onnxruntime as ort;print(json.dumps({"machine":platform.machine(),"providers":ort.get_available_providers()}))'], text=True))
    if probe['machine'] != 'arm64':
        raise ValueError('The FaceFusion interpreter must be ARM64, without Rosetta.')
    if 'CoreMLExecutionProvider' not in probe['providers']:
        raise ValueError('The FaceFusion environment does not expose CoreMLExecutionProvider.')
    return directory, python, digest(directory/'.tein-models.json')


def inspect_source(path, start, anchor):
    start, anchor = float(start), float(anchor)
    if not all(math.isfinite(x) and x >= 0 for x in (start, anchor)):
        raise ValueError('Start and target anchor must be finite, nonnegative seconds.')
    with av.open(str(path)) as source:
        if len(source.streams.video) != 1 or len(source.streams.audio) != 1:
            raise ValueError('Local mode currently requires one video and one original audio track.')
        stream = source.streams.video[0]
        # Container averages include the final sample's duration, which may differ
        # even when every decoded frame has a regular timestamp. Validate the
        # codec cadence against all frame timestamps instead of resampling.
        rate = stream.base_rate or stream.guessed_rate or stream.average_rate
        if not rate or not 1 <= float(rate) <= 120:
            raise ValueError('Unsupported source frame rate.')
        width, height = stream.width, stream.height
        if width % 2 or height % 2:
            raise ValueError('Local MP4 export requires even source dimensions.')
        count = 0
        for frame in source.decode(video=0):
            if frame.time is None or abs(float(frame.time)-count/float(rate)) > .001:
                raise ValueError('Local mode currently requires constant frame rate and video timestamps starting at zero.')
            count += 1
    duration = count/float(rate)
    if start >= duration or anchor >= duration:
        raise ValueError('Start and target anchor must be before the end of the video.')
    if math.ceil(start*float(rate)-1e-8) >= count:
        raise ValueError('There is no editable source frame at or after the requested start.')
    rotation = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream_side_data=rotation', '-of', 'json', str(path)], text=True))
    if any(abs(item.get('rotation', 0)) > .01 for s in rotation.get('streams', []) for item in s.get('side_data_list', [])):
        raise ValueError('Rotated video metadata is not supported by this local profile. Use a physically oriented source.')
    return {'fps': str(rate), 'frames': count, 'width': width, 'height': height,
            'start_frame': math.ceil(start*float(rate)-1e-8),
            'reference_frame': min(count-1, round(anchor*float(rate))), 'start_seconds': start}


def command(folder, processor, output, directory, python):
    folder = Path(folder)
    config = json.loads((folder/'facefusion-config.json').read_text())
    args = [str(python), str(directory/'facefusion.py'), 'headless-run',
        '--config-path', str(folder/'facefusion.ini'),
        '--source-paths', str(folder/'facefusion-reference.png'),
        '--target-path', str(folder/'facefusion-source.mp4'), '--output-path', str(output),
        '--jobs-path', str(folder/'facefusion-jobs'), '--temp-path', str(folder/'facefusion-temp'),
        '--processors', processor, '--execution-providers', 'coreml',
        # Upstream lazy model initialization races when several cold CoreML
        # sessions compile into the same cache directory concurrently.
        '--execution-thread-count', '1',
        '--face-selector-mode', 'reference', '--face-selector-order', 'left-right',
        '--reference-frame-number', str(config['reference_frame']),
        '--reference-face-position', str(config['face_position']),
        '--reference-face-distance', str(config['face_distance']), '--face-tracker-score', '0',
        '--face-mask-types', 'box', 'occlusion', '--face-swapper-model', MODEL,
        '--trim-frame-start', str(config['start_frame']), '--trim-frame-end', str(config['frames']),
        '--output-video-fps', str(float(Fraction(config['fps']))), '--output-video-scale', '1.0',
        '--output-video-quality', '100', '--output-video-encoder', 'libx264', '--output-audio-volume', '0']
    if processor == 'face_debugger':
        args += ['--face-debugger-items', 'bounding-box', 'face-mask']
    # Constrain the worker and its children, including upstream download probes.
    return ['/usr/bin/sandbox-exec', '-p', OFFLINE_PROFILE] + args


def execute(folder, processor, output, status):
    folder = Path(folder)
    directory, python, inventory = runtime()
    config = json.loads((folder/'facefusion-config.json').read_text())
    if inventory != config['model_inventory']:
        raise ValueError('FaceFusion weights changed since target review. Prepare a new job.')
    status('FaceFusion · reviewing target selection' if processor == 'face_debugger' else 'FaceFusion · swapping selected face locally')
    # No provider credentials are passed to the worker. Provisioned weights are required.
    env = {k: v for k, v in os.environ.items() if not any(s in k for s in ('TOKEN', 'API_KEY', 'FAL_KEY', 'USERHASH'))}
    with (folder/(processor+'.log')).open('w') as log:
        process = subprocess.Popen(command(folder, processor, output, directory, python), cwd=directory,
                                   stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        with _lock:
            _processes[str(folder)] = process
        try:
            result = process.wait(timeout=6*60*60)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise RuntimeError('FaceFusion exceeded the six-hour local job limit.')
        finally:
            with _lock:
                _processes.pop(str(folder), None)
    if result or not Path(output).is_file():
        raise RuntimeError('FaceFusion did not complete. Inspect the local processor log. No cloud fallback was used.')


def stitch_tail(source_path, tail_path, target, config):
    """Put an exact-length, native-fps tail on the source timeline; never pad it."""
    rate = Fraction(config['fps'])
    count = 0
    with av.open(str(source_path)) as source, av.open(str(tail_path)) as edited, av.open(str(target), 'w') as out:
        video = edited.streams.video[0]
        if (video.width, video.height) != (config['width'], config['height']):
            raise ValueError('FaceFusion changed the source dimensions.')
        stream = out.add_stream('libx264', rate=rate)
        stream.width, stream.height = config['width'], config['height']
        stream.pix_fmt = 'yuv420p'
        stream.options = {'crf': '18', 'preset': 'fast'}
        tail = iter(edited.decode(video=0))
        for i, original in enumerate(source.decode(video=0)):
            frame = original if i < config['start_frame'] else next(tail, None)
            if frame is None:
                raise ValueError('FaceFusion tail is short; refusing to duplicate frames or change timing.')
            frame = av.VideoFrame.from_ndarray(frame.to_ndarray(format='rgb24'), format='rgb24')
            frame.pts, frame.time_base = i, 1/rate
            for packet in stream.encode(frame):
                out.mux(packet)
            count += 1
        if next(tail, None) is not None or count != config['frames']:
            raise ValueError('FaceFusion frame count differs from the reviewed source timeline.')
        for packet in stream.encode():
            out.mux(packet)


def prepare_working_video(source_path, target, config):
    """Losslessly encode decoded RGB at the verified cadence, without sampling.

    FaceFusion estimates frame counts from container averages. Source edit lists
    or a short final sample can make that average differ from the real cadence.
    A dedicated, video-only working copy prevents its reader dropping frames.
    """
    rate = Fraction(config['fps'])
    count = 0
    with av.open(str(source_path)) as source, av.open(str(target), 'w') as out:
        stream = out.add_stream('libx264rgb', rate=rate)
        stream.width, stream.height = config['width'], config['height']
        stream.pix_fmt = 'bgr24'
        stream.options = {'crf': '0', 'preset': 'fast'}
        for i, original in enumerate(source.decode(video=0)):
            frame = av.VideoFrame.from_ndarray(original.to_ndarray(format='rgb24'), format='rgb24')
            frame.pts, frame.time_base = i, 1/rate
            for packet in stream.encode(frame):
                out.mux(packet)
            count += 1
        for packet in stream.encode():
            out.mux(packet)
    if count != config['frames']:
        raise ValueError('Source changed while preparing the lossless working copy.')


def prepare(source, folder, reference, start=7, anchor=7, position=0, distance=.3, consent=False, status=print):
    folder = Path(folder).resolve()
    if not consent:
        raise ValueError('Confirm consent for the source and identity reference before preparing.')
    if int(position) != position or position < 0 or not math.isfinite(float(distance)) or not 0 < distance <= 1:
        raise ValueError('Choose a nonnegative face index and a distance in (0, 1].')
    if abs(distance*20-round(distance*20)) > 1e-6:
        raise ValueError('Face match distance must use increments of 0.05.')
    _, _, inventory = runtime()
    config = inspect_source(source, start, anchor)
    with Image.open(reference) as image:
        if getattr(image, 'n_frames', 1) != 1:
            raise ValueError('Use a single still image for the replacement identity.')
        ImageOps.exif_transpose(image).convert('RGB').save(folder/'facefusion-reference.png')
    config.update(provider='facefusion', revision=REVISION, model=MODEL, model_inventory=inventory,
                  face_position=int(position), face_distance=round(float(distance), 2), consent=True,
                  scope='face', selector_order='left-right')
    (folder/'facefusion-config.json').write_text(json.dumps(config, indent=2))
    (folder/'facefusion.ini').write_text('')
    (folder/'workflow-mode.json').write_text(json.dumps({'mode': 'facefusion'}))
    from replacement_scope import configure
    configure(folder, start)
    status('Preparing lossless RGB working video · original frames and timing')
    prepare_working_video(source, folder/'facefusion-source.mp4', config)
    execute(folder, 'face_debugger', folder/'facefusion-review-tail.mp4', status)
    stitch_tail(source, folder/'facefusion-review-tail.mp4', folder/'facefusion-review.mp4', config)
    status('Review the full target-selection preview, especially other faces and occlusions. It is not a raw SAM mask.')


def submit(folder):
    folder = Path(folder).resolve()
    from mask_review import require_approved
    require_approved(folder)
    if (folder/'generation.json').exists():
        raise ValueError('This job already has a generation attempt. Prepare a new job for a deliberate retry.')
    config = json.loads((folder/'facefusion-config.json').read_text())
    _, _, inventory = runtime()
    if inventory != config['model_inventory']:
        raise ValueError('FaceFusion weights changed. Prepare and review again.')
    ident = uuid.uuid4().hex
    try:
        with (folder/'generation.json').open('x') as saved:
            saved.write(json.dumps({'provider': 'facefusion', 'request_id': ident,
                'mode': 'face_swap', 'scope': 'face', 'video': 'facefusion-result.mp4', 'model': config['model'],
                'revision': REVISION, 'state': 'queued', 'review_fingerprint': __import__('mask_review').fingerprint(folder)}, indent=2))
    except FileExistsError as error:
        raise ValueError('This job already has a generation attempt.') from error
    return ident


def wait_and_finish(folder, request_id, status=print):
    folder = Path(folder).resolve()
    path = folder/'generation.json'
    generation = json.loads(path.read_text())
    if generation['request_id'] != request_id or generation['state'] != 'queued':
        raise ValueError('Local attempts are not automatically retried. Prepare a new job.')
    from mask_review import fingerprint, require_approved
    require_approved(folder)
    if fingerprint(folder) != generation['review_fingerprint']:
        raise ValueError('Reviewed input changed before execution.')
    generation['state'] = 'running'
    path.write_text(json.dumps(generation, indent=2))
    try:
        execute(folder, 'face_swapper', folder/'facefusion-tail.mp4', status)
        config = json.loads((folder/'facefusion-config.json').read_text())
        stitch_tail(folder/'upload.mp4', folder/'facefusion-tail.mp4', folder/'facefusion-result.mp4', config)
        status('Restoring the complete original audio without re-encoding')
        from audio_workflow import finish_preview
        finish_preview(folder/'facefusion-result.mp4', folder, restore_timing=False)
        generation['state'] = 'done'
    except Exception:
        generation['state'] = 'error'
        (folder/'final-preview.mp4').unlink(missing_ok=True)
        raise
    finally:
        path.write_text(json.dumps(generation, indent=2))


def cancel(folder):
    with _lock:
        process = _processes.get(str(Path(folder).resolve()))
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                return False
            return True
    return False
