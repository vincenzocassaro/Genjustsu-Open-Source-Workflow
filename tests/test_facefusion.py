import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
from PIL import Image
from fastapi import FastAPI
from fastapi.testclient import TestClient

import facefusion_bridge as local
import generation
from mask_review import fingerprint, review, state


class FaceFusionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def video(self, path, count=192, value=40, audio=True, variable=False):
        with av.open(str(path), 'w') as out:
            video = out.add_stream('libx264', rate=24)
            video.width = video.height = 64
            video.pix_fmt = 'yuv420p'
            if variable:
                video.codec_context.time_base = Fraction(1, 2400)
                video.time_base = Fraction(1, 2400)
            if audio:
                stream = out.add_stream('aac', rate=24000)
                stream.layout = 'stereo'
            for i in range(count):
                frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), value, dtype=np.uint8), format='rgb24')
                frame.pts = i*100 + (25 if variable and i > 10 else 0)
                frame.time_base = Fraction(1, 2400)
                for packet in video.encode(frame):
                    out.mux(packet)
            for packet in video.encode():
                out.mux(packet)
            if audio:
                size = count*1000
                samples = np.tile((np.sin(np.arange(size)*.1)*.1).astype(np.float32), (2, 1))
                for i in range(0, size, 4096):
                    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples[:, i:i+4096]), format='fltp', layout='stereo')
                    frame.sample_rate, frame.pts = 24000, i
                    for packet in stream.encode(frame):
                        out.mux(packet)
                for packet in stream.encode():
                    out.mux(packet)
        return path

    def prepared(self, start=7):
        source = self.video(self.folder/'upload.mp4')
        identity = self.folder/'identity.png'
        Image.new('RGB', (64, 64), 'red').save(identity)
        def execute(folder, processor, output, status):
            config = json.loads((folder/'facefusion-config.json').read_text())
            self.video(output, config['frames']-config['start_frame'], 170, audio=False)
        with patch.object(local, 'runtime', return_value=(self.folder, Path('/python'), 'inventory')), patch.object(local, 'execute', side_effect=execute):
            local.prepare(source, self.folder, identity, start=start, consent=True, status=lambda _: None)
        return execute

    def test_local_pipeline_preserves_prefix_frame_count_and_original_audio_packets(self):
        execute = self.prepared(start=7.01)
        review(self.folder, True, 'User reviewed the complete target preview.', fingerprint(self.folder))
        with patch.object(local, 'runtime', return_value=(self.folder, Path('/python'), 'inventory')), \
             patch.object(local, 'execute', side_effect=execute), \
             patch('media_host.upload', side_effect=AssertionError('No upload')), \
             patch('audio_workflow.separate', side_effect=AssertionError('No Demucs')), \
             patch('seedance_bridge.submit', side_effect=AssertionError('No hosted generation')):
            request = generation.submit(self.folder)
            generation.wait_and_finish(self.folder, request, status=lambda _: None)
        with av.open(str(self.folder/'final-preview.mp4')) as result:
            frames = list(result.decode(video=0))
        self.assertEqual(len(frames), 192)
        self.assertLess(frames[168].to_ndarray().mean(), 80)
        self.assertGreater(frames[169].to_ndarray().mean(), 100)
        def packets(path):
            with av.open(str(path)) as media:
                return [(bytes(p), p.pts, p.dts) for p in media.demux(audio=0) if p.dts is not None]
        self.assertEqual(packets(self.folder/'upload.mp4'), packets(self.folder/'final-preview.mp4'))
        self.assertEqual(json.loads((self.folder/'generation.json').read_text())['state'], 'done')

    def test_review_binds_identity_and_selector_to_source(self):
        self.prepared()
        review(self.folder, True, 'Full clip reviewed by user.', fingerprint(self.folder))
        self.assertTrue(state(self.folder)['approved'])
        Image.new('RGB', (64, 64), 'blue').save(self.folder/'facefusion-reference.png')
        self.assertFalse(state(self.folder)['approved'])
        with self.assertRaisesRegex(ValueError, 'review required'):
            local.submit(self.folder)

    def test_timing_change_requires_new_review(self):
        self.prepared()
        review(self.folder, True, 'User approval.', fingerprint(self.folder))
        path = self.folder/'facefusion-config.json'
        config = json.loads(path.read_text())
        config['face_position'] = 1
        path.write_text(json.dumps(config))
        self.assertFalse(state(self.folder)['approved'])

    def test_missing_consent_does_not_touch_runtime(self):
        with patch.object(local, 'runtime') as runtime:
            with self.assertRaisesRegex(ValueError, 'consent'):
                local.prepare('source', self.folder, 'identity')
            runtime.assert_not_called()

    def test_variable_frame_rate_is_rejected_without_normalization(self):
        source = self.video(self.folder/'upload.mp4', variable=True)
        with self.assertRaisesRegex(ValueError, 'constant frame rate'):
            local.inspect_source(source, 7, 7)

    def test_regular_timestamps_accept_misleading_container_average(self):
        from types import SimpleNamespace
        source = self.video(self.folder/'upload.mp4')
        container = av.open(str(source))
        stream = container.streams.video[0]
        class Source:
            streams = SimpleNamespace(video=[SimpleNamespace(base_rate=Fraction(24), guessed_rate=Fraction(24),
                average_rate=Fraction(239, 10), width=stream.width, height=stream.height)], audio=[object()])
            def __enter__(self):return self
            def __exit__(self, *args):container.close()
            def decode(self, **kwargs):return container.decode(**kwargs)
        with patch('facefusion_bridge.av.open', return_value=Source()):
            config = local.inspect_source(source, 7, 7)
        self.assertEqual(config['fps'], '24')
        self.assertEqual(config['start_frame'], 168)
        self.assertEqual(config['frames'], 192)

    def test_short_or_extra_tail_refused(self):
        source = self.video(self.folder/'upload.mp4')
        config = local.inspect_source(source, 7, 7)
        for count in (23, 25):
            tail = self.video(self.folder/'tail.mp4', count, 170, audio=False)
            with self.assertRaisesRegex(ValueError, 'tail is short|frame count'):
                local.stitch_tail(source, tail, self.folder/'result.mp4', config)

    def test_lossless_working_video_preserves_every_decoded_frame(self):
        source = self.video(self.folder/'upload.mp4')
        config = local.inspect_source(source, 7, 7)
        working = self.folder/'working.mp4'
        local.prepare_working_video(source, working, config)
        with av.open(str(source)) as original, av.open(str(working)) as prepared:
            old = [f.to_ndarray(format='rgb24') for f in original.decode(video=0)]
            new = [f.to_ndarray(format='rgb24') for f in prepared.decode(video=0)]
        self.assertEqual(len(old), len(new))
        for a,b in zip(old,new):np.testing.assert_array_equal(a,b)

    def test_invalid_interval_is_rejected(self):
        source = self.video(self.folder/'upload.mp4')
        for start in (-1, float('nan'), float('inf'), 8, 10):
            with self.assertRaises(ValueError):
                local.inspect_source(source, start, 7)

    def test_backend_mismatch_and_local_hd_never_reach_hosted_transport(self):
        self.prepared()
        with patch('seedance_bridge.submit') as hosted:
            with self.assertRaisesRegex(ValueError, 'own preparation'):
                generation.submit(self.folder, provider='fal')
            with self.assertRaisesRegex(ValueError, 'fixed before target review'):
                generation.submit(self.folder, sirio='changed.png', provider='facefusion')
            with self.assertRaisesRegex(ValueError, 'no paid HD'):
                generation.submit_hd(self.folder)
            hosted.assert_not_called()

    def test_no_duplicate_or_automatic_local_retry(self):
        self.prepared()
        review(self.folder, True, 'Full user review.', fingerprint(self.folder))
        with patch.object(local, 'runtime', return_value=(self.folder, Path('/python'), 'inventory')):
            request = local.submit(self.folder)
            with self.assertRaisesRegex(ValueError, 'already has'):
                local.submit(self.folder)
        path = self.folder/'generation.json'
        data = json.loads(path.read_text())
        data['state'] = 'running'
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'not automatically retried'):
            local.wait_and_finish(self.folder, request)

    def test_model_inventory_change_requires_repreparation(self):
        self.prepared()
        review(self.folder, True, 'Full user review.', fingerprint(self.folder))
        with patch.object(local, 'runtime', return_value=(self.folder, Path('/python'), 'different')):
            with self.assertRaisesRegex(ValueError, 'weights changed'):
                local.submit(self.folder)

    def test_cli_uses_pinned_scope_and_reference_selector_only(self):
        self.prepared()
        command = local.command(self.folder, 'face_swapper', self.folder/'tail.mp4', self.folder, Path('/python'))
        self.assertEqual(command[command.index('--trim-frame-start')+1], '168')
        self.assertEqual(command[command.index('--face-selector-mode')+1], 'reference')
        self.assertEqual(command[command.index('--processors')+1], 'face_swapper')
        self.assertEqual(command[command.index('--execution-providers')+1], 'coreml')
        self.assertEqual(command[command.index('--execution-thread-count')+1], '1')
        self.assertEqual(command[:3], ['/usr/bin/sandbox-exec', '-p', '(version 1)(allow default)(deny network*)'])
        self.assertNotIn('frame_enhancer', command)

    def test_local_api_rejects_missing_consent_before_runtime(self):
        from facefusion_api import register
        app = FastAPI()
        register(app, self.folder, self.folder, {})
        with TestClient(app) as client, patch.object(local, 'runtime') as runtime:
            response = client.post('/jobs/local-facefusion', files={'video': ('video.mp4', b'video'), 'reference': ('ref.png', b'image')})
            self.assertEqual(response.status_code, 400)
            runtime.assert_not_called()

    def test_restart_marks_local_work_interrupted_without_requeue(self):
        from facefusion_api import register
        folder = self.folder/('a'*32)
        folder.mkdir()
        (folder/'status.json').write_text(json.dumps({'provider': 'facefusion', 'state': 'running'}))
        app = FastAPI()
        register(app, self.folder, self.folder, {})
        with patch.object(local, 'execute') as execute, TestClient(app):
            execute.assert_not_called()
        self.assertEqual(json.loads((folder/'status.json').read_text())['state'], 'error')
