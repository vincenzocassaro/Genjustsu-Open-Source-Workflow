import argparse
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

import av
import numpy as np
from PIL import Image

from experiments import vace_trial as trial
import mask_review


class VaceTrialTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def config(self):
        return {'fps': '24', 'num_frames': 65, 'start_frame': 168, 'total_frames': 240,
                'source_size': [64, 64], 'crop': [0, 0, 64, 64], 'size': [64, 64]}

    def test_bounded_timeline_rejects_prefix_changes_retiming_and_bad_crop(self):
        trial.validate(self.config())
        for change in [{'start_frame': 167}, {'num_frames': 64}, {'num_frames': 97},
                       {'start_frame': 200}, {'crop': [0, 0, 65, 64]}, {'size': [63, 64]}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                trial.validate(self.config() | change)

    def reviewed(self):
        folder = self.folder
        trial.write(folder/'vace-config.json', self.config())
        for name in ['upload.mp4', 'reference.png', 'runtime.json', 'model-inventory.json', 'prompt.txt', 'review.mp4']:
            (folder/name).write_bytes(b'fixture')
        for name in ('frames', 'masks'):
            (folder/name).mkdir()
            for i in range(65):
                Image.new('L', (64, 64), 0).save(folder/name/f'{i:05}.png')
        fingerprint = mask_review.fingerprint(folder)
        mask_review.review(folder, True, 'Synthetic fixture review, not private media approval.', fingerprint)
        return fingerprint

    def test_review_covers_every_dynamic_mask_and_rejects_missing_or_stale_artifacts(self):
        old = self.reviewed()
        self.assertTrue(mask_review.state(self.folder)['approved'])
        Image.new('L', (64, 64), 255).save(self.folder/'masks/00032.png')
        self.assertFalse(mask_review.state(self.folder)['approved'])
        with self.assertRaises(ValueError):
            mask_review.review(self.folder, True, 'stale', old)
        (self.folder/'masks/00064.png').unlink()
        with self.assertRaises(ValueError):
            mask_review.fingerprint(self.folder)

    def test_review_binds_identity_prompt_timing_and_runtime(self):
        self.reviewed()
        for name in ['reference.png', 'prompt.txt', 'vace-config.json', 'runtime.json', 'model-inventory.json', 'review.mp4']:
            with self.subTest(name=name):
                path = self.folder/name
                data = path.read_bytes()
                path.write_bytes(data+b'changed')
                if name == 'vace-config.json':
                    trial.write(path, self.config() | {'seed': 99})
                self.assertFalse(mask_review.state(self.folder)['approved'])
                path.write_bytes(data)

    def test_pending_review_prevents_model_loading_or_attempt_creation(self):
        self.reviewed()
        (self.folder/'mask-review.json').unlink()
        with self.assertRaisesRegex(ValueError, 'Input review required'):
            trial.infer(argparse.Namespace(folder=self.folder))
        self.assertFalse((self.folder/'attempt.json').exists())

    def test_inpaint_erases_only_masked_identity_and_preserves_occluders(self):
        source = Image.fromarray(np.arange(12*12*3, dtype=np.uint8).reshape(12, 12, 3))
        mask = np.zeros((12, 12), np.uint8)
        mask[2:9, 2:9] = 255
        mask[4:6, 4:6] = 0
        actual = np.asarray(trial.inpaint_frame(source, mask))
        self.assertTrue(np.all(actual[mask > 0] == 127))
        np.testing.assert_array_equal(actual[mask == 0], np.asarray(source)[mask == 0])
        with self.assertRaises(ValueError):
            trial.inpaint_frame(source, mask[:5])

    def test_conditioning_is_reviewed_and_raw_repaint_cannot_be_submitted(self):
        self.reviewed()
        config = self.config() | {'conditioning_mode': 'inpaint_gray_127'}
        trial.write(self.folder/'vace-config.json', config)
        (self.folder/'conditioning').mkdir()
        for i in range(65):
            Image.new('RGB', (64, 64), (0, 0, 0)).save(self.folder/'conditioning'/f'{i:05}.png')
        self.assertEqual(len(trial.inference_frames(self.folder, config)), 65)
        current = mask_review.fingerprint(self.folder)
        mask_review.review(self.folder, True, 'Synthetic', current)
        Image.new('RGB', (64, 64), (20, 40, 60)).save(self.folder/'conditioning/00032.png')
        self.assertFalse(mask_review.state(self.folder)['approved'])
        with self.assertRaises(ValueError):
            trial.inference_frames(self.folder, config)
        with self.assertRaises(ValueError):
            trial.inference_frames(self.folder, self.config())

    def test_attempted_run_cannot_automatically_retry(self):
        trial.write(self.folder/'attempt.json', {'status': 'failed'})
        with self.assertRaisesRegex(ValueError, 'No automatic inference retries'):
            trial.infer(argparse.Namespace(folder=self.folder))

    def test_binary_composition_preserves_occluders_and_unmasked_pixels(self):
        source = np.arange(12*12*3, dtype=np.uint8).reshape(12, 12, 3)
        generated = np.full_like(source, 200)
        mask = np.zeros((12, 12), dtype=np.uint8)
        mask[2:8, 2:8] = 255
        mask[4:6, 4:6] = 0  # foreground occluder
        result = trial.composite(source, generated, mask)
        np.testing.assert_array_equal(result[mask == 0], source[mask == 0])
        np.testing.assert_array_equal(result[mask > 0], generated[mask > 0])
        with self.assertRaises(ValueError):
            trial.composite(source, generated[:5], mask)

    def test_lossless_full_assembly_and_original_audio(self):
        self.reviewed()
        folder = self.folder
        with av.open(str(folder/'upload.mp4'), 'w') as out:
            rate = Fraction(2997, 100)
            video = out.add_stream('libx264', rate=rate)
            video.width = video.height = 64
            video.pix_fmt = 'yuv420p'
            audio = out.add_stream('aac', rate=24000)
            audio.layout = 'stereo'
            for i in range(300):
                frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), 30+i % 30, np.uint8), format='rgb24')
                frame.pts, frame.time_base = i, 1/rate
                for packet in video.encode(frame):
                    out.mux(packet)
            for packet in video.encode():
                out.mux(packet)
            sample_count = round(300/float(rate)*24000)
            for i in range(0, sample_count, 1000):
                samples = np.tile((np.sin(np.arange(i, min(i+1000, sample_count))*.1)*.1).astype(np.float32), (2, 1))
                frame = av.AudioFrame.from_ndarray(samples, format='fltp', layout='stereo')
                frame.sample_rate, frame.pts = 24000, i
                for packet in audio.encode(frame):
                    out.mux(packet)
            for packet in audio.encode():
                out.mux(packet)
        config = self.config() | trial.source_info(folder/'upload.mp4') | {'start_frame': 225}
        trial.write(folder/'vace-config.json', config)
        (folder/'generated').mkdir()
        for i in range(65):
            Image.new('RGB', (64, 64), (220, 40, 20)).save(folder/'generated'/f'{i:05}.png')
            mask = np.zeros((64, 64), np.uint8)
            mask[16:48, 16:48] = 255
            mask[28:36, 28:36] = 0
            Image.fromarray(mask).save(folder/'masks'/f'{i:05}.png')
        mask_review.review(folder, True, 'Synthetic fixture', mask_review.fingerprint(folder))
        trial.write(folder/'attempt.json', {'status': 'generated'})
        trial.assemble(argparse.Namespace(folder=folder))
        with av.open(str(folder/'upload.mp4')) as source, av.open(str(folder/'composite-silent.nut')) as master:
            actual = list(master.decode(video=0))
            original = list(source.decode(video=0))
        self.assertEqual(len(actual), len(original))
        for i, (a, b) in enumerate(zip(actual, original)):
            a, b = a.to_ndarray(format='rgb24'), b.to_ndarray(format='rgb24')
            if 225 <= i < 290:
                np.testing.assert_array_equal(a[mask == 0], b[mask == 0])
            else:
                np.testing.assert_array_equal(a, b)
        def packets(path):
            with av.open(str(path)) as media:
                return [(bytes(p), p.pts*p.time_base, p.dts*p.time_base) for p in media.demux(audio=0) if p.dts is not None]
        self.assertEqual(packets(folder/'upload.mp4'), packets(folder/'final-preview.mp4'))
        with av.open(str(folder/'final-preview.mp4')) as final:
            timestamps = [frame.pts*frame.time_base for frame in final.decode(video=0)]
        self.assertEqual(timestamps, [frame.pts*frame.time_base for frame in original])


if __name__ == '__main__':
    unittest.main()
