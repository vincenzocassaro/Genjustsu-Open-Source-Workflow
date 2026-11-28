# Local FaceFusion on Apple Silicon

This optional backend swaps one selected face using one still image. The default start is 7 seconds. The original hair, body, clothing, performance and soundtrack remain the source of the final export. This is not full character replacement.

Hosted fal and Enhancor remain available. Local preparation does not call Demucs, depth, SAM, media hosting or a callback tunnel. The local page uses system fonts and bundled artwork.

## Install

Use native ARM64 macOS, Python 3.12, Git, FFmpeg and FFprobe. The main app still uses its normal isolated environment from `setup.sh`.

```bash
bash setup-facefusion.sh
bash setup-facefusion.sh --download-models
.venv/bin/python doctor.py --generation-provider facefusion
GENERATION_PROVIDER=facefusion .venv/bin/python launch.py
```

Open `http://127.0.0.1:8770/local`, or use the link from the hosted UI. Choose another `PORT` if an existing app is running.

The optional runtime is installed under `$HOME/Code/FaceFusion/.venv`, outside the app environment. It pins upstream FaceFusion 3.9.2 to `decc6c9d8f8e014878624452c6e8fe208726b4ec`. An existing different or modified checkout is rejected. Set `FACEFUSION_DIR` consistently in the shell and the app's `.env` to use a different absolute directory. `FACEFUSION_PYTHON` selects the bootstrap interpreter.

The first command installs software. The second downloads the selected upstream models, validates them through FaceFusion and records their SHA-256 inventory in `.tein-models.json`. Neither command generates video. Job execution requires that inventory and CoreML; it never falls back to a cloud provider. Keep the upstream code and content analyzers unmodified. CoreML availability does not imply every operation uses the GPU or ANE.

Model workers and their child processes run under the macOS `sandbox-exec` profile denying network access. Upstream download-host probes cannot contact the network during a job; the already provisioned weights remain usable. If sandbox enforcement is unavailable, the local profile refuses to run. Provisioning is a separate network-enabled operation.

## Prepare and review

1. Upload the original video and a clear identity photo containing one face. Confirm consent for the source and photo.
2. Keep `Start at` at 7 seconds, or explicitly select another boundary. Choose a target anchor time where the original person's face is clear. The face index is zero-based, left to right in that anchor frame. It selects the original person, not the new identity.
3. Prepare the target-selection preview. This runs the official `face_debugger` processor with reference matching. It shows selected face boxes and mask contours, without swapping identity. The prefix is original; only the tail is processed. The preview is silent; the original video download retains its soundtrack.
4. Watch the entire preview, including every cut, disappearance, crossing and hand in front of the face. If the wrong person is outlined, several faces match, or the intended face is missed, reject the selection. Prepare a new job with a clearer anchor, corrected index or stricter distance. No automatic claim of tracking quality is made.
5. Approve that exact selection, then render. Review the complete result before use. Download the export with the full original soundtrack.

Review fingerprints include the source, still reference, timing, selector settings, runtime/model inventory and preview. Changing a reviewed artifact invalidates approval. Model inventory changes require preparation again. Approval records explicitly identify user visual review; this is not raw SAM-mask approval.

The swap uses only `face_swapper`, reference matching and box/occlusion masks. It does not enable a whole-frame enhancer, voice conversion or a second identity. Similar faces can still match incorrectly; the full preview and final review are required. This first adapter uses the upstream selector rather than claiming a persistent person ID tracker.

## Timeline and audio contract

The initial local profile accepts one video stream and one audio stream, constant frame rate from 1 to 120 fps, zero-start video timestamps, even dimensions and no display-rotation metadata. Unsupported inputs fail before inference rather than silently normalizing them. This restriction does not change hosted preparation.

The first editable frame is the first source frame at or after the requested start. FaceFusion receives only the editable range through its trim options. The assembler rebuilds the full-length source timeline from the original prefix and an exact-length edited tail at native resolution and frame rate. It refuses missing or extra frames. It does not hold the last frame, stretch the tail or change speed.

Cadence is checked against every decoded frame timestamp, rather than trusting a container average that can be distorted by its final sample. A video-only RGB working copy uses lossless H.264 RGB, preserving every decoded frame at the verified native cadence. This avoids upstream frame-count estimates dropping frames on files with edit lists or misleading duration metadata. The working copy is included in the review fingerprint; the original upload and soundtrack remain untouched. Local workers use one execution thread because concurrent cold CoreML model compilation can race on the upstream cache. CoreML and occlusion masking remain enabled.

The final stage copies the complete original compressed audio packets. No pitch, vocal separation or generated soundtrack is used. The MP4 video is re-encoded, so this does not promise byte-identical video or pixel-identical background after lossy compression. The actual swap modifies only the selected face through FaceFusion's masks. Hair, body and clothing are outside the identity-replacement capability.

No paid HD completion is available. Source resolution is not a claim of native high-resolution face synthesis: INSwapper has a small internal face resolution. The adapter does not enable an enhancer by default.

## CLI

```bash
.venv/bin/python workflow.py prepare source.mp4 --mode facefusion \
  --reference identity.png --replacement-start 7 --target-anchor 7 \
  --face-position 0 --face-distance 0.30 --consent
.venv/bin/python workflow.py status JOB_ID
# Watch runs/JOB_ID/facefusion-review.mp4 in full first.
.venv/bin/python workflow.py review JOB_ID --approve \
  --fingerprint CURRENT_FINGERPRINT --note 'User reviewed the complete target-selection preview.'
.venv/bin/python workflow.py submit JOB_ID --generation-provider facefusion
```

The identity is fixed during preparation. Do not pass a new `--reference` during local submission. To change identity or selector settings, prepare a new job. Existing hosted submission still requires its prompt file and reference. `generation.py` dispatches between all three backends without mixing preparation contracts.

The UI can cancel an active FaceFusion subprocess group. Interrupted model inference is not rerun automatically when the app restarts. Each local generation has one persisted attempt. Deliberate retries use a new job; the existing job and artifacts remain available.

## Models and rights

The profile uses INSwapper 128 FP16 and upstream detector, recognizer, landmark, mask and content-analysis models. INSwapper and ArcFace weights have non-commercial restrictions. Obtain appropriate licenses before commercial use; the project's MIT license and participant consent do not grant rights to third-party weights. Models are not redistributed in this repository.

See [FaceFusion licenses](https://docs.facefusion.io/introduction/licenses), [InsightFace policy](https://github.com/deepinsight/insightface#license) and the pinned upstream source. No analyzer is disabled or replaced.

## Validation and limits

The automated integration tests exercise original-prefix restoration at a non-frame-aligned boundary, exact tail length, unchanged original audio packets and timestamps, review invalidation, backend isolation, duplicate prevention and interruption handling. Their swap output is a fixture, not a model-quality benchmark.

On the development Mac, the pinned runtime, model provisioning and CoreML provider were verified. A synthetic non-face clip exercised the real `face_debugger`, trim and assembly path, including a run under the network-denying macOS sandbox. It was not approved as a valid face selection. No real-person swap or full-clip identity-quality approval is claimed by these checks. A consented source and identity photo are still needed to validate the intended production footage. M5 performance has not been measured.
