# Local VACE person replacement experiment

This is a command-line experiment, not a generation-ready application backend. It uses original RGB frames, dynamic masks and one identity image. There is no hosted inference, media upload, Demucs, pitch shift or automatic fallback. FaceFusion and its environment are untouched.

## Current evidence

Validated on an ARM64 Apple M1 Max with 64 GiB unified memory, macOS 26.3.1, Python 3.12.16, PyTorch 2.15.0, Diffusers 0.43.0 and Transformers 5.24.1. The environment is isolated in `.venv-vace`; exact package versions are in `experiments/vace-requirements.lock.txt`.

The real private trial has a 65-frame segment at 2997/100 fps, lasting 2.169 seconds, wholly after 7 seconds and within one shot. Input to VACE is a 432×240 crop. The source crop and model canvas have slightly different aspect ratios, about 1.3%; this experiment resizes the crop explicitly and restores the original canvas during composition. It does not silently normalize the source timeline. The identity image only supports claims about visible appearance; hidden body details cannot be verified.

| Check performed | Observed result |
| --- | --- |
| MPS availability, native ARM64 | Available |
| MPS Conv3d operator probe | FP16 and FP32 completed |
| Real VACE pipeline weight load and transfer to MPS | Completed in 20.450 s |
| Process peak RSS during that load | 19,058,671,616 bytes, 17.75 GiB |
| MPS driver allocation at end of load | 18,312,724,480 bytes, 17.06 GiB |
| Private-segment mask preparation | 65 per-frame masks and complete review video prepared |
| Creative generation | **Not run: current mask awaits full video review** |
| Identity, motion and generated quality | **Not demonstrated** |
| Local tests | 55 passed, including seven experiment tests |

The two memory measurements share unified memory and must not be added. The MPS value is an end-of-load reading, not a GPU peak. Loading a pipeline does not establish that its denoising or decoding kernels work. No inference speed or finished-video benchmark is claimed.

## Runtime choice and primary sources

Context7 was consulted for the Diffusers VACE input contract and SAM video-predictor APIs; exact upstream code was then checked. [WanVACEPipeline](https://github.com/huggingface/diffusers/blob/v0.43.0/src/diffusers/pipelines/wan/pipeline_wan_vace.py) accepts a video, one mask per frame and reference images. White masks mean generation; black means conditioning. The [official model](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers/tree/ec4d2cb062b548996b179d493fdd05340de702a1) is pinned at `ec4d2cb062b548996b179d493fdd05340de702a1`. Its repository declares Apache-2.0. Model terms and permission to use private media remain separate.

[Diffusers MPS guidance](https://huggingface.co/docs/diffusers/main/optimization/mps) describes Apple Silicon execution generally; it does not certify this entire experiment. [ComfyUI's native WanVaceToVideo node](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_wan.py) exposes control video, masks and a reference image. Diffusers was chosen to test those inputs directly without a node graph or third-party node dependencies. ComfyUI execution was not tested.

[MLX-Gen's VACE documentation](https://github.com/lpalbou/mlx-gen/blob/main/docs/wan-video.md) documents a real community implementation, but its public mask input is a static image rather than a per-frame sequence. Its published examples do not establish human identity replacement for this private case. It is not used as an automatic alternative here.

[SAM 2's official video notebook](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/notebooks/video_predictor_example.ipynb) labels MPS support preliminary. SAM source is pinned at `2b90b9f5ceec907a1c18123530e92e794ad901a4`; the SAM 2.1 small checkpoint is downloaded from Meta's official storage and verified by SHA-256 in setup.

## Mask findings and review gate

Initial MPS point selection left holes in hair, face and fingers and lost the hand later in the segment. Increasing the number of points also produced a grid artifact in an MPS probe. A CPU comparison retained some holes, so MPS alone is not an established root cause. These candidates were rejected without generation.

The private candidate was rebuilt explicitly with SAM on CPU, a target box, foreground hand/cap points and exclusion points, anchored at frames 0, 16, 32, 48 and 64. Local OpenCV closing and hole repair, plus manually inspected interior polygons, repair remaining coverage. They do not prove general tracking quality. In particular, hole filling is only suitable after confirming those holes contain the intended person rather than an occluder. This short experiment does not handle arbitrary cuts or crowded scenes automatically.

The optional SAM CUDA hole-filling extension is not built. This is segmentation postprocessing, not a content analyzer. Upstream model code and content checks are not patched or disabled.

`review.mp4` shows every segment frame as RGB / green overlay / binary mask. `review-all-*.png` includes every frame in sequence, with no temporal sampling; these are inspection aids, not an automatic approval. Agent review of individual frames is not recorded as full playback approval. A viewer must inspect the entire video, checking hair, hands, clothing, holes, spill, alignment and flicker, as well as other people and foreground objects.

`mask_review.py` binds approval to the original source, identity, timing/configuration, exact runtime/source inventory, model inventory, creative prompt, complete review video and every RGB/mask frame. Previous FaceFusion approval does not apply. The current candidate is pending user review. Any edit invalidates approval. Never approve a known-bad mask.

## Reproduce without private assets in Git

Provisioning does not run inference:

```bash
bash experiments/setup-vace.sh --download-models
.venv-vace/bin/python experiments/vace_trial.py --help
# Load/transfer only, without creative generation:
.venv-vace/bin/python experiments/probe-vace-mps.py runs/vace-probe.json
```

Keep all inputs and outputs under ignored `runs/`, and all weights/SAM source under ignored `models/`. Do not commit or upload private media, crops, masks, review videos, prompts or reference images. Setup uses an upstream sparse checkout to avoid downloading SAM example media.

Supply a fresh run directory, the original video, a single identity image, a prompt file, a source crop and target points. Use native source frames, with `4k+1` frames spanning 2–3 seconds, entirely after 7 seconds. For example, replace the shell variables below with local paths and inspected values:

```bash
.venv-vace/bin/python experiments/vace_trial.py prepare "$trial_run" \
  --source "$source_video" --reference "$identity_image" --prompt "$prompt_file" \
  --start-frame "$first_frame" --frames 65 --crop "$crop_x" "$crop_y" "$crop_w" "$crop_h" \
  --size 432 240 --points "$target_x" "$target_y" "$exclude_x" "$exclude_y" \
  --labels 1 0 --steps 20 --consent
```

The default prepare command probes SAM MPS; do not assume its masks pass. To reproduce a deliberate CPU repair, invalidate approval first, save `segmentation_device: "cpu"` and `segmentation_anchors` in the private configuration, then call `segment_masks(folder, config)` and `review_preview(folder, config)` from `experiments.vace_trial`. Each anchor has `frame`, a four-coordinate `box`, paired `points` coordinates and matching `labels`. This low-level repair path is intentional for the experiment, not a finished UI workflow.

`repair` can fill enclosed holes and interpolate explicit interior polygons from a JSON map of frame indices to ordered vertices. Endpoint anchors are required. Save these annotations privately; the resulting configuration records them and requires fresh review:

```bash
.venv-vace/bin/python experiments/vace_trial.py repair "$trial_run" --polygons "$polygon_json"
.venv-vace/bin/python experiments/vace_trial.py status "$trial_run"
```

After any repair, refresh `runtime.json` with `runtime()` if necessary, then inspect the new full preview. Only after real full-video review, record who reviewed and what was checked. User approval must be described as user approval:

```bash
.venv-vace/bin/python experiments/vace_trial.py review "$trial_run" \
  --fingerprint "$current_fingerprint" --approve --note "$actual_review_record"
bash experiments/run-vace.sh "$trial_run"
.venv-vace/bin/python experiments/vace_trial.py assemble "$trial_run"
```

The launcher denies network access with macOS `sandbox-exec`, enables offline model loading and disables implicit MPS CPU fallback. Network denial was tested separately with a blocked outbound `curl` probe. An inference attempt is persisted before model loading; a failed or interrupted attempt cannot be retried automatically in the same run. Keep its logs, diagnose it and prepare another explicitly reviewed attempt if warranted.

## Generation and composition contract

The experiment requests FP16 for the transformer/text encoder and FP32 for the VAE, with VAE tiling, UniPC flow shift 3, 20 steps, guidance 5, conditioning scale 1 and seed 42. Those choices still need a successful creative inference. No cloud fallback, full-tail job or HD upgrade is triggered.

`attempt.json` records progress, elapsed time, process peak RSS, MPS allocation readings and exceptions. `failure.txt` preserves a traceback. A short, long or nonfinite generated sequence is rejected; it is not padded or retimed.

On success, assembly applies each binary person mask to the corresponding generated frame and pastes that result into the original full-resolution RGB frame. Every other source frame, including the entire prefix before 7 seconds, is retained in an RGB FFV1 NUT master. NUT retains finer timestamp precision than Matroska's usual millisecond clock. The MP4 preview is separately compressed and is not pixel-identical outside the mask.

The existing `audio_workflow.finish_preview(..., restore_timing=False)` restores the complete original audio by copying its compressed packets after full-timeline assembly. Source timestamps are passed through. The experiment tests verify all original audio packet bytes/PTS/DTS and decoded video timestamps, plus exact unmasked RGB and occluder preservation in the lossless master. Real delivery must repeat those checks on the private output and review identity, motion and seams.

The 2997/100 fps regression fixture exposed a remux rounding bug: PyAV inferred a 90 kHz output video clock from approximate codec metadata and rounded packets to 30000/1001 cadence. The shared remux now explicitly retains the input video stream's time base. The fixture verifies exact rational timestamps through final MP4 assembly; the existing FaceFusion and hosted tests also pass.

The binary source silhouette constrains how far new hair or clothing can extend. Moving from bare arms to sleeves may need a deliberately reviewed silhouette expansion; this harness does not claim to solve that automatically. Lower resolution and 20 steps may also limit identity and movement quality. There is no evidence yet that the private replacement succeeds.

## Scope and integration

This change adds only the experiment, isolated setup, review binding and tests. It changes no visual application interface and publishes no private screenshots. It is based on the FaceFusion branch `t3/local-inference-backend-assessment` at `8a54f03d02dd1b48479e421cfd392985f9102b99`, reusing its local timing/audio foundations. The separate PR targets that branch and depends on PR #1. It must be retargeted/rebased after that dependency is resolved before claiming readiness for the main integration branch. No merge or deployment is authorized.

The remaining task is the already-authorized short VACE inference after actual current-mask approval, followed by measured result delivery or a reproducible inference failure report. A complete backend or UI belongs in a later bounded PR only if this trial supports it.
