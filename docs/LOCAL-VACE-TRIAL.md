# Local VACE person replacement experiment

This is a command-line experiment, not a generation-ready application backend. It uses original RGB frames, dynamic masks and one identity image. There is no hosted inference, media upload, Demucs, pitch shift or automatic fallback. FaceFusion and its environment are untouched.

## Current evidence

Executed on an ARM64 Apple M1 Max with 64 GiB unified memory, macOS 26.3.1, Python 3.12.16, PyTorch 2.15.0, Diffusers 0.43.0 and Transformers 5.24.1. The environment is isolated in `.venv-vace`; exact package versions are in `experiments/vace-requirements.lock.txt`.

The real private trial has a 65-frame segment at 2997/100 fps, lasting 2.169 seconds, wholly after 7 seconds and within one shot. Input to VACE is a 432×240 crop. The source crop and model canvas have slightly different aspect ratios, about 1.3%; this experiment resizes the crop explicitly and restores the original canvas during composition. It does not silently normalize the source timeline. The identity image only supports claims about visible appearance; hidden body details cannot be verified.

| Check performed | Observed result |
| --- | --- |
| MPS availability, native ARM64 | Available |
| MPS Conv3d operator probe | FP16 and FP32 completed |
| Initial weight-only probe, load and transfer to MPS | Completed in 20.450 s |
| Process peak RSS during that load | 19,058,671,616 bytes, 17.75 GiB |
| MPS driver allocation at end of load | 18,312,724,480 bytes, 17.06 GiB |
| Private-segment mask preparation | 65 per-frame masks and complete review video prepared |
| Real MPS generation | 20/20 steps completed; 65 finite frames returned |
| Full pipeline time, excluding initial artifact hashing and final composition | 785.808 s, 13 min 6 s |
| Process peak RSS during generation pipeline | 29,557,506,048 bytes, 27.53 GiB |
| MPS driver allocation at pipeline end | 24,842,567,680 bytes, 23.14 GiB |
| Identity and clothing replacement | **Appearance changes, but identity fidelity, expression/motion fidelity and visual quality rejected** |
| Full timeline/audio delivery checks | 898 frames, exact timestamps, 648 original audio packets and decoded PCM identical |
| Corrected inpainting preparation | Explicit user full-video approval recorded before execution |
| Local tests | 57 passed, including nine experiment tests |

RSS and MPS driver allocations overlap in unified memory and must not be added. MPS values are readings at the named stage, not a measured GPU peak. The correctly conditioned pipeline executed locally and changed visible face/hair/clothing, but did not produce an acceptable identity replacement. This runtime measurement describes that rejected configuration, not a benchmark for acceptable quality. It does not prove general MPS quality or performance.

## Runtime choice and primary sources

Context7 was consulted for the Diffusers VACE input contract and SAM video-predictor APIs; exact upstream code was then checked. [WanVACEPipeline](https://github.com/huggingface/diffusers/blob/v0.43.0/src/diffusers/pipelines/wan/pipeline_wan_vace.py) accepts a video, one mask per frame and reference images. White masks mean generation; black means conditioning. The [official model](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers/tree/ec4d2cb062b548996b179d493fdd05340de702a1) is pinned at `ec4d2cb062b548996b179d493fdd05340de702a1`. Its repository declares Apache-2.0. Model terms and permission to use private media remain separate.

[Diffusers MPS guidance](https://huggingface.co/docs/diffusers/main/optimization/mps) describes Apple Silicon execution generally; it does not certify this entire experiment. [ComfyUI's native WanVaceToVideo node](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_wan.py) exposes control video, masks and a reference image. Diffusers was chosen to test those inputs directly without a node graph or third-party node dependencies. ComfyUI execution was not tested.

[MLX-Gen's VACE documentation](https://github.com/lpalbou/mlx-gen/blob/main/docs/wan-video.md) documents a real community implementation, but its public mask input is a static image rather than a per-frame sequence. Its published examples do not establish human identity replacement for this private case. It is not used as an automatic alternative here.

[SAM 2's official video notebook](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/notebooks/video_predictor_example.ipynb) labels MPS support preliminary. SAM source is pinned at `2b90b9f5ceec907a1c18123530e92e794ad901a4`; the SAM 2.1 small checkpoint is downloaded from Meta's official storage and verified by SHA-256 in setup.

## Mask findings and review gate

Initial MPS point selection left holes in hair, face and fingers and lost the hand later in the segment. Increasing the number of points also produced a grid artifact in an MPS probe. A CPU comparison retained some holes, so MPS alone is not an established root cause. These candidates were rejected without generation.

The private candidate was rebuilt explicitly with SAM on CPU, a target box, foreground hand/cap points and exclusion points, anchored at frames 0, 16, 32, 48 and 64. Local OpenCV closing and hole repair, plus manually inspected interior polygons, repair remaining coverage. They do not prove general tracking quality. In particular, hole filling is only suitable after confirming those holes contain the intended person rather than an occluder. This short experiment does not handle arbitrary cuts or crowded scenes automatically.

The optional SAM CUDA hole-filling extension is not built. This is segmentation postprocessing, not a content analyzer. Upstream model code and content checks are not patched or disabled.

`review.mp4` now shows every segment frame as RGB / green overlay / binary mask / gray inpainting input. `review-all-*.png` includes every frame in sequence, with no temporal sampling; these are inspection aids, not an automatic approval. Agent review of individual frames is not recorded as full playback approval. A viewer must inspect the entire video, checking hair, hands, clothing, holes, spill, alignment and flicker, as well as other people and foreground objects.

`mask_review.py` binds approval to the original source, identity, timing/configuration, exact runtime/source inventory, model inventory, creative prompt, complete review video and every RGB/mask/conditioning frame. Previous FaceFusion approval does not apply. The user explicitly confirmed full-video review and approved the original candidate. This was recorded as user approval, not agent playback approval. The corrected preparation preserves every mask byte but changes the conditioning input, descriptive prompt and runtime. The user separately confirmed full-video review and explicitly approved its new fingerprint before the corrected run. The old approval was not copied to it. Any edit invalidates approval. Never approve a known-bad mask.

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

## Startup failure and dependency repair

The first real pipeline call failed before denoising with `NameError: name 'ftfy' is not defined`. No generated frame or diffusion step completed. The weight-only probe had not exercised Wan's prompt cleaning. The missing `ftfy==6.3.1` and its dependency `wcwidth==0.9.5` are now pinned in the isolated requirements. The probe now calls the real `prompt_clean` function before weight loading, catching this startup failure cheaply.

The failed attempt and traceback were retained. A separate attempt uses exactly the same approved artifact fingerprint, source, identity, per-frame masks, creative prompt, worker and model inventory; no mask approval was fabricated or broadened. A private setup-amendment record identifies the added text-cleaning packages. No interrupted inference was restarted and no existing attempt record was overwritten.

## Rejected result and corrected inpainting contract

The initial raw-RGB private run retained the original identity and clothing and introduced visible chromatic artifacts. It completed in 788.114 seconds with 30.57 GiB process peak RSS. That historical run is preserved as an unsuccessful trial, not as an accepted character replacement. Original draft/generated frames, full composed MP4, lossless master, comparison video, resource samples and verification JSON remain private under `runs/`.

A confirmed preparation error was found after that run. The [official VACE input contract](https://github.com/ali-vilab/VACE/blob/main/UserGuide.md#31-vace-recognizable-inputs) specifies RGB 127 for missing inpainting content, and recommends descriptive text. The historical worker at `f0d04d518dcf63e8524f0aef50c180c380d00ef4` passed original RGB inside the white generation mask. Diffusers encodes both inactive and reactive masked video regions, so this passed the old person's appearance as a conditioning signal. The first frame had no neutral-gray pixels inside its generation mask. That contract violation is established; how much it caused the retention or the color artifacts still needs a controlled rerun. FP16/MPS numerical behavior, resolution, step count and reference conditioning are other unisolated variables. The result does not establish that VACE cannot perform the task on this Mac.

New preparations now retain RGB for target review and composition, and separately save `conditioning/NNNNN.png` with **only white-mask pixels changed to RGB 127**. Protected pixels and foreground holes remain unchanged. The model reads this reviewed conditioning sequence, not the original person pixels. The fingerprint includes all conditioning frames. Submission verifies the per-pixel relationship and rejects raw RGB/repaint configurations. Regression tests cover neutral missing content, preserved occluders, tampering and review invalidation.

The private corrected candidate has identical source, identity, 65 masks, crop, timing, resolution, seed and generation parameters. Its prompt was changed to a descriptive version of the same requested appearance. `ftfy` and `wcwidth` are now included in the runtime fingerprint. A new review video includes the actual gray model input. It was separately approved by the user and generated all 65 finite frames in 785.808 seconds, with 27.53 GiB process peak RSS and 23.14 GiB end-of-pipeline MPS driver allocation. The face, hair and visible upper-body clothing change, but the result remains rejected for use: stylized/unfaithful identity, warped and repeatedly banded clothing, hand/skin artifacts, and facial expressions that do not reproduce the source. Coarse head position follows the source, which is not proof of faithful motion or dialogue synchronization. All 65 output frames were inspected in sequential exhaustive sheets; no agent full-playback approval is claimed. Source timing and full original audio were verified again. No full-tail generation, cloud fallback, model upgrade or precision change was attempted.

## Bounded numerical diagnosis

A separate non-creative probe reconstructs one synthetic 432×240 frame with the pinned Wan VAE in FP32, with the same VAE tiling setting, on CPU and MPS. It compares encoded latent tensors, each backend's reconstruction and MPS decoding of the CPU latent. No private input, reference image, diffusion loop or identity edit is used:

```bash
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 \
  sandbox-exec -p '(version 1)(allow default)(deny network*)' \
  .venv-vace/bin/python experiments/probe-vace-vae.py runs/vae-probe.json
```

The probe was run twice, including the shipped command. Round-trip CPU/MPS relative L2 difference was `7.964e-7`, and maximum absolute difference was `3.517e-6` on normalized tensors. Encoded-latent relative L2 difference was `8.116e-7`; decoding the same CPU latent on each device differed by `6.583e-7` relative L2. All outputs were finite. This small case does not reproduce a large VAE CPU/MPS discrepancy. It does **not** establish correctness for 65-frame temporal processing, FP16 transformer/text-encoder computation, full-sequence denoising or identity conditioning. The remaining artifacts' cause is not isolated. Probe timings are not a controlled performance benchmark.

## Generation and composition contract

The experiment requests FP16 for the transformer/text encoder and FP32 for the VAE, with VAE tiling, UniPC flow shift 3, 20 steps, guidance 5, conditioning scale 1 and seed 42. Those choices completed the corrected real inference, but failed its visual acceptance criteria. No cloud fallback, full-tail job or HD upgrade is triggered.

`attempt.json` records progress, elapsed time, process peak RSS, MPS allocation readings and exceptions. `failure.txt` preserves a traceback. A short, long or nonfinite generated sequence is rejected; it is not padded or retimed.

On success, assembly applies each binary person mask to the corresponding generated frame and pastes that result into the original full-resolution RGB frame. Every other source frame, including the entire prefix before 7 seconds, is retained in an RGB FFV1 NUT master. NUT retains finer timestamp precision than Matroska's usual millisecond clock. The MP4 preview is separately compressed and is not pixel-identical outside the mask.

The existing `audio_workflow.finish_preview(..., restore_timing=False)` restores the complete original audio by copying its compressed packets after full-timeline assembly. Source timestamps are passed through. The experiment tests verify all original audio packet bytes/PTS/DTS and decoded video timestamps, plus exact unmasked RGB and occluder preservation in the lossless master. The real private output passed those checks: all 898 frames had exact source timestamps, all 833 non-edited frames and unmasked master RGB were identical, and all 648 source audio packets plus decoded PCM matched. Every generated frame was inspected in sequential exhaustive sheets; this is not claimed as agent full-playback approval. Visual quality, faithful reference identity and expression/motion fidelity were rejected despite a visible appearance change.

The 2997/100 fps regression fixture exposed a remux rounding bug: PyAV inferred a 90 kHz output video clock from approximate codec metadata and rounded packets to 30000/1001 cadence. The shared remux now explicitly retains the input video stream's time base. The fixture verifies exact rational timestamps through final MP4 assembly; the existing FaceFusion and hosted tests also pass.

The binary source silhouette constrains how far new hair or clothing can extend. Moving from bare arms to sleeves may need a deliberately reviewed silhouette expansion; this harness does not claim to solve that automatically. Lower resolution and 20 steps may also limit identity and movement quality. There is no evidence yet that the private replacement succeeds.

## Scope and integration

This change adds only the experiment, isolated setup, review binding and tests. It changes no visual application interface and publishes no private screenshots. It is based on the FaceFusion branch `t3/local-inference-backend-assessment` at `8a54f03d02dd1b48479e421cfd392985f9102b99`, reusing its local timing/audio foundations. The separate PR targets that branch and depends on PR #1. It must be retargeted/rebased after that dependency is resolved before claiming readiness for the main integration branch. No merge or deployment is authorized.

The bounded trial is complete: startup repair, the historical misconditioned run, a separately reviewed corrected run, real output delivery checks and a small numerical diagnostic are recorded. The current profile is not suitable for accepted production replacement. The next separate piece should isolate precision and temporal artifact sources with saved latents and controlled CPU/MPS or dtype comparisons on synthetic/short cases. Keep that investigation in a new chat and PR; do not expand this experiment into a full-tail render, application backend or UI.
