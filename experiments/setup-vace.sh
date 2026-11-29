#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || { echo 'Use native ARM64 macOS.' >&2; exit 1; }
python3.12 -m venv .venv-vace
.venv-vace/bin/pip install -r experiments/vace-requirements.lock.txt
mkdir -p models
sam_revision=2b90b9f5ceec907a1c18123530e92e794ad901a4
if [[ ! -d models/sam2-local ]]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/facebookresearch/sam2.git models/sam2-local
  git -C models/sam2-local sparse-checkout set sam2
fi
if [[ "$(git -C models/sam2-local rev-parse HEAD)" != "$sam_revision" ]]; then
  git -C models/sam2-local fetch --depth 1 origin "$sam_revision"
  git -C models/sam2-local checkout --detach "$sam_revision"
fi
git -C models/sam2-local diff --quiet HEAD --
SAM2_BUILD_CUDA=0 .venv-vace/bin/pip install --no-deps --no-build-isolation -e models/sam2-local
if [[ "${1:-}" == --download-models ]]; then
  if [[ ! -f models/sam2.1_hiera_small.pt ]]; then
    curl --fail -L https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt -o models/sam2.1_hiera_small.pt.part
    mv models/sam2.1_hiera_small.pt.part models/sam2.1_hiera_small.pt
  fi
  echo '6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38  models/sam2.1_hiera_small.pt' | shasum -a 256 -c -
  .venv-vace/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('Wan-AI/Wan2.1-VACE-1.3B-diffusers',
    revision='ec4d2cb062b548996b179d493fdd05340de702a1', local_dir='models/wan-vace-1.3b',
    allow_patterns=['model_index.json', 'scheduler/*', 'text_encoder/*', 'tokenizer/*', 'transformer/*', 'vae/*'], max_workers=3)
PY
else
  echo 'Environment only. Use --download-models to provision weights. No inference runs during setup.'
fi
