#!/usr/bin/env bash
# One-time (idempotent) setup of the Lightning Studio "gh-runner": everything Kaggle/Modal gave us for free.
# The Studio's home (/teamspace/studios/this_studio) persists, so tools and model weights are installed once.
# Python 3.11 + torch 2.7.1 like the Modal image (the Studio's own Python 3.14 / torch 2.14 is too new for ComfyUI nodes).
set -e
H=/teamspace/studios/this_studio; C=$H/cache
mkdir -p $C/hf $C/shots $C/plates
if ! command -v ffmpeg >/dev/null; then sudo apt-get -qq update && sudo apt-get -qq install -y ffmpeg libgl1 libglib2.0-0 git >/dev/null; fi
command -v uv >/dev/null || pip install -q uv
if [ ! -x $H/py311/bin/python ] || [ ! -f $H/py311/.ok ]; then
  uv venv -q -p 3.11 $H/py311
  VIRTUAL_ENV=$H/py311 uv pip install -q torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
  VIRTUAL_ENV=$H/py311 uv pip install -q "numpy<2.3" pillow scipy huggingface_hub imageio-ffmpeg soundfile requests \
    opencv-python-headless "transformers>=4.51,<4.56" accelerate gguf pip
  touch $H/py311/.ok
fi
if [ ! -f $C/ComfyUI/.ok ]; then
  [ -d $C/ComfyUI ] || git clone -q --depth 1 https://github.com/comfyanonymous/ComfyUI $C/ComfyUI
  for r in city96/ComfyUI-GGUF cubiq/ComfyUI_IPAdapter_plus; do
    d=$C/ComfyUI/custom_nodes/${r#*/}; [ -d $d ] || git clone -q --depth 1 https://github.com/$r $d; done
  printf 'torch==2.7.1\ntorchvision==0.22.1\ntorchaudio==2.7.1\n' > /tmp/c.txt
  for r in $C/ComfyUI/requirements.txt $C/ComfyUI/custom_nodes/*/requirements.txt; do
    grep -viE '^(torch|torchvision|torchaudio)([<>=!~ ;]|$)' $r > /tmp/r.txt || true
    VIRTUAL_ENV=$H/py311 uv pip install -q -c /tmp/c.txt -r /tmp/r.txt; done
  touch $C/ComfyUI/.ok
fi
# the studio code uses Kaggle's paths
sudo mkdir -p /kaggle && sudo chown -R $(id -u):$(id -g) /kaggle
echo SETUP_OK
