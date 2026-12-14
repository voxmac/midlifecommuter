#!/usr/bin/env bash
# Runs one uploaded job inside the Lightning Studio. Started detached by tools/lightning_job.py, which polls ~/job/status.
H=/teamspace/studios/this_studio; C=$H/cache; J=$H/job
echo running > $J/status
bash $J/lightning_setup.sh > $J/setup.log 2>&1 || { echo "setup failed" >> $J/run.log; echo failed > $J/status; exit 1; }
for link in /tmp/ComfyUI; do [ -L $link ] || { rm -rf $link; ln -s $C/ComfyUI $link; }; done
rm -rf /kaggle/input /kaggle/working; mkdir -p /kaggle/input /kaggle/working/out
ln -s $J/assets /kaggle/input/assets
[ -d $J/shots ] && ln -s $J/shots /kaggle/input/shots
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > $J/gpu.txt 2>&1
STUDIO_OUT=/kaggle/working/out HF_HOME=$C/hf PYTHONUNBUFFERED=1 STUDIO_DEPS_READY=1 STUDIO_PLATES=$C/plates \
  STUDIO_SHOTS=/kaggle/input/shots $H/py311/bin/python $J/kernel.py > $J/run.log 2>&1
echo "rc=$?" >> $J/run.log
rm -rf $J/out && cp -r /kaggle/working/out $J/out
echo done > $J/status
