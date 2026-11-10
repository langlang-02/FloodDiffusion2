#!/usr/bin/env bash
set -euo pipefail
cd /data/langlang/Project/FloodDiffusion2
[[ $(id -un) == langlang ]] || { echo 'Run as langlang'; exit 1; }
# DataLoader IPC sockets and Python temporary files must use the data volume.
# Keep this path short enough for Unix-domain socket addresses.
export TMPDIR=/data/langlang/tmp/fd2
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR"
chmod 700 "$TMPDIR"
[[ -w "$TMPDIR" ]] || { echo "Temporary directory is not writable: $TMPDIR"; exit 1; }
unset WANDB_API_KEY
export WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_ENTITY=langlang-02-ustc WANDB_MODE=online
export CUDA_VISIBLE_DEVICES=1,2,3 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
mkdir -p outputs
/data/langlang/envs/gentrack-momask/bin/python -m torch.distributed.run --standalone --nproc_per_node=3 \
  train_g1_fd2.py --output outputs/g1_fd2_rot69_segment_clip_k8_500ep_bs128 \
  --epochs 500 --batch-per-gpu 64 --windows 8 --eval-every 0 "$@" \
  2>&1 | tee -a outputs/g1_fd2_rot69_segment_clip_k8_500ep_bs128.log
