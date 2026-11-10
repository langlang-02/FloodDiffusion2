#!/usr/bin/env bash
set -euo pipefail
cd /data/langlang/Project/FloodDiffusion2
[[ $(id -un) == langlang ]] || { echo 'Run as langlang'; exit 1; }
export TMPDIR=/data/langlang/tmp/fd2
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR"
chmod 700 "$TMPDIR"
unset WANDB_API_KEY
export WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_ENTITY=langlang-02-ustc WANDB_MODE=online
export CUDA_VISIBLE_DEVICES=1,2,3 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
run_dir=outputs/g1_fd2_history_noise01_ep100_20261111
mkdir -p "$run_dir"
/data/langlang/envs/gentrack-momask/bin/python -m torch.distributed.run --standalone --nproc_per_node=3 \
 train_g1_fd2.py --output "$run_dir" --epochs 100 --batch-per-gpu 64 --windows 8 --eval-every 10 \
 --init-checkpoint outputs/g1_fd2_rot69_segment_clip_k8_500ep_bs128/latest.pt \
 --lr 2e-5 --history-noise-std .1 --history-max-prob .8 \
 --history-warmup-epochs 5 --history-ramp-epochs 75 "$@" \
 2>&1 | tee -a "$run_dir/train.log"
