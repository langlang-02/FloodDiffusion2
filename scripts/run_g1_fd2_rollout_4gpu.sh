#!/usr/bin/env bash
set -euo pipefail
cd /data/langlang/Project/FloodDiffusion2
[[ $(id -un) == langlang ]] || { echo 'Run as langlang'; exit 1; }
export TMPDIR=/data/langlang/tmp/fd2 TMP=/data/langlang/tmp/fd2 TEMP=/data/langlang/tmp/fd2
mkdir -p "$TMPDIR"
unset WANDB_API_KEY
export WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_ENTITY=langlang-02-ustc WANDB_MODE=online
export CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
run_dir=outputs/g1_fd2_selfrollout3_from100_semantic_20261111
mkdir -p "$run_dir"
exec 9>"$run_dir/train.lock"
flock -n 9 || { echo 'Training launcher already active'; exit 1; }
resume_args=()
if [[ -f "$run_dir/latest.pt" ]]; then resume_args=(--resume "$run_dir/latest.pt"); fi
/data/langlang/envs/gentrack-momask/bin/python -m torch.distributed.run --standalone --nproc_per_node=4 \
 train_g1_fd2.py --output "$run_dir" --epochs 100 --batch-per-gpu 128 --windows 8 --eval-every 0 \
 --init-checkpoint outputs/g1_fd2_rot69_segment_clip_k8_500ep_bs128/epoch_0100.pt \
 --expected-init-epoch 100 --init-weights ema --lr 2e-5 --rollout-depth 3 \
 --history-max-prob .8 --history-warmup-epochs 5 --history-ramp-epochs 75 \
 --semantic-every 20 --semantic-baseline outputs/fd2_epoch100_semantics_20261111 "${resume_args[@]}" "$@" \
 2>&1 | tee -a "$run_dir/train.log"
