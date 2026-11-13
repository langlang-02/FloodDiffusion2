#!/usr/bin/env python3
"""Matched noisy-history four-GPU benchmark on identical motion IDs."""
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g1_fd2.data import SegmentMotions, collate, conditions, load_labels, read_index
from g1_fd2.model import G1FD2
from g1_fd2.vae import encode_motion, load_vae, sha256, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, required=True)
    parser.add_argument('--rollout-depth', type=int, required=True)
    parser.add_argument('--history-noise-std', type=float, default=.1)
    parser.add_argument('--history-probability', type=float, default=.8)
    parser.add_argument('--warmup-samples', type=int, default=1024)
    parser.add_argument('--measure-samples', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=20261103)
    args = parser.parse_args()
    assert args.warmup_samples % args.batch == args.measure_samples % args.batch == 0
    rank, local, world = (int(os.environ[k]) for k in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE'))
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    dist.init_process_group('nccl', device_id=device)
    torch.set_num_threads(2)
    torch.manual_seed(3407)
    np.random.seed(3407 + rank)
    random.seed(3407 + rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = ck['identity']['config']
    labels, eligible, _ = load_labels(cfg['segment_data'], cfg['data_root'])
    rows = [r for r in read_index(cfg['data_root'], 'train') if r['id'] in eligible]
    train_samples = len(rows)
    samples_per_rank = args.warmup_samples + args.measure_samples
    choices = np.random.default_rng(args.seed).permutation(len(rows))[:world * samples_per_rank]
    rows = [rows[i] for i in choices[rank::world]]
    model = G1FD2(cfg['clip'], device, cfg['hidden_dim'], cfg['layers'], cfg['windows'], cfg['activation_checkpointing']).to(device)
    model.load_state_dict(ck['model'], strict=True)
    model.model.load_state_dict(ck['ema'], strict=True)
    model.train()
    ema = copy.deepcopy(model.model).eval().requires_grad_(False)
    ema.load_state_dict(ck['ema'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, betas=(.9, .99), weight_decay=0.)
    epoch, step = ck['epoch'], ck['step']
    del ck
    vae, _ = load_vae(cfg['vae'], device)
    ddp = DDP(model, device_ids=[local])
    loader = DataLoader(SegmentMotions(rows, cfg['rot_root'], labels), batch_size=args.batch,
                        num_workers=cfg['workers'], collate_fn=collate, pin_memory=True)
    iterator = iter(loader)
    timings = []
    warm_steps, measure_steps = args.warmup_samples // args.batch, args.measure_samples // args.batch

    def update():
        features, lengths, texts, _ = next(iterator)
        # Match production's data transfer, VAE, CLIP, model, optimizer and EMA.
        features, lengths = features.to(device), lengths.to(device)
        latent = encode_motion(vae, features)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = ddp(dict(feature=latent, feature_length=1 + (lengths - 1 + 3) // 4,
                            rollout_depth=args.rollout_depth, history_noise_std=args.history_noise_std,
                            history_probability=args.history_probability, **conditions(texts)))['total']
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite benchmark loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for e, m in zip(ema.parameters(), model.model.parameters()):
                e.lerp_(m, .01)
        return float(loss.detach())

    for _ in range(warm_steps):
        update()
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    for index in range(measure_steps):
        start = time.perf_counter()
        loss = update()
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
        if rank == 0 and ((index + 1) % max(1, measure_steps // 4) == 0):
            print(json.dumps(dict(batch=args.batch,measured_step=index+1,total_steps=measure_steps,
                                  seconds=time.perf_counter()-began,loss=loss)), flush=True)
    elapsed = time.perf_counter() - began
    rank_result = dict(rank=rank, elapsed_seconds=elapsed, step_seconds=timings,
                       peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                       peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                       measured_ids=[r['id'] for r in rows[args.warmup_samples:]])
    results = [None] * world
    dist.all_gather_object(results, rank_result)
    if rank == 0:
        elapsed = max(r['elapsed_seconds'] for r in results)
        throughput = args.measure_samples * world / elapsed
        result = dict(batch_per_gpu=args.batch,global_batch=args.batch*world,world_size=world,
                      physical_gpus=os.environ['CUDA_VISIBLE_DEVICES'],activation_checkpointing=cfg['activation_checkpointing'],
                      windows=cfg['windows'],checkpoint=str(args.checkpoint),checkpoint_sha256=sha256(args.checkpoint),
                      epoch=epoch,step=step,seed=args.seed,rollout_depth=args.rollout_depth,history_noise_std=args.history_noise_std,history_probability=args.history_probability,initializer_weights='ema',optimizer='fresh AdamW lr2e-5',warmup_samples_per_rank=args.warmup_samples,
                      measured_samples=args.measure_samples*world,measured_steps=measure_steps,
                      elapsed_seconds=elapsed,samples_per_second=throughput,
                      mean_step_seconds=elapsed/measure_steps,estimated_epoch_seconds=train_samples/throughput,
                      peak_allocated_gib=max(r['peak_allocated_gib'] for r in results),
                      peak_reserved_gib=max(r['peak_reserved_gib'] for r in results),ranks=results,
                      scope='4GPU DDP: data loading, frozen VAE/CLIP, FD2 K8 forward/backward, allreduce, AdamW, EMA; excludes validation/checkpoint disk writes')
        write_json(args.output, result)
        print(json.dumps({k:v for k,v in result.items() if k!='ranks'}), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
