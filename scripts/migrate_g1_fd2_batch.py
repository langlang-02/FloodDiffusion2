#!/usr/bin/env python3
"""Archive a stopped run and change only batch size and remaining LR horizon."""
import argparse
import copy
import json
import math
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g1_fd2.vae import sha256, write_json


def assert_equal(left, right, name='state'):
    if torch.is_tensor(left):
        if not torch.equal(left, right):
            raise AssertionError(f'Changed tensor: {name}')
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), name
        for key in left:
            assert_equal(left[key], right[key], f'{name}.{key}')
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right), name
        for index, (a, b) in enumerate(zip(left, right)):
            assert_equal(a, b, f'{name}.{index}')
    else:
        import numpy as np
        if isinstance(left, np.ndarray):
            assert np.array_equal(left, right), name
        else:
            assert left == right, name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--batch', type=int, required=True)
    parser.add_argument('--benchmark-summary', type=Path, required=True)
    args = parser.parse_args()
    # Refuse migration while a production worker for this output still exists.
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            cmd = (path / 'cmdline').read_bytes().split(b'\0')
            if b'train_g1_fd2.py' in cmd and b'--output' in cmd:
                destination = Path(cmd[cmd.index(b'--output') + 1].decode())
                if not destination.is_absolute():
                    destination = (path / 'cwd').resolve() / destination
                if destination.resolve() == args.run.resolve():
                    raise RuntimeError(f'Production PID {path.name} still exists')
        except (FileNotFoundError, PermissionError):
            pass
    source = args.run / 'latest.pt'
    parent = torch.load(source, map_location='cpu', weights_only=False)
    old_identity = parent['identity']
    old_batch = old_identity['config']['batch_per_gpu']
    assert args.batch > 0 and args.batch != old_batch
    assert json.loads((args.run / 'identity.json').read_text()) == old_identity
    benchmark = json.loads(args.benchmark_summary.read_text())
    assert benchmark['selected_batch_per_gpu'] == args.batch
    assert benchmark['checkpoint_sha256'] == sha256(source)
    for path, digest in old_identity['code_sha256'].items():
        assert sha256(ROOT / path) == digest, path
    archive = args.run / f'batch{old_batch}_archive_epoch{parent["epoch"]:04d}'
    archive.mkdir(exist_ok=False)
    shutil.copy2(source, archive / 'latest.pt')
    for name in ('identity.json', 'wandb_run.json', 'live_status.json', 'status.json'):
        if (args.run / name).exists():
            shutil.copy2(args.run / name, archive / name)
    for path in list(old_identity['code_sha256']) + ['scripts/run_g1_fd2_segment_3gpu.sh']:
        target = archive / 'source' / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, target)
    identity = copy.deepcopy(old_identity)
    identity['config']['batch_per_gpu'] = args.batch
    remaining_epochs = identity['config']['epochs'] - parent['epoch']
    steps_per_epoch = math.ceil((identity['train_samples'] // identity['world_size']) / args.batch)
    new_total = parent['step'] + remaining_epochs * steps_per_epoch
    migrated = dict(parent, identity=identity, schedule_total=new_total)
    destination = args.run / f'batch{args.batch}_resume.pt'
    if destination.exists():
        raise FileExistsError(destination)
    temp = destination.with_suffix('.tmp')
    torch.save(migrated, temp)
    temp.replace(destination)
    loaded = torch.load(destination, map_location='cpu', weights_only=False)
    for key in parent:
        if key not in ('identity', 'schedule_total'):
            assert_equal(parent[key], loaded[key], key)
    assert loaded['identity'] == identity and loaded['schedule_total'] == new_total
    report = dict(parent_checkpoint=str(archive/'latest.pt'),parent_sha256=sha256(archive/'latest.pt'),
                  migrated_checkpoint=str(destination),migrated_sha256=sha256(destination),
                  old_batch_per_gpu=old_batch,new_batch_per_gpu=args.batch,
                  global_batch=args.batch*identity['world_size'],epoch=parent['epoch'],step=parent['step'],
                  old_schedule_total=parent['schedule_total'],new_schedule_total=new_total,
                  steps_per_remaining_epoch=steps_per_epoch,remaining_epochs=remaining_epochs,
                  benchmark_summary=str(args.benchmark_summary),benchmark_sha256=sha256(args.benchmark_summary),
                  old_identity=old_identity,new_identity=identity,
                  unchanged_state_verified=['model','ema','optimizer','rng','epoch','step','best'],
                  warmup='unchanged1000cumulativeupdates; no restart',learning_rate='same peak/floor; remaining cosine horizon ends at epoch500')
    write_json(args.run / 'batch_size_migration.json', report)
    # Publish the verified migration as the normal recovery checkpoint. The
    # original is retained in archive, so recovery never reverts to the old BS.
    temp_latest = source.with_suffix('.migration.tmp')
    shutil.copy2(destination, temp_latest)
    temp_latest.replace(source)
    write_json(args.run / 'identity.json', identity)
    print(json.dumps({k:v for k,v in report.items() if k not in ('old_identity','new_identity')},indent=2))


if __name__ == '__main__':
    main()
