"""Validate matched benchmark inputs and select highest aggregate throughput."""
import argparse
import json
import hashlib
from pathlib import Path


def summarize(directory):
    records=[]
    for file in sorted(directory.glob('batch_*.json')):
        row=json.loads(file.read_text())
        if 'samples_per_second' in row:records.append((file,row))
    if not records:raise ValueError('No successful benchmarks')
    reference=records[0][1]
    grouped={}
    for file,row in records:
        for key in ['checkpoint_sha256','world_size','seed','rollout_depth','history_probability','warmup_samples_per_rank','measured_samples']:
            if row[key]!=reference[key]:raise ValueError(f'Mismatched benchmark {key}: {file}')
        assert [r['measured_ids'] for r in row['ranks']]==[r['measured_ids'] for r in reference['ranks']]
        grouped.setdefault(row['batch_per_gpu'],[]).append((file,row))
    candidates=[]
    for batch,runs in grouped.items():
        seconds=sum(r['elapsed_seconds'] for _,r in runs)
        samples=sum(r['measured_samples'] for _,r in runs)
        candidates.append(dict(batch_per_gpu=batch,global_batch=batch*reference['world_size'],
            samples_per_second=samples/seconds,peak_allocated_gib=max(r['peak_allocated_gib'] for _,r in runs),
            peak_reserved_gib=max(r['peak_reserved_gib'] for _,r in runs),
            repetitions=len(runs),individual_rates=[r['samples_per_second'] for _,r in runs],
            files=[str(f) for f,_ in runs]))
    candidates.sort(key=lambda r:r['samples_per_second'],reverse=True)
    return dict(selected_batch_per_gpu=candidates[0]['batch_per_gpu'],checkpoint_sha256=reference['checkpoint_sha256'],
        epoch=reference['epoch'],step=reference['step'],history_probability=reference['history_probability'],rollout_depth=reference['rollout_depth'],
        matched_sample_ids_verified=True,benchmark_script_sha256=hashlib.sha256(Path(__file__).with_name('benchmark_g1_fd2_rollout_batch.py').read_bytes()).hexdigest(),candidates=candidates)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args()
    result=summarize(args.directory)
    (args.directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
