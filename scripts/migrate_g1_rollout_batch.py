"""Migrate stopped rollout training without changing learned state or LR phase."""
import argparse
import copy
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from g1_fd2.vae import sha256,write_json
from g1_fd2.schedule import cosine_progress,learning_rate
from migrate_g1_fd2_batch import assert_equal


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--benchmark',type=Path,required=True);a=p.parse_args()
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            cmd=(proc/'cmdline').read_bytes().split(b'\0')
            if b'train_g1_fd2.py' in cmd and b'--output' in cmd:
                dest=Path(cmd[cmd.index(b'--output')+1].decode())
                if not dest.is_absolute():dest=(proc/'cwd').resolve()/dest
                if dest.resolve()==a.run.resolve():raise RuntimeError(f'Training still live: {proc.name}')
        except (PermissionError,FileNotFoundError):pass
    summary=json.loads(a.benchmark.read_text());batch=summary['selected_batch_per_gpu']
    source=a.run/'latest.pt';parent=torch.load(source,map_location='cpu',weights_only=False)
    old=parent['identity'];assert sha256(source)==summary['checkpoint_sha256']
    assert json.loads((a.run/'identity.json').read_text())==old
    original=a.benchmark.parent/'original_source'
    for f,h in old['code_sha256'].items():assert sha256(original/f)==h,f
    archive=a.run/f'batch{old["config"]["batch_per_gpu"]}_archive_epoch{parent["epoch"]:04d}'
    archive.mkdir(exist_ok=False);shutil.copytree(original,archive/'source')
    for filename in ['latest.pt','identity.json','wandb_run.json','live_status.json','status.json']:
        if (a.run/filename).exists():shutil.copy2(a.run/filename,archive/filename)
    identity=copy.deepcopy(old);identity['config']['batch_per_gpu']=batch
    for name in list(identity['code_sha256'])+['g1_fd2/schedule.py']:
        identity['code_sha256'][name]=sha256(ROOT/name)
    identity['git_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    steps_per_epoch=math.ceil((old['train_samples']//old['world_size'])/batch)
    total=parent['step']+(old['config']['epochs']-parent['epoch'])*steps_per_epoch
    anchor=dict(step=parent['step'],progress=cosine_progress(parent['step'],parent['schedule_total'],parent.get('lr_schedule_anchor')))
    migrated=dict(parent,identity=identity,schedule_total=total,lr_schedule_anchor=anchor)
    output=a.run/f'batch{batch}_resume.pt';assert not output.exists()
    torch.save(migrated,output)
    loaded=torch.load(output,map_location='cpu',weights_only=False)
    for key in parent:
        if key not in ['identity','schedule_total','lr_schedule_anchor']:assert_equal(parent[key],loaded[key],key)
    peak=old['config']['lr'];old_lr=learning_rate(parent['step'],parent['schedule_total'],peak,parent.get('lr_schedule_anchor'))
    new_lr=learning_rate(parent['step'],total,peak,anchor);assert abs(old_lr-new_lr)<1e-15
    report=dict(epoch=parent['epoch'],step=parent['step'],old_batch=old['config']['batch_per_gpu'],new_batch=batch,
        old_schedule_total=parent['schedule_total'],new_schedule_total=total,lr_before=old_lr,lr_after=new_lr,
        anchor=anchor,benchmark=str(a.benchmark),benchmark_sha256=sha256(a.benchmark),
        archived_checkpoint=str(archive/'latest.pt'),archived_sha256=sha256(archive/'latest.pt'),
        migrated_sha256=sha256(output),verified_unchanged=['model','ema','optimizer','rng','epoch','step','semantic_best'],
        old_identity=old,new_identity=identity)
    write_json(a.run/'batch_size_migration.json',report)
    temporary=source.with_suffix('.migration.tmp');shutil.copy2(output,temporary);temporary.replace(source)
    write_json(a.run/'identity.json',identity)
    print(json.dumps({k:v for k,v in report.items() if k not in ['old_identity','new_identity']},indent=2))


if __name__=='__main__':main()
