"""Run matched noisy self-rollout then noisy GT-history training on GPUs0-3."""
import argparse,fcntl,getpass,hashlib,json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PYTHON='/data/langlang/envs/gentrack-momask/bin/python'
CHECKPOINT=ROOT/'outputs/g1_fd2_rot69_segment_clip_k8_500ep_bs128/epoch_0100.pt'

def write(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)

def main():
    p=argparse.ArgumentParser();p.add_argument('--selection',required=True);p.add_argument('--output',default='outputs/fd2_matched_noise_20261114');a=p.parse_args()
    assert getpass.getuser()=='langlang','Use langlang credentials'
    out=(ROOT/a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'training_queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    report=Path(a.selection).resolve();selection=json.loads(report.read_text())
    with CHECKPOINT.open('rb') as f:checkpoint_sha=hashlib.file_digest(f,'sha256').hexdigest()
    assert checkpoint_sha=='1f92f7c707faae71508387e68db23eed5c7757839754275f1b99870f6c1518c3'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1,2,3',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1',TMPDIR='/data/langlang/tmp/fd2',TMP='/data/langlang/tmp/fd2',TEMP='/data/langlang/tmp/fd2',WANDB_BASE_URL='https://api.forge.coreweave.com',WANDB_ENTITY='langlang-02-ustc',WANDB_MODE='online')
    env.pop('WANDB_API_KEY',None)
    jobs=[]
    for depth,name in [(3,'selfrollout3_noise01_from100'),(1,'gt_history_noise01_from100')]:
        run=out/name;batch=selection['selected'][str(depth)]['batch_per_gpu']
        command=[PYTHON,'-m','torch.distributed.run','--standalone','--nproc_per_node=4','train_g1_fd2.py','--output',str(run),'--epochs','100','--batch-per-gpu',str(batch),'--windows','8','--eval-every','0','--init-checkpoint',str(CHECKPOINT),'--expected-init-epoch','100','--init-weights','ema','--lr','2e-5','--rollout-depth',str(depth),'--history-noise-std','.1','--history-max-prob','.8','--history-warmup-epochs','5','--history-ramp-epochs','75','--semantic-every','20','--semantic-baseline','outputs/fd2_epoch100_semantics_20261111','--benchmark-report',str(report)]
        jobs.append(dict(name=name,depth=depth,batch_per_gpu=batch,output=str(run),command=command))
    manifest=dict(jobs=jobs,initializer_sha256=checkpoint_sha,initializer_weights='ema',gpus=[0,1,2,3],order='self-rollout+noise completes before GT-history+noise starts',selection=str(report))
    if (out/'queue_manifest.json').exists():assert json.loads((out/'queue_manifest.json').read_text())==manifest
    else:write(out/'queue_manifest.json',manifest)
    for index,job in enumerate(jobs):
        run=Path(job['output']);run.mkdir(exist_ok=True)
        if (run/'VERIFIED_COMPLETE.json').exists():continue
        command=list(job['command'])
        if (run/'latest.pt').exists():command+=['--resume',str(run/'latest.pt')]
        with (run/'train.log').open('a') as log:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            write(out/'queue_status.json',dict(stage='training',job=index+1,name=job['name'],pid=proc.pid,started=time.time(),pending=[j['name'] for j in jobs[index+1:]]))
            code=proc.wait()
        if code:
            write(out/'queue_status.json',dict(stage='failed',job=index+1,name=job['name'],returncode=code,time=time.time()))
            raise RuntimeError(f"Training failed: {job['name']} ({code}); next job was not started")
        import torch
        ck=torch.load(run/'latest.pt',map_location='cpu',weights_only=False,mmap=True)
        assert ck['epoch']==100 and ck['identity']['init_checkpoint_sha256']==checkpoint_sha
        assert ck['identity']['config']['rollout_depth']==job['depth']
        assert ck['identity']['config']['history_noise_std']==.1
        semantic=json.loads((run/'semantic_latest.json').read_text());assert semantic['epoch']==100
        track=json.loads((run/'wandb_run.json').read_text())
        write(run/'VERIFIED_COMPLETE.json',dict(epoch=100,initializer_sha256=checkpoint_sha,semantic=semantic,wandb=track,time=time.time()))
        del ck
    write(out/'queue_status.json',dict(stage='finished',jobs=2,time=time.time()))

if __name__=='__main__':main()
