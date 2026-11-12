"""Four physical-GPU workers, durable per-job status and audited outputs."""
import argparse,concurrent.futures,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PYTHON='/data/langlang/envs/supermimic-latent/bin/python'


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='outputs/tracker_robustness_20261113/main');a=p.parse_args()
    base=(ROOT/a.root).resolve();base.mkdir(parents=True,exist_ok=True)
    lock=(base/'suite.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cohort=ROOT/'outputs/tracker_robustness_20261113/cohort.json'
    checkpoints={0:ROOT/'outputs/g1_fd2_rot69_segment_clip_k8_500ep_bs128/epoch_0100.pt'}
    checkpoints.update({e:ROOT/f'outputs/g1_fd2_selfrollout3_from100_semantic_20261111/epoch_{e:04d}.pt' for e in [20,40,60,80,100]})
    files=list((ROOT/'robustness').glob('*.py'))+[ROOT/'g1_fd2/model.py',ROOT/'g1_fd2/vae.py',ROOT/'models/diffusion_forcing_wan.py',ROOT/'models/tools/wan_vae_1d.py']
    source={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    jobs=[dict(epoch=e,checkpoint=str(path),seed=seed,start=start,batch=8) for e,path in checkpoints.items() for seed in [1,2,3] for start in range(0,64,8)]
    manifest=dict(gpus=[0,1,2,3],seconds=32,force_N=100,cohort=str(cohort),cohort_sha256=hashlib.sha256(cohort.read_bytes()).hexdigest(),source_sha256=source,jobs=jobs,
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    dest=base/'manifest.json'
    if dest.exists():assert json.loads(dest.read_text())==manifest,'Suite source/config changed'
    else:dest.write_text(json.dumps(manifest,indent=2))
    def worker(gpu):
        for index in range(gpu,len(jobs),4):
            job=jobs[index];name=f"epoch{job['epoch']:03d}_seed{job['seed']}_batch{job['start']:03d}";out=base/name
            if (out/'DONE').exists():continue
            out.mkdir(exist_ok=True)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
            cmd=[PYTHON,'-m','robustness.evaluate','--checkpoint',job['checkpoint'],'--cohort',str(cohort),'--output',str(out),'--start',str(job['start']),'--batch',str(job['batch']),'--seed',str(job['seed']),'--seconds','32']
            with (out/'console.log').open('a') as log:
                proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                status=dict(gpu=gpu,pid=proc.pid,job=job,started=time.time(),state='running')
                (base/f'worker{gpu}.json').write_text(json.dumps(status,indent=2));code=proc.wait()
                status.update(state='finished' if code==0 else 'failed',returncode=code,ended=time.time())
                (base/f'worker{gpu}.json').write_text(json.dumps(status,indent=2))
                if code:raise RuntimeError(f'{name} failed with code{code}; see console.log')
            audited=subprocess.run([PYTHON,'-m','robustness.audit',str(out)],cwd=ROOT,env=env,stdout=subprocess.DEVNULL)
            if audited.returncode:raise RuntimeError(f'{name} audit failed')
            print(json.dumps(dict(completed=name,gpu=gpu,time=time.time())),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(worker,i) for i in range(4)]
        for future in futures:future.result()
    assert all((base/f"epoch{j['epoch']:03d}_seed{j['seed']}_batch{j['start']:03d}"/'audit.json').exists() for j in jobs)
    (base/'DONE').write_text('all144 jobs completed and audited\n')

if __name__=='__main__':main()
