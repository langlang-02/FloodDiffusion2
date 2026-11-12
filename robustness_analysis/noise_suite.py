"""Separate Gaussian-history branch with its own epoch386/raw-weight baseline."""
import concurrent.futures,fcntl,hashlib,json,os,subprocess,time
from pathlib import Path
from .queue import identity
ROOT=Path(__file__).resolve().parents[1]
PYTHON='/data/langlang/envs/supermimic-latent/bin/python'


def main():
    parent=ROOT/'outputs/tracker_robustness_20261113';base=parent/'noise/main';base.mkdir(parents=True,exist_ok=True)
    lock=(base/'suite.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # Main suite+semantic analysis has priority. No GPU contention with its queue.
    pid=3709908;original=identity(pid)
    if original:
        assert b'robustness_analysis.queue' in original[1]
        (base/'waiting.json').write_text(json.dumps(dict(pid=pid,starttime=original[0],reason='wait for main physical and semantic completion')))
        while identity(pid)==original:time.sleep(20)
    assert json.loads((parent/'postprocess_status.json').read_text())['stage']=='finished','Main postprocessing must succeed before supplementary run'
    cohort=parent/'cohort.json';(base.parent/'cohort.json').write_bytes(cohort.read_bytes())
    checkpoints={0:parent/'noise_assets/baseline386_model_weights_v2.pt',25:ROOT/'outputs/g1_fd2_history_noise01_ep100_20261111/epoch_0025.pt',50:ROOT/'outputs/g1_fd2_history_noise01_ep100_20261111/epoch_0050.pt',69:parent/'noise_assets/noise_epoch0069.pt'}
    jobs=[dict(epoch=e,checkpoint=str(path),seed=seed,start=start,batch=8) for e,path in checkpoints.items() for seed in [1,2,3] for start in range(0,64,8)]
    files=list((ROOT/'robustness').glob('*.py'))
    provenance=json.loads((parent/'noise_assets/provenance.json').read_text())
    provenance['baseline_artifact']=str(checkpoints[0])
    provenance['baseline_verification']=json.loads((parent/'noise_assets/verification_v2.json').read_text())
    manifest=dict(branch='gaussian_history_noise_only',gpus=[0,1,2,3],seconds=32,force_N=100,jobs=jobs,initialization=provenance,
        cohort_sha256=hashlib.sha256(cohort.read_bytes()).hexdigest(),source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    destination=base/'manifest.json'
    if destination.exists():assert json.loads(destination.read_text())==manifest
    else:destination.write_text(json.dumps(manifest,indent=2))
    def worker(gpu):
        for index in range(gpu,len(jobs),4):
            job=jobs[index];name=f"epoch{job['epoch']:03d}_seed{job['seed']}_batch{job['start']:03d}";out=base/name
            if (out/'DONE').exists():continue
            out.mkdir(exist_ok=True)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
            cmd=[PYTHON,'-m','robustness.evaluate','--checkpoint',job['checkpoint'],'--cohort',str(cohort),'--output',str(out),'--start',str(job['start']),'--batch','8','--seed',str(job['seed']),'--seconds','32']
            with (out/'console.log').open('a') as log:
                proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                status=dict(gpu=gpu,pid=proc.pid,job=job,started=time.time(),state='running');(base/f'worker{gpu}.json').write_text(json.dumps(status))
                code=proc.wait();status.update(state='finished' if code==0 else 'failed',returncode=code,ended=time.time());(base/f'worker{gpu}.json').write_text(json.dumps(status))
                if code:raise RuntimeError(f'{name} failed:{code}')
            subprocess.run([PYTHON,'-m','robustness.audit',str(out)],cwd=ROOT,env=env,stdout=subprocess.DEVNULL,check=True)
            print(json.dumps(dict(completed=name,gpu=gpu,time=time.time())),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for future in [pool.submit(worker,i) for i in range(4)]:future.result()
    assert len(list(base.glob('epoch*/audit.json')))==96
    (base/'DONE').write_text('all96 supplemental jobs completed and audited\n')
    print('NOISE_SIMULATION_COMPLETE',flush=True)

if __name__=='__main__':main()
