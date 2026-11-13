"""Sequential four-GPU throughput sweep for the matched noisy-history runs."""
import argparse,json,os,subprocess,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PYTHON='/data/langlang/envs/gentrack-momask/bin/python'
CHECKPOINT='outputs/g1_fd2_rot69_segment_clip_k8_500ep_bs128/epoch_0100.pt'

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--batches',type=int,nargs='+',default=[64,128,256]);p.add_argument('--warmup',type=int,default=1024);p.add_argument('--measure',type=int,default=2048);a=p.parse_args()
    out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1,2,3',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
    records=[]
    for depth in [3,1]:
        for batch in a.batches:
            name=f'depth{depth}_bs{batch}';dest=out/f'{name}.json'
            if dest.exists():records.append(dict(name=name,state='complete',result=str(dest)));continue
            command=[PYTHON,'-m','torch.distributed.run','--standalone','--nproc_per_node=4','scripts/benchmark_g1_fd2_noisy_history.py','--checkpoint',CHECKPOINT,'--output',str(dest),'--batch',str(batch),'--rollout-depth',str(depth),'--warmup-samples',str(a.warmup),'--measure-samples',str(a.measure)]
            with (out/f'{name}.log').open('w') as log:
                proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                (out/'status.json').write_text(json.dumps(dict(name=name,pid=proc.pid,state='running',started=time.time())))
                code=proc.wait()
            record=dict(name=name,state='complete' if code==0 else 'failed',returncode=code,result=str(dest));records.append(record)
            (out/'runs.json').write_text(json.dumps(records,indent=2));print(json.dumps(record),flush=True)
            if code:
                log=(out/f'{name}.log').read_text()
                if 'out of memory' not in log.lower():raise RuntimeError(f'Unexpected benchmark error: {name}')
    (out/'status.json').write_text(json.dumps(dict(state='finished',time=time.time())))

if __name__=='__main__':main()
