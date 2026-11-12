"""Postprocess verified completed jobs, then score semantics when GPUs are free."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PHYSICS='/data/langlang/envs/supermimic-latent/bin/python'
SEMANTIC='/data/langlang/envs/gentrack-momask/bin/python'


def identity(pid):
    try:
        stat=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return stat[19],Path(f'/proc/{pid}/cmdline').read_bytes()
    except FileNotFoundError:return None


def main():
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);p.add_argument('--suite',required=True);a=p.parse_args()
    suite=Path(a.suite).resolve();out=suite.parent
    original=identity(a.pid);assert original and b'robustness.launch' in original[1]
    files=sorted((ROOT/'robustness_analysis').glob('*.py'))
    (out/'analysis_identity.json').write_text(json.dumps({str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2))
    def run(module,extra,python=PHYSICS,gpu=''):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
        (out/'postprocess_status.json').write_text(json.dumps(dict(stage=module,arguments=extra,time=time.time())))
        subprocess.run([python,'-m',module,*extra],cwd=ROOT,env=env,check=True)
    last=-1
    while identity(a.pid)==original:
        completed=len(list(suite.glob('epoch*/DONE')))
        if completed!=last:
            run('robustness_analysis.physical',[str(suite),'--suite'])
            run('robustness_analysis.summarize',['--suite',str(suite),'--partial']);last=completed
        time.sleep(20)
    assert (suite/'DONE').exists(),'Simulation process exited without complete suite; do not publish final results'
    run('robustness_analysis.physical',[str(suite),'--suite'])
    for encoder in ['tmr','omg']:
        run('robustness_analysis.semantic',['--suite',str(suite),'--encoder',encoder],SEMANTIC,'0')
    run('robustness_analysis.summarize',['--suite',str(suite)])
    (out/'postprocess_status.json').write_text(json.dumps(dict(stage='finished',time=time.time())))
    print('POSTPROCESS_COMPLETE',flush=True)

if __name__=='__main__':main()
