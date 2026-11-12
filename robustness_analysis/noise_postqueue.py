"""Wait for supplemental simulation, score all existing noisy checkpoints."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
from .queue import identity
ROOT=Path(__file__).resolve().parents[1]
PHYSICS='/data/langlang/envs/supermimic-latent/bin/python'
SEMANTIC='/data/langlang/envs/gentrack-momask/bin/python'


def main():
    parent=ROOT/'outputs/tracker_robustness_20261113/noise';suite=parent/'main'
    parser=argparse.ArgumentParser();parser.add_argument('--pid',type=int,required=True)
    pid=parser.parse_args().pid;original=identity(pid);assert original and b'robustness_analysis.noise_suite' in original[1]
    files=['semantic_v2.py','summarize_v2.py','physical.py','noise_postqueue.py']
    (parent/'analysis_identity.json').write_text(json.dumps({f:hashlib.sha256((ROOT/'robustness_analysis'/f).read_bytes()).hexdigest() for f in files},indent=2))
    def run(module,args,python=PHYSICS,gpu=''):
        (parent/'postprocess_status.json').write_text(json.dumps(dict(stage=module,arguments=args,time=time.time())))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
        subprocess.run([python,'-m',module,*args],cwd=ROOT,env=env,check=True)
    (parent/'postprocess_status.json').write_text(json.dumps(dict(stage='waiting',pid=pid,starttime=original[0])))
    last=0
    while identity(pid)==original:
        count=len(list(suite.glob('epoch*/DONE')))
        if count>last:
            run('robustness_analysis.physical',[str(suite),'--suite'])
            run('robustness_analysis.summarize_v2',['--suite',str(suite),'--epochs','0','25','50','69','--branch','gaussian_history','--partial']);last=count
        time.sleep(20)
    assert (suite/'DONE').exists(),'Supplemental simulation did not complete'
    run('robustness_analysis.physical',[str(suite),'--suite'])
    for encoder in ['tmr','omg']:
        run('robustness_analysis.semantic_v2',['--suite',str(suite),'--encoder',encoder,'--epochs','0','25','50','69'],SEMANTIC,'0')
    run('robustness_analysis.summarize_v2',['--suite',str(suite),'--epochs','0','25','50','69','--branch','gaussian_history'])
    (parent/'postprocess_status.json').write_text(json.dumps(dict(stage='finished',time=time.time())))
    print('NOISE_POSTPROCESS_COMPLETE',flush=True)

if __name__=='__main__':main()
