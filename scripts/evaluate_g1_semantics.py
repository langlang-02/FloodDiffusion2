"""Fixed-cohort EMA generation and pinned TMR/OMG semantic evaluations.

Each encoder runs in an isolated process. Reference embeddings are reused only
for exact matching cohort rows; generator metrics never use GT prefix injection.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TMR = ROOT/'outputs/tmr_fd1_fd2_20261110'
OMG = ROOT/'outputs/omg_three_ckpt_20261110'


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def tmr_score(out):
    import numpy as np
    import evaluate_g1_tmr_comparison as base
    from motius.evaluation import TMRG1Evaluator
    from motius.evaluation.metrics import aggregate_t2m_metrics
    base.validate_adapter()
    cohort=json.loads((out/'cohort.json').read_text())
    reference=json.loads((TMR/'cohort.json').read_text())
    assert cohort == reference[:len(cohort)]
    calibration=json.loads((TMR/'calibration.json').read_text())
    assert calibration['real_motion']['r_precision'][0] > calibration['shuffled_motion']['r_precision'][0]+.05
    evaluator=TMRG1Evaluator.from_pretrained(TMR/'evaluator',device='cuda:0',batch_size=64,local_files_only=True)
    captions=[];motions=[]
    for ex in cohort:
        native=np.load(out/'fd2'/f"{ex['row']['id']}.npy")
        assert native.shape==(ex['row']['frames'],38)
        for seg in ex['segments']:
            captions.append(seg['text']);motions.append(base.convert(native[seg['start']:seg['stop']]))
    pred=evaluator.encode_motions(motions);n=len(pred)
    assert np.isfinite(pred).all()
    np.save(out/'tmr_embeddings.npy',pred)
    text=np.load(TMR/'text_embeddings.npy')[:n];gt=np.load(TMR/'gt_embeddings.npy')[:n]
    groups=[' '.join(t.lower().split()) for t in captions]
    kwargs=dict(n_repeats=5,chunk=32,seed=20261110)
    result=dict(paired=aggregate_t2m_metrics(text,gt,pred,**kwargs),
                multi_positive=aggregate_t2m_metrics(text,gt,pred,positive_group_ids=groups,**kwargs),segments=n)
    (out/'tmr.json').write_text(json.dumps(result,indent=2))


def omg_score(out):
    import numpy as np
    import torch
    import evaluate_g1_omg as base
    torch.manual_seed(20261110);np.random.seed(20261110)
    ck=base.load_checkpoint();cfg=ck['config']
    kin=base.G1Kinematics().to(base.DEVICE);base.validate(kin)
    ids={x['row']['id'] for x in json.loads((out/'cohort.json').read_text())}
    all_rows=json.loads((OMG/'cohort.json').read_text())
    indices=[i for i,r in enumerate(all_rows) if r['id'] in ids]
    rows=[all_rows[i] for i in indices]
    if len(rows)<32:raise ValueError('OMG retrieval requires >=32 segments')
    key=cfg['motion_key']
    kwargs={k:cfg[k] for k in ['movement_dim','hidden_dim','movement_mode','temporal_kind','num_layers','num_heads','mlp_ratio','dropout','max_len'] if k in cfg}
    kwargs.update(input_dim=(kin.num_bodies-(key=='body_link_pos_local'))*3,output_dim=cfg.get('embedding_dim',512))
    encoder=base.MotionEncoder(**kwargs).to(base.DEVICE).eval()
    encoder.load_state_dict(ck['motion_encoder'],strict=True)
    embeddings=[]
    with torch.inference_mode():
        for start in range(0,len(rows),64):
            poses=[]
            for row in rows[start:start+64]:
                native=np.load(out/'fd2'/f"{row['id']}.npy")
                q=base.native_to_qpos(native[row['segment_start']:row['segment_stop']])
                s=row['resampled_crop_start'];poses.append(q[s:s+60])
            q=torch.from_numpy(np.stack(poses)).to(base.DEVICE)
            body=base.canonical_body_positions_from_qpos(q,kin)
            if key=='body_link_pos_local':body=body[:,:,1:]
            embeddings.append(encoder(body,valid_mask=torch.ones(body.shape[:2],device=base.DEVICE,dtype=torch.bool)).cpu().numpy())
    pred=np.concatenate(embeddings);assert np.isfinite(pred).all()
    np.save(out/'omg_embeddings.npy',pred)
    text=np.load(OMG/'text_embeddings.npy')[indices];gt=np.load(OMG/'gt_embeddings.npy')[indices]
    groups=np.array([' '.join(r['text'].lower().split()) for r in rows])
    calibration=json.loads((OMG/'calibration.json').read_text())
    assert calibration['real']['r_precision'][0]>calibration['shuffled']['r_precision'][0]+.05
    result=base.metrics(pred,text,gt,groups);result['segments']=len(rows)
    (out/'omg.json').write_text(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--limit',type=int,default=0)
    p.add_argument('--phase',choices=['all','tmr','omg'],default='all');a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if a.phase=='tmr':tmr_score(out);return
    if a.phase=='omg':omg_score(out);return
    checkpoint=a.checkpoint.resolve()
    checkpoint_hash=digest(checkpoint)
    provenance=out/'provenance.json'
    if provenance.exists():
        assert json.loads(provenance.read_text())['checkpoint_sha256']==checkpoint_hash,'Cannot reuse outputs from different weights'
    rows=json.loads((TMR/'cohort.json').read_text())
    if a.limit:rows=rows[:a.limit]
    (out/'cohort.json').write_text(json.dumps(rows,indent=2))
    assets=[TMR/'cohort.json',TMR/'text_embeddings.npy',TMR/'gt_embeddings.npy',TMR/'evaluator/model.safetensors',OMG/'cohort.json',OMG/'text_embeddings.npy',OMG/'gt_embeddings.npy',Path('/data/langlang/cache/omg/evaluator/step_007000.pt')]
    provenance.write_text(json.dumps(dict(checkpoint=str(checkpoint),checkpoint_sha256=checkpoint_hash,assets={str(f):digest(f) for f in assets},generation_seed=20261110,weights='EMA',cohort='fixed external BONES-SEED validation; evaluator training overlap unknown'),indent=2))
    for name in ['fd2','gt']:(out/name).mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    commands=[[sys.executable,'scripts/generate_g1_tmr_cohort.py','--kind','fd2','--checkpoint',str(checkpoint),'--output',str(out),'--batch-size','32']]
    commands += [[sys.executable,__file__,'--phase',phase,'--output',str(out)] for phase in ['tmr','omg']]
    for phase,cmd in zip(['generation','tmr','omg'],commands):
        with (out/f'{phase}.log').open('a') as log:
            subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    tmr=json.loads((out/'tmr.json').read_text());omg=json.loads((out/'omg.json').read_text())
    flat={}
    for name,result in [('tmr',tmr['paired']),('omg',omg)]:
        for k,v in enumerate(result['r_precision'],1):flat[f'{name}/r_precision_top{k}']=v
        flat[f'{name}/matching_score']=result['matching_score']
        flat[f'{name}/fid']=result['fid']
    for name,values in [('tmr',tmr['multi_positive']['r_precision']),('omg',omg['same_caption_multi_positive_r'])]:
        for k,v in enumerate(values,1):flat[f'{name}/multi_positive_top{k}']=v
    flat['tmr/segments']=tmr['segments'];flat['omg/segments']=omg['segments']
    (out/'metrics.json').write_text(json.dumps(flat,indent=2));print(json.dumps(flat),flush=True)


if __name__=='__main__':main()
