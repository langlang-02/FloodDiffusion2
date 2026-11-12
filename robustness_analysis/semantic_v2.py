"""Parameterized semantic scorer; frozen v1 main scorer remains unchanged."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))


def collection(suite):
    records=[]
    for path in sorted(Path(suite).glob('epoch*/result.json')):
        result=json.loads(path.read_text());epoch=int(path.parent.name.split('_')[0][5:])
        for row in result['records']:
            records.append(dict(**row,epoch=epoch,path=str(path.parent/row['trajectory'])))
    return records


def text_cache(kind,cohort,base,out):
    if kind=='tmr':
        old=json.loads((base.OUT/'cohort.json').read_text())
        captions=[s['text'] for row in old for s in row['segments']]
        embeddings=np.load(base.OUT/'text_embeddings.npy')
    else:
        old=json.loads((base.OUT/'cohort.json').read_text());captions=[r['text'] for r in old]
        embeddings=np.load(base.OUT/'text_embeddings.npy')
    lookup={text:emb for text,emb in zip(captions,embeddings)}
    missing=list(dict.fromkeys(r['text'] for r in cohort if r['text'] not in lookup))
    if missing:
        assert kind=='omg'
        ck=base.load_checkpoint();cfg=ck['config']
        encoder=base.TextEncoder(output_dim=cfg.get('embedding_dim',512),model_name=str(base.ASSETS/'t5-3b-encoder'),max_length=cfg.get('text_max_length',100)).to(base.DEVICE).eval()
        encoder.proj.load_state_dict(ck['text_proj_state_dict'],strict=True)
        with torch.inference_mode():e=encoder(missing,device=base.DEVICE).cpu().numpy()
        lookup.update(zip(missing,e));del encoder,ck;torch.cuda.empty_cache()
    x=np.stack([lookup[r['text']] for r in cohort]);np.save(out/'text.npy',x)
    return x


def retrieval(pred,text,labels,kind):
    """Fixed32 candidates, five identical shuffles across all model conditions."""
    n=len(text);assert n==64
    hit1=np.zeros(n);hit3=np.zeros(n);rng=np.random.default_rng(20261113)
    for _ in range(5):
        order=rng.permutation(n)
        for start in range(0,n,32):
            ids=order[start:start+32]
            dist=((text[ids,None].astype(float)-pred[None,ids].astype(float))**2).sum(-1)
            if kind=='omg':dist=dist.T
            ranked=np.argsort(dist,axis=1)
            positive=np.array(labels)[ids,None]==np.array(labels)[ids][ranked]
            hit1[ids]+=positive[:,0]/5;hit3[ids]+=positive[:,:3].any(1)/5
    match=np.linalg.norm(pred-text,axis=1)
    cosine=(pred*text).sum(-1)/(np.linalg.norm(pred,axis=1)*np.linalg.norm(text,axis=1)).clip(1e-8)
    return dict(top1=hit1,top3=hit3,matching_distance=match,cosine=cosine)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',required=True);p.add_argument('--encoder',choices=['tmr','omg'],required=True);p.add_argument('--epochs',type=int,nargs='+',required=True);a=p.parse_args()
    suite=Path(a.suite);assert (suite/'DONE').exists(),'Wait for complete matched suite'
    cohort=json.loads((suite.parent/'cohort.json').read_text());records=collection(suite)
    assert len(records)==len(a.epochs)*768
    assert {r['epoch'] for r in records}==set(a.epochs)
    out=suite.parent/f'semantic_{a.encoder}';out.mkdir(exist_ok=True)
    if (out/'DONE').exists():return
    if a.encoder=='tmr':
        import evaluate_g1_tmr_comparison as base
        base.validate_adapter();text=text_cache('tmr',cohort,base,out)
        encoder=base.TMRG1Evaluator.from_pretrained(base.OUT/'evaluator',device='cuda:0',batch_size=32,local_files_only=True)
        windows=[(2,8),(12,18),(24,30)]
        def encode(motions):return encoder.encode_motions([base.convert(m) for m in motions])
    else:
        import evaluate_g1_omg as base
        text=text_cache('omg',cohort,base,out)
        ck=base.load_checkpoint();cfg=ck['config'];kin=base.G1Kinematics().to(base.DEVICE);base.validate(kin)
        key=cfg['motion_key'];kwargs={k:cfg[k] for k in ['movement_dim','hidden_dim','movement_mode','temporal_kind','num_layers','num_heads','mlp_ratio','dropout','max_len'] if k in cfg}
        kwargs.update(input_dim=(kin.num_bodies-(key=='body_link_pos_local'))*3,output_dim=cfg.get('embedding_dim',512))
        encoder=base.MotionEncoder(**kwargs).to(base.DEVICE).eval();encoder.load_state_dict(ck['motion_encoder'],strict=True)
        windows=[(4,6),(14,16),(26,28)]
        def encode(motions):
            q=torch.from_numpy(np.stack([base.native_to_qpos(m)[:60] for m in motions])).to(base.DEVICE)
            body=base.canonical_body_positions_from_qpos(q,kin)
            if key=='body_link_pos_local':body=body[:,:,1:]
            return encoder(body,valid_mask=torch.ones(body.shape[:2],device=base.DEVICE,dtype=torch.bool)).cpu().numpy()
    meta=[];values=[]
    for start in range(0,len(records),16):
        motions=[]
        for row in records[start:start+16]:
            native=np.load(row['path'])['native20']
            for w,(lo,hi) in enumerate(windows):
                motions.append(native[round(lo*20):round(hi*20)+1]);meta.append(dict(id=row['id'],epoch=row['epoch'],seed=row['seed'],mode=row['mode'],window=w,fell=row['fell']))
        pred=encode(motions);assert np.isfinite(pred).all();values.append(pred)
        if start%256==0:print(a.encoder,start,len(records),flush=True)
    embeddings=np.concatenate(values);np.save(out/'motion.npy',embeddings);(out/'rows.json').write_text(json.dumps(meta))
    lookup={(r['epoch'],r['seed'],r['mode'],r['window'],r['id']):i for i,r in enumerate(meta)}
    labels=[' '.join(r['text'].lower().split()) for r in cohort];scored=[]
    for epoch in a.epochs:
        for seed in [1,2,3]:
            for mode in ['open_clean','open_push','closed_clean','closed_push']:
                for window in range(3):
                    idx=[lookup[epoch,seed,mode,window,r['id']] for r in cohort]
                    metrics=retrieval(embeddings[idx],text,labels,a.encoder)
                    for i,j in enumerate(idx):scored.append(dict(**meta[j],**{k:float(v[i]) for k,v in metrics.items()}))
    report=dict(encoder=a.encoder,windows_seconds=windows,query_direction='text_to_motion' if a.encoder=='tmr' else 'motion_to_text',candidate_count=32,shuffles=5,
        protocol='actual executed trajectories including fallen robots; same64 prompts and fixed windows; same-caption positives; no survival filtering',records=scored)
    (out/'scores.json').write_text(json.dumps(report,allow_nan=False));(out/'DONE').write_text('complete\n')

if __name__=='__main__':main()
