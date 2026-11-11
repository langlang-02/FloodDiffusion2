"""Use the released OMG evaluator on matched external G1 motion crops (GPU0)."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='0'
import sys,json,argparse,hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parents[1]
REPO=Path('/Project/OMG');ASSETS=Path('/data/langlang/cache/omg')
OLD=ROOT/'outputs/tmr_fd1_fd2_20261110';NEW=ROOT/'outputs/tmr_fd2_223_20261110';OUT=ROOT/'outputs/omg_three_ckpt_20261110'
sys.path[:0]=[str(ASSETS/'deps'),str(REPO/'src'),str(ROOT.parent/'momask-codes/dataset/bones-seed_prepare')]
from g1_io import rotation_6d_to_matrix,G1_FEATURE_COLUMNS
from omg.robots.g1.kinematics import G1Kinematics
from omg.benchmarks.evaluator.representation import canonical_body_positions_from_qpos
from omg.benchmarks.evaluator.motion_encoder import MotionEncoder
from omg.benchmarks.evaluator.text_encoder import TextEncoder
from omg.benchmarks.metrics.distribution import motion_fid,motion_kid,diversity
from omg.benchmarks.metrics.text import r_precision,matching_score

torch.set_num_threads(2)
DEVICE=torch.device('cuda:0')

def native_to_qpos(native):
    native=np.asarray(native);assert native.ndim==2 and native.shape[1]==38 and np.isfinite(native).all()
    times=np.arange(len(native))/20
    dst=np.arange(round(times[-1]*30)+1)/30;dst[-1]=min(dst[-1],times[-1])
    q=np.empty((len(dst),36),dtype=np.float32)
    q[:,:3]=np.stack([np.interp(dst,times,native[:,i]) for i in range(3)],axis=-1)
    q[:,3:7]=Slerp(times,Rotation.from_matrix(rotation_6d_to_matrix(native[:,3:9])))(dst).as_quat()[:,[3,0,1,2]]
    q[:,7:]=np.stack([np.interp(dst,times,native[:,i]) for i in range(9,38)],axis=-1)
    return q

def validate(kin):
    names=[n.removesuffix('_dof') for n in G1_FEATURE_COLUMNS[6:]]
    assert names==list(kin.joint_order),(names,kin.joint_order)
    native=np.zeros((41,38));native[:,0]=np.arange(41)/20;native[:,2]=.75;native[:,3:9]=[1,0,0,0,1,0]
    q=native_to_qpos(native);np.testing.assert_allclose(q[-1,:3],[2,0,.75],atol=1e-6)
    base=canonical_body_positions_from_qpos(torch.from_numpy(q)[None].to(DEVICE),kin)
    r=Rotation.from_euler('z',73,degrees=True).as_matrix();m=native.copy();m[:,:3]=native[:,:3]@r.T+[7,-4,2];m[:,3:9]=np.concatenate((r[:,0],r[:,1]))
    moved=canonical_body_positions_from_qpos(torch.from_numpy(native_to_qpos(m))[None].to(DEVICE),kin)
    torch.testing.assert_close(base,moved,atol=3e-6,rtol=3e-6)
    return {'joint_order':'all29names matched','checks':['20to30FPS 2m displacement','rigidXYZ/yaw invariance','upstream FK and canonicalization']}

def cohort():
    rows=[]
    for ex in json.loads((OLD/'cohort.json').read_text()):
        for s in ex['segments']:
            frames=round((s['stop']-s['start']-1)*1.5)+1
            if frames>=60:rows.append({'id':ex['row']['id'],'text':s['text'],'segment_start':s['start'],'segment_stop':s['stop'],'resampled_crop_start':(frames-60)//2})
    (OUT/'cohort.json').write_text(json.dumps(rows,indent=2));return rows

def load_checkpoint():
    path=ASSETS/'evaluator/step_007000.pt'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest=='5aeafa28a7391f2ad38d8db67c1be350adda47a7d02fa9fe9efb5fb1fe2f0ce2'
    ck=torch.load(path,map_location='cpu',weights_only=False)
    return ck

def motion_embeddings(ck,rows,kin):
    cfg=ck['config'];key=cfg['motion_key'];assert key in ['body_pos_local','body_link_pos_local']
    kwargs={k:cfg[k] for k in ['movement_dim','hidden_dim','movement_mode','temporal_kind','num_layers','num_heads','mlp_ratio','dropout','max_len'] if k in cfg}
    kwargs.update(input_dim=(kin.num_bodies-(key=='body_link_pos_local'))*3,output_dim=cfg.get('embedding_dim',512))
    enc=MotionEncoder(**kwargs).to(DEVICE).eval();enc.load_state_dict(ck['motion_encoder'],strict=True)
    roots={'gt':OLD/'gt','fd1_500':OLD/'fd1','fd2_378':OLD/'fd2','fd2_223':NEW/'fd2'}
    for kind,root in roots.items():
        dest=OUT/f'{kind}_embeddings.npy'
        if dest.exists():continue
        qs=[]
        for row in rows:
            n=np.load(root/(row['id']+'.npy'));q=native_to_qpos(n[row['segment_start']:row['segment_stop']]);start=row['resampled_crop_start'];qs.append(q[start:start+60])
        q=torch.from_numpy(np.stack(qs));assert q.shape==(len(rows),60,36)
        chunks=[]
        with torch.inference_mode():
            for start in range(0,len(q),64):
                body=canonical_body_positions_from_qpos(q[start:start+64].to(DEVICE),kin)
                if key=='body_link_pos_local':body=body[:,:,1:]
                chunks.append(enc(body,valid_mask=torch.ones(body.shape[:2],device=DEVICE,dtype=torch.bool)).cpu().numpy())
        emb=np.concatenate(chunks);assert np.isfinite(emb).all();np.testing.assert_allclose(np.linalg.norm(emb,axis=1),1,atol=2e-5)
        np.save(dest,emb);print('Encoded motion',kind,emb.shape,flush=True)

def text_embeddings(ck,rows):
    dest=OUT/'text_embeddings.npy'
    if dest.exists():return
    cfg=ck['config'];enc=TextEncoder(output_dim=cfg.get('embedding_dim',512),model_name=str(ASSETS/'t5-3b-encoder'),max_length=cfg.get('text_max_length',100)).to(DEVICE).eval()
    enc.proj.load_state_dict(ck['text_proj_state_dict'],strict=True)
    captions=[r['text'] for r in rows];unique=list(dict.fromkeys(captions));chunks=[]
    with torch.inference_mode():
        for start in range(0,len(unique),16):
            chunks.append(enc(unique[start:start+16],device=DEVICE).cpu().numpy());print('Encoded text',min(start+16,len(unique)),len(unique),flush=True)
    unique_emb=np.concatenate(chunks);lookup={s:i for i,s in enumerate(unique)};emb=unique_emb[[lookup[s] for s in captions]]
    assert emb.shape==(len(rows),cfg.get('embedding_dim',512)) and np.isfinite(emb).all()
    np.testing.assert_allclose(np.linalg.norm(emb,axis=1),1,atol=2e-5)
    np.save(dest,emb)

def metrics(m,t,gt,groups):
    # OMG retrieval direction: motion query -> text candidates; fixed32 groups.
    precision=[];multi=[];n=len(m)//32*32
    for repeat in range(5):
        order=np.random.default_rng(20261110+repeat).permutation(len(m))[:n];p=[];mp=[]
        for start in range(0,n,32):
            idx=order[start:start+32];p.append(r_precision(m[idx],t[idx]))
            distances=((m[idx,None,:].astype(float)-t[None,idx,:])**2).sum(-1);ranks=np.argsort(distances,axis=1)[:,:3]
            positive=groups[idx,None]==groups[None,idx];hits=np.take_along_axis(positive,ranks,axis=1);mp.append(np.maximum.accumulate(hits,axis=1).mean(0))
        precision.append(np.mean(p,0));multi.append(np.mean(mp,0))
    return {'fid':motion_fid(gt,m),'kid':motion_kid(gt,m),'r_precision':np.mean(precision,0).tolist(),'r_precision_group_shuffle_std':np.std(precision,0).tolist(),'same_caption_multi_positive_r':np.mean(multi,0).tolist(),'matching_score':matching_score(m,t),'diversity':diversity(m),'retrieval_samples_per_shuffle':n}

def score(rows):
    t=np.load(OUT/'text_embeddings.npy');gt=np.load(OUT/'gt_embeddings.npy');groups=np.array([' '.join(r['text'].lower().split()) for r in rows])
    real=metrics(gt,t,gt,groups);shuffled=metrics(gt[np.random.default_rng(971).permutation(len(gt))],t,gt,groups)
    (OUT/'calibration.json').write_text(json.dumps({'real':real,'shuffled':shuffled},indent=2))
    assert real['r_precision'][0]>shuffled['r_precision'][0]+.05,'GT calibration failed'
    result={'protocol':{'segments':len(rows),'frames':60,'fps':30,'crop':'center of each eligible caption segment','retrieval_direction':'motion to text','candidate_count':32,'group_shuffles':5,'generation_seed_schemes':1,'cohort':'external BONES-SEED validation; NOT official OMG benchmark','ground_truth_prefix_injection':False,'evaluator_training_overlap':'not established'},'gt':real}
    for kind in ['fd1_500','fd2_223','fd2_378']:result[kind]=metrics(np.load(OUT/f'{kind}_embeddings.npy'),t,gt,groups)
    (OUT/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['motion','text','score'],required=True);args=p.parse_args();OUT.mkdir(exist_ok=True)
    rows=cohort()
    if args.phase=='score':score(rows)
    else:
        ck=load_checkpoint()
        (OUT/'evaluator_config.json').write_text(json.dumps(ck['config'],indent=2))
        if args.phase=='motion':
            kin=G1Kinematics().to(DEVICE);(OUT/'adapter_verification.json').write_text(json.dumps(validate(kin),indent=2));motion_embeddings(ck,rows,kin)
        else:text_embeddings(ck,rows)
