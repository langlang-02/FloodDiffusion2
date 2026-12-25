"""Matched two-second TMR probes and online text switches at equal physical times."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

PROJECT=Path('/data/langlang/Project')
REPO=PROJECT/'FloodDiffusion2'
sys.path[:0]=[str(PROJECT/'FloodDiffusion2-flowfk'),str(REPO/'scripts'),str(PROJECT/'G1LatentTMR')]
from train_g1_fd2_30fps import Motions, seed_all, write_json
import score_fivegen_latent_20261125 as scoring
from g1_fd2.vae import decode_motion,encode_motion,load_vae as load_evaluator_vae
from g1_fd2.geometry import FivePointFK,root_rotation
from g1_latent_tmr.inference import Extractor
from rot68all_bridge_20261208 import decode_native,load_vae as load_old_rot68
from g1_fd2.model import G1FD2
from prepare_g1_fd2_30fps import G1CausalVAE,PACK,VAE

OLD=Path('/data/langlang/experiments/FloodDiffusion2/2026-12-08/000729-rot68all-segment-t2m-300ep-843b9a/checkpoints/model/best_flow.pt')
TMR_VAE=PROJECT/'FloodDiffusion/outputs/g1_rot69_root_temporal_500ep_bs2048_mpjpe/best.pt'


def cohort(data,split,kind,count=256):
    result=[];seen=set()
    for i in np.random.default_rng(9087).permutation(data.ids[split]):
        row=data.rows[i];prev='';prev_len=0;start=0
        for text,end in zip(row['text'],row['text_end']):
            enough=min(end*4,row['frames'])-start*4>=60
            if text and enough and text not in seen and (kind=='single' or (prev and prev!=text and prev_len>=15)):
                result.append(dict(index=int(i),id=row['id'],text=text,previous=prev,start=start))
                seen.add(text);break
            prev=text;prev_len=end-start;start=end
        if len(result)==count:return result
    raise ValueError(f'Insufficient unique prompts for {kind}: {len(result)}')


def values_at(native,src_fps,dst_fps,count):
    n=native.cpu().numpy()
    t=np.arange(len(n))/src_fps;dst=np.arange(count)/dst_fps
    if dst[-1]>t[-1]+1e-8:raise ValueError('Insufficient motion duration')
    matrix=Slerp(t,Rotation.from_matrix(scoring.rotation_6d_to_matrix(n[:,3:9])))(dst).as_matrix()
    lin=lambda cols:np.stack([np.interp(dst,t,n[:,i]) for i in cols],axis=-1)
    return np.concatenate([lin(range(3)),matrix[:,:,0],matrix[:,:,1],lin(range(9,38))],axis=-1).astype('float32')


def embedding(natives,fps,vae,tmr):
    values=[]
    for motion in natives:
        n=values_at(motion,fps,20,40)
        bank,anchor=scoring.model_features_to_feature_bank(n)
        values.append(np.concatenate((bank[:,scoring.INDICES],anchor[:,3:4]),1))
    z=encode_motion(vae,torch.as_tensor(np.stack(values),device='cuda',dtype=torch.float32))
    return tmr.encode_latents(list(z)).cpu().numpy()


def decode(vae,z):
    features=decode_motion(vae,z.float())
    return decode_native(features,features.new_zeros(len(features),3))


def render(path,poses,fps,label):
    import cv2
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    out=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(540,360))
    if not out.isOpened():raise RuntimeError('Could not open video writer')
    for points in poses:
        im=np.full((360,540,3),243,np.uint8)
        for shift,axis in [(128,0),(395,1)]:
            xy=np.stack([shift+100*points[:,axis],310-150*points[:,2]],-1).astype(int)
            for p in xy[1:]:cv2.line(im,tuple(xy[0]),tuple(p),(75,100,130),2)
            for p in xy:cv2.circle(im,tuple(p),5,(36,90,182),-1)
        cv2.putText(im,label[:72],(10,20),cv2.FONT_HERSHEY_SIMPLEX,.38,(20,20,20),1)
        out.write(im)
    out.release()


@torch.inference_mode()
def generated(model,rows,kind,tokens):
    texts=[r['text'] for r in rows];n=len(rows)
    if kind=='single':
        length=tokens+1
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return torch.stack(model.generate(dict(feature_length=torch.full((n,),length,device='cuda'),text=[[t] for t in texts],text_end=[[length] for _ in texts]))['generated'])
    schedule=model.schedule_config.copy();scheduler=model.time_scheduler
    try:
        width=schedule['chunk_size'];length=tokens*2+1
        model.init_generated(length+width,batch_size=n)
        parts=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for j in range(length+width-1):
                labels=[r['previous'] for r in rows] if j<tokens else texts
                parts.append(torch.stack(model.stream_generate_step(dict(text=labels))['generated']))
        z=torch.cat(parts,1)
        assert z.shape[1]==length
        return z
    finally:
        model.schedule_config=schedule;model.time_scheduler=scheduler


@torch.inference_mode()
def generation_validation(root,model,data,step,split='val'):
    base=step==0
    report=root/'reports'/split/('baseline' if base else f'step_{step:07d}')
    report.mkdir(parents=True,exist_ok=True)
    ck=torch.load(VAE,map_location='cpu',weights_only=False)
    vae=G1CausalVAE(np.load(PACK/'mean.npy'),np.load(PACK/'std.npy'),**ck['identity']['model_params'])
    vae.load_state_dict(ck['model']);vae.cuda().eval();del ck
    evaluator,_=load_evaluator_vae(TMR_VAE,'cuda')
    tmr=Extractor(scoring.OUT/'tmr_latest.pt')
    packed=json.loads((PACK/'rows.json').read_text());native=np.load(PACK/'native.npy',mmap_mode='r')
    native_root=Path(json.loads((PACK/'manifest.json').read_text())['native_root'])
    fk=FivePointFK(native_root/'kinematic.xml').float().cuda()
    result={}
    if base:
        ck=torch.load(OLD,map_location='cpu',weights_only=False)
        cfg=ck['identity']['parent_config']
        model=G1FD2(cfg['clip'],'cuda',cfg['hidden_dim'],cfg['layers'],8,False).cuda().eval()
        model.model.load_state_dict(ck['ema']);del ck
        decoder,_=load_old_rot68(cfg['vae'],'cuda')
    else:decoder=vae
    for kind in ('single','stream'):
        rows=cohort(data,split,kind)
        write_json(report/(kind+'_cohort.json'),rows)
        vectors={k:[] for k in ('gen','gt','recon','text')}
        geom=[];fps=20 if base else 30; tokens=fps//2
        for k in range(0,len(rows),16):
            group=rows[k:k+16];seed_all(78431+k)
            z=generated(model,group,kind,tokens)
            full=decode(decoder,z)
            off=0 if kind=='single' else fps*2
            pred=full[:,off:off+fps*2]
            ref=[];recon=[]
            for r in group:
                row=packed[r['index']];assert row['id']==r['id']
                s=r['start']*4
                ref.append(torch.from_numpy(native[row['offset']+s:row['offset']+s+60].copy()).cuda())
                if base:
                    v=data.batch([r['index']])['feature']
                    recon.append(decode(vae,v)[0,s:s+60])
            vectors['gt'].append(embedding(ref,30,evaluator,tmr))
            if base:vectors['recon'].append(embedding(recon,30,evaluator,tmr))
            vectors['gen'].append(embedding(pred,fps,evaluator,tmr))
            vectors['text'].append(tmr.encode_texts([r['text'] for r in group]).cpu().numpy())
            points=fk(full[...,9:],full[...,:3],root_rotation(full))
            foot=points[:,:,3:];contact=(foot[:,1:,:,2]<.08)&(foot[:,:-1,:,2]<.08)
            speed=foot.diff(dim=1)[...,:2].norm(dim=-1)*fps
            root_speed=full[...,:3].diff(dim=1).norm(dim=-1)*fps
            geom.append([float(speed[contact].sum()),int(contact.sum()),float(root_speed.mean())])
            if k==0:
                render(root/'videos'/f'{split}_{step}_{kind}.mp4',points[0].cpu().numpy(),fps,group[0]['text'])
        g,t,m=[np.concatenate(vectors[key]) for key in ('gt','text','gen')]
        scoring.rows=rows
        result.update({f'{kind}/{key}':v for key,v in scoring.metrics(m,t,g).items()})
        if base:
            for name,v in [('gt',g),('vae',np.concatenate(vectors['recon']))]:
                result.update({f'{name}/{kind}/{key}':val for key,val in scoring.metrics(v,t,g).items()})
        sums=np.array(geom)
        result[kind+'/low_foot_xy_m_s']=float(sums[:,0].sum()/max(1,sums[:,1].sum()))
        result[kind+'/pelvis_speed_m_s']=float(sums[:,2].mean())
    write_json(report/'summary.json',result)
    return result


if __name__=='__main__':
    root=Path(sys.argv[1])
    generation_validation(root,None,Motions(root/'cache/g1'),0)
