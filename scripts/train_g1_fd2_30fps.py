"""Train the 30 FPS G1 latent model with the native FD2 text and flow schedule."""
import argparse
import copy
import json
import os
import random
import sys
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils.rnn import pad_sequence

FLOW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FLOW))
from models.diffusion_forcing_wan import DiffForcingWanModel, T5TextCrossModule
from models.tools.t5 import umt5_xxl
from models.tools.tokenizers import HuggingfaceTokenizer


class FrozenUMT5:
    def __init__(self, root, device):
        self.model = umt5_xxl(encoder_only=True, dtype=torch.bfloat16, device='meta')
        path = root/'models_t5_umt5-xxl-enc-bf16.pth'
        weights = torch.load(path, map_location='cpu', weights_only=True)
        self.model.load_state_dict(weights, assign=True)
        self.model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        self.tokenizer = HuggingfaceTokenizer(name=str(root/'google/umt5-xxl'), seq_len=512, clean='whitespace')

    @torch.no_grad()
    def __call__(self, texts, device):
        encoded = []
        for start in range(0,len(texts),8):
            ids, mask = self.tokenizer(texts[start:start+8], return_mask=True, add_special_tokens=True)
            lengths = mask.sum(1).tolist()
            end = max(lengths)
            context = self.model(ids[:,:end].to(device), mask[:,:end].to(device))
            encoded.extend(x[:n].contiguous() for x,n in zip(context,lengths))
        return encoded


class NativeText(T5TextCrossModule):
    def __init__(self, root, device):
        torch.nn.Module.__init__(self)
        self.len, self.dim = 512,4096
        self.cross_attn_norm, self.cross_rope = True,False
        self.drop_out = .1
        self.input_keys = dict(text='text',text_end='text_end')
        self.cache_encoded = True
        self.text_cache = {}
        self.text_encoder = FrozenUMT5(root,device)


class Motions:
    def __init__(self, root):
        self.rows = json.loads((root/'rows.json').read_text())
        self.latents = np.load(root/'latents.npy',mmap_mode='r')
        self.ids = {s:np.array([i for i,r in enumerate(self.rows) if r['split']==s and any(r['text'])])
                    for s in ('train','val','test')}

    def batch(self, ids):
        rows=[self.rows[i] for i in ids]
        latents=[torch.from_numpy(self.latents[r['offset']:r['offset']+r['length']].copy()) for r in rows]
        return dict(feature=pad_sequence(latents,batch_first=True).cuda(),
                    feature_length=torch.tensor([len(z) for z in latents],device='cuda'),
                    text=[r['text'] for r in rows],text_end=[r['text_end'] for r in rows])


def rng_state():
    return torch.get_rng_state(),torch.cuda.get_rng_state(),random.getstate(),np.random.get_state()


def restore(state):
    torch.set_rng_state(state[0]);torch.cuda.set_rng_state(state[1])
    random.setstate(state[2]);np.random.set_state(state[3])


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)


def write_json(path, value):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)


@torch.inference_mode()
def validate(model, data, rank, world):
    state=rng_state()
    result={}
    try:
        for split in ('train','val'):
            ids=np.random.default_rng(3407).choice(data.ids[split],256,replace=False)
            agg=torch.zeros(8,dtype=torch.float64,device='cuda')
            for i in ids[rank::world]:
                seed_all(int(i)+11000)
                batch=data.batch([i])
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out=model(dict(batch,condition_training=False,return_loss_bins=True))
                agg[0]+=out['mse'];agg[1]+=1
                agg[2:5]+=out['bin_se'];agg[5:]+=out['bin_count']
            dist.all_reduce(agg)
            result[split+'/velocity_mse']=float(agg[0]/agg[1])
            for j,key in enumerate(('high','mid','low')):
                result[f'{split}/{key}_noise_mse']=float(agg[2+j]/agg[5+j].clamp(min=1))
        result['gap/val_minus_train']=result['val/velocity_mse']-result['train/velocity_mse']
        result['gap/val_train_ratio']=result['val/velocity_mse']/result['train/velocity_mse']
    finally:
        restore(state)
    return result


def train(root, micro, smoke=False, fixed_steps=None):
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl',timeout=timedelta(hours=2))
    world=dist.get_world_size()
    assert world==4 and micro in (16,32)
    seed_all(3407)
    cache=root/'cache/g1'
    cfg=json.loads((root/'configs/train.json').read_text())
    ready=json.loads((cache/'ready.json').read_text())
    assert ready['vae_sha256']==cfg['vae_sha256']
    if fixed_steps:
        cfg['fixed_steps']=fixed_steps
    data=Motions(cache)
    encoder=Path((root/'configs/encoder_path.txt').read_text().strip())
    text=NativeText(encoder,torch.device('cuda',rank))
    model=DiffForcingWanModel(input_dim=32,mean_path=cache/'mean.npy',std_path=cache/'std.npy',
        attn_type='partial',prediction_type='vel',text_module=text,
        schedule_config=dict(chunk_size=8,steps=32,random_epsilon=.05,noise_type='linear',sigma_type='zero',train_n_windows=8),
        cfg_config=dict(text_scale=2.,null_scale=-1.)).cuda()
    assert model.loss_matrix is None
    model.model.gradient_checkpointing=True
    ddp=DistributedDataParallel(model,device_ids=[rank],broadcast_buffers=False)
    ema=copy.deepcopy(model.model).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0002,betas=(.9,.99),weight_decay=0.)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=300000,eta_min=1e-6)
    seed_all(3407+rank)
    latest=root/'checkpoints/latest.pt'
    step=0;best=-1.;peaks=[-1.,-1.];stale=0;last_train=None
    if latest.exists() and not smoke:
        ck=torch.load(latest,map_location='cpu',weights_only=False)
        assert ck['config']==cfg
        model.model.load_state_dict(ck['network']);ema.load_state_dict(ck['ema'])
        optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler'])
        step,best,peaks,stale,last_train=ck['progress']
        restore(ck['rng'][rank]);del ck
    run=None
    if rank==0 and not smoke:
        import wandb
        receipt=json.loads((root/'configs/wandb.json').read_text()) if (root/'configs/wandb.json').exists() else {}
        run=wandb.init(entity=os.getenv('WANDB_ENTITY'),project='flood-g1-fd2',id=receipt.get('id'),resume='must' if receipt else None,mode=os.getenv('WANDB_MODE','offline'),dir=str(root/'logs'),config=cfg)
        run.config.update(dict(microbatch=micro,accumulation=128//(micro*world)),allow_val_change=True)

    def checkpoint(tag=None):
        states=[None]*world
        dist.all_gather_object(states,rng_state())
        if rank==0:
            payload=dict(network=model.model.state_dict(),ema=ema.state_dict(),config=cfg,
                         progress=(step,best,peaks,stale,last_train),rng=states,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict())
            tmp=latest.with_suffix('.tmp')
            torch.save(payload,tmp);tmp.replace(latest)
            if tag:
                dest=latest.with_name(tag+'.pt')
                if not dest.exists():os.link(latest,dest)
                if score>=best:
                    pointer=latest.with_name('best.tmp')
                    pointer.unlink(missing_ok=True);os.link(latest,pointer);pointer.replace(latest.with_name('best.pt'))
    epoch=-1
    steps_per_epoch=len(data.ids['train'])//128
    while step<(fixed_steps or 300000):
        ep,position=divmod(step,steps_per_epoch)
        if ep!=epoch:
            order=np.random.default_rng(3407+ep).permutation(data.ids['train'])
            epoch=ep
        ids=order[position*128:(position+1)*128].reshape(world,-1)[rank]
        if smoke:
            ids=[i for i in data.ids['train'] if data.rows[i]['frames']==294][:32]
        lr=optimizer.param_groups[0]['lr']
        optimizer.zero_grad(set_to_none=True)
        start=time.monotonic()
        total=torch.zeros((),device='cuda')
        for offset in range(0,32,micro):
            with ddp.no_sync() if offset+micro<32 else nullcontext():
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    terms=ddp(data.batch(ids[offset:offset+micro]))
                    loss=terms['total']*(micro/32)
                if not torch.isfinite(loss) or not torch.equal(terms['total'],terms['mse']):
                    raise FloatingPointError('invalid velocity objective')
                loss.backward()
                total+=loss.detach()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()),list(model.model.parameters()),.01)
        step+=1
        log={}
        if step==1 or step%25==0 or smoke:
            dist.all_reduce(total)
            memory=[None]*world
            dist.all_gather_object(memory,torch.cuda.max_memory_allocated()/2**30)
            log=dict(global_step=step,velocity_mse=float(total/world),lr=lr,grad_norm=float(grad),
                     samples_per_second=128/(time.monotonic()-start),microbatch=micro,
                     **{f'gpu/{4+i}_peak_GiB':v for i,v in enumerate(memory)})
            if rank==0:
                print(json.dumps(log),flush=True)
                write_json(root/'reports'/('smoke.json' if smoke else 'live.json'),log)
        if smoke:
            break
        assess=not fixed_steps and (step in (5000,10000) or step%25000==0)
        if step%1000==0 or assess or step==fixed_steps:
            network=model.model
            model.model=ema
            try:
                probe=validate(model,data,rank,world)
                log.update(probe)
                if assess:
                    from evaluate_g1_fd2_30fps import generation_validation
                    outcome=[None]
                    if rank==0:
                        rng=rng_state()
                        try:outcome[0]=generation_validation(root,model,data,step)
                        finally:restore(rng)
                    dist.broadcast_object_list(outcome,src=0)
                    metrics=outcome[0];log.update(metrics)
                    pair=[metrics['single/R@3'],metrics['stream/R@3']]
                    score=sum(pair)/2
                    improved=any(a>b for a,b in zip(pair,peaks))
                    train_loss=probe['train/velocity_mse']
                    stale=stale+1 if step>=50000 and not improved and last_train is not None and train_loss<last_train else 0
                    best=max(best,score);peaks=list(map(max,zip(peaks,pair)));last_train=train_loss
            finally:model.model=network
            checkpoint(f'step_{step:07d}' if assess else None)
        if rank==0 and log:
            if step==1 and not fixed_steps:
                baseline=json.loads((root/'reports/val/baseline/summary.json').read_text())
                log.update({'baseline/'+k:v for k,v in baseline.items()})
            if assess:
                for kind in ('single','stream'):
                    log['video/'+kind]=wandb.Video(str(root/'videos'/f'val_{step}_{kind}.mp4'),format='mp4')
            run.log(log,step=step)
            with (root/'logs/metrics.jsonl').open('a') as stream:stream.write(json.dumps({k:v for k,v in log.items() if not k.startswith('video/')})+'\n')
        if stale>=2:break
    if fixed_steps and not smoke:
        if rank==0:
            run.finish()
        dist.barrier()
    elif not smoke:
        if rank==0:
            from evaluate_g1_fd2_30fps import generation_validation
            selected=torch.load(latest.with_name('best.pt'),map_location='cpu',weights_only=False)
            model.model.load_state_dict(selected['ema'])
            best_step=selected['progress'][0]
            del selected
            model.eval()
            final=generation_validation(root,model,data,best_step,split='test')
            previous=generation_validation(root,None,data,0,split='test')
            run.summary.update({'test/selected_step':best_step,**{'test/'+k:v for k,v in final.items()},
                                **{'test_baseline/'+k:v for k,v in previous.items()}})
            run.finish()
        dist.barrier()
    dist.destroy_process_group()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--micro',type=int,default=32)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--fixed-steps',type=int,choices=[125000,200000],
                        help='Save latest EMA without external retrieval evaluation or best selection')
    args=parser.parse_args()
    train(args.root,args.micro,args.smoke,args.fixed_steps)
