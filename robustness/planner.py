"""FD2's native streaming sampler with observed completed-prefix replacement."""
import torch
from g1_fd2.model import G1FD2
from g1_fd2.vae import load_vae,encode_motion
from .protocol import native_to_rot69
from .runtime import ROOT,VAE_SHA
import numpy as np

class Planner:
    def __init__(self,checkpoint):
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
        cfg=ck['identity']['config'];assert ck['identity']['vae_sha256']==VAE_SHA
        self.model=G1FD2(cfg['clip'],'cuda',cfg['hidden_dim'],cfg['layers'],cfg['windows'],False).cuda().eval()
        self.model.model.load_state_dict(ck['ema'],strict=True)
        self.vae,_=load_vae(cfg['vae'],'cuda')
        self.epoch=ck['epoch'];self.config=cfg
        self.history_updates=[]

    @torch.inference_mode()
    def encode(self,native):
        features=np.stack([native_to_rot69(x) for x in native])
        return encode_motion(self.vae,torch.from_numpy(features).cuda())

    @torch.inference_mode()
    def start(self,texts,initial_native,seed,groups=4,tokens=161):
        self.texts=texts;self.k=0;self.groups=groups
        self.model.init_generated(tokens+8,len(texts),{'content_len':40})
        # Independent trial RNG, exactly shared across all four conditions.
        b=len(texts)//groups
        for i in range(b):
            rng=torch.Generator(device='cuda');rng.manual_seed(seed+i)
            noise=torch.randn(self.model.generated[i].shape,generator=rng,device='cuda')
            for j in range(groups):self.model.generated[i+j*b].copy_(noise)
        self.initial_noise=[x.clone() for x in self.model.generated]
        self.known=self.encode(initial_native[:,None])
        self.initial=self.known.clone()
        original=self.model.time_scheduler.prepare
        def prepare(x,device,valid_len,current_step):
            h=self.known.shape[1]
            levels=(current_step/self.model.time_scheduler.steps-torch.arange(h,device=device)/5).clamp(0,1)
            z=self.model.preprocess([v for v in (self.known-self.model.mean)/self.model.std])
            # Only startup token0 is imposed in noisy windows; feedback tokens
            # are strictly before next output and already at schedule level1.
            for i in range(len(x)):
                a=levels[None,:,None,None]
                x[i][:,:h]=a*z[i]+(1-a)*self.initial_noise[i][:,:h]
            return original(x,device,valid_len,current_step)
        self.model.time_scheduler.prepare=prepare
        self.history_updates=[]

    @torch.inference_mode()
    def next(self):
        while True:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                output=self.model.stream_generate_step({'text':self.texts})['generated']
            if len(output[0]):
                z=torch.stack(output).float()
                assert z.shape[1]==1
                if self.k==0:z=self.initial.clone()
                self.k+=1
                return z[:,0]

    @torch.inference_mode()
    def feedback(self,actual_native,command_latents,closed_mask):
        # There are k committed commands. Encode samples through physical time
        # .2k, but retain only tokens0..k-1, so the target token remains free.
        observed=self.encode(actual_native)[:,:self.k]
        assert observed.shape==command_latents.shape
        known=command_latents.clone();known[closed_mask]=observed[closed_mask]
        known[:,0]=self.initial[:,0]  # identical startup; no retroactive reset
        diff=(known-command_latents).square().mean((1,2)).sqrt()
        self.history_updates.append(diff.cpu().tolist())
        self.known=known
