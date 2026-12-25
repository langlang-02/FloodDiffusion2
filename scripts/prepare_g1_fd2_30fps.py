"""Cache frozen 30 Hz posterior means and align timestamped source labels."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

FD1 = Path(os.getenv('G1_REPO', Path(__file__).resolve().parents[2]/'FloodDiffusion'))
sys.path.insert(0, str(FD1))
from g1.capacity_sweep.model import G1CausalVAE
from g1.fps30.data import Data30

PACK = Path(os.environ.get('G1_PACK', 'packed'))
VAE = Path(os.environ.get('G1_VAE', 'vae/best.pt'))
EXPECTED = os.environ.get('G1_VAE_SHA256')

def prepare(out):
    import torch.distributed as dist
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    world = dist.get_world_size()
    out.mkdir(exist_ok=True, parents=True)
    if (out/'ready.json').exists():
        raise RuntimeError('Choose a fresh cache directory')
    with VAE.open('rb') as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
        if EXPECTED and digest != EXPECTED:
            raise ValueError('VAE digest mismatch')
    data = Data30(PACK)
    ck = torch.load(VAE, map_location='cpu', weights_only=False)
    model = G1CausalVAE(data.mean, data.std, **ck['identity']['model_params'])
    model.load_state_dict(ck['model'])
    model.cuda().eval().requires_grad_(False)
    del ck
    widths = np.array([1+(r['frames']+2)//4 for r in data.rows])
    offsets = np.r_[0,widths.cumsum()]
    if rank == 0:
        np.lib.format.open_memmap(out/'latents.npy',mode='w+',dtype='float32',shape=(int(offsets[-1]),32)).flush()
        native = json.loads((Path(data.manifest['native_root'])/'manifest.json').read_text())
        temporal = Path(native['source_root'])/'metadata/seed_metadata_v002_temporal_labels.jsonl'
        assert hashlib.sha256(temporal.read_bytes()).hexdigest() == native['temporal_sha256']
        events = {}
        with temporal.open() as stream:
            for line in stream:
                row = json.loads(line)
                events[row['filename']] = row['events']
        rows = []
        for i,row in enumerate(data.rows):
            times = (row['start_frame']+np.minimum(np.arange(widths[i])*4,row['frames']-1))/30
            labels = ['']*len(times)
            for event in events[Path(row['source']).stem]:
                for j in np.flatnonzero((times>=event['start_time'])&(times<event['end_time'])):
                    if labels[j]:
                        raise ValueError(f"Overlapping events in {row['id']}")
                    labels[j] = event['description'].strip()
            texts, ends = [], []
            for j,label in enumerate(labels):
                if not texts or texts[-1]!=label:
                    texts.append(label)
                    ends.append(j+1)
                else:
                    ends[-1]=j+1
            rows.append(dict(id=row['id'], split=row['split'], offset=int(offsets[i]), length=len(times),
                             frames=row['frames'], text=texts, text_end=ends))
        (out/'rows.json').write_text(json.dumps(rows))
    dist.barrier()
    dest=np.load(out/'latents.npy',mmap_mode='r+')
    indices=np.arange(rank,len(widths),world)
    indices=indices[np.argsort(widths[indices],kind='stable')]
    with torch.inference_mode():
        for i in range(0,len(indices),32):
            ix=indices[i:i+32]
            group=[data.rows[j] for j in ix]
            batch=data.batch(group)
            x=batch['feature'].cuda()
            pad=(-(x.size(1)-1))%4
            x=torch.cat([x,x[:,-1:].expand(-1,pad,-1)],1)
            mu,_=model.model.encode(((x-model.mean)/model.std).transpose(1,2),[0,1],return_dist=True)
            if i==0 or i+32>=len(indices):
                recon=model.model.decode(mu,[0,1]).transpose(1,2)*model.std+model.mean
                assert recon.shape==x.shape and torch.isfinite(recon).all()
            arr=mu.transpose(1,2).cpu().numpy()
            assert np.isfinite(arr).all()
            for j,v in zip(ix,arr):
                dest[offsets[j]:offsets[j+1]]=v[:widths[j]]
            if rank==0 and i%3200==0:
                print('encoded per rank',i,flush=True)
    dest.flush()
    dist.barrier()
    if rank==0:
        acc=np.zeros(32); square=np.zeros(32); count=0
        for r in rows:
            if r['split']=='train' and any(r['text']):
                v=dest[r['offset']:r['offset']+r['length']].astype(np.float64)
                acc+=v.sum(0); square+=np.square(v).sum(0); count+=len(v)
        mean=acc/count
        np.save(out/'mean.npy',mean.astype('float32'))
        np.save(out/'std.npy',np.maximum(square/count-mean**2,1e-8).astype('float32')**0.5)
        (out/'ready.json').write_text(json.dumps(dict(frames=count,vae_sha256=digest, fps=30, pack=str(PACK))))
    dist.destroy_process_group()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    prepare(parser.parse_args().out)
