"""Generate matched held-out segmented prompts in isolated FD1/FD2 processes."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
FD1 = ROOT.parent / 'FloodDiffusion'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--kind', choices=['fd1', 'fd2'], required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--seed', type=int, default=20261110)
    args = parser.parse_args()
    repo = FD1 if args.kind == 'fd1' else ROOT
    sys.path.insert(0, str(repo))
    torch.set_num_threads(2)
    device = torch.device('cuda')
    # Keep one inode open: training can atomically replace latest.pt meanwhile.
    with args.checkpoint.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        checkpoint = torch.load(stream, map_location='cpu', weights_only=False)
    cfg = checkpoint['identity']['config']
    if args.kind == 'fd1':
        from g1.segment_generation import SegmentDiffusion
        from g1.generation import decode_motion
        from g1.rot6d69 import decode_native
        from g1.model import G1CausalVAE
        model = SegmentDiffusion(cfg['clip'], device, cfg['hidden_dim'], cfg['layers'], False).to(device).eval()
        vae_path = repo / cfg['vae']
        v = torch.load(vae_path, map_location='cpu', weights_only=False)
        vae = G1CausalVAE(np.zeros(69, np.float32), np.ones(69, np.float32), **v['identity']['model_params']).to(device).eval()
        vae.load_state_dict(v['model'])
        del v
    else:
        from g1_fd2.model import G1FD2
        from g1_fd2.vae import load_vae, decode_motion, decode_native
        model = G1FD2(cfg['clip'], device, cfg['hidden_dim'], cfg['layers'], cfg['windows'], False).to(device).eval()
        vae_path = repo / cfg['vae']
        vae, _ = load_vae(vae_path, device)
    with vae_path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == checkpoint['identity']['vae_sha256']
    model.model.load_state_dict(checkpoint['ema'], strict=True)
    metadata = dict(kind=args.kind, checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=digest,
                    epoch=checkpoint['epoch'], step=checkpoint['step'], weights='EMA',
                    vae_sha256=checkpoint['identity']['vae_sha256'], config=cfg)
    del checkpoint
    import time
    examples = json.loads((args.output / 'cohort.json').read_text())
    if args.limit:
        examples = examples[:args.limit]
    began = time.time()
    for start in range(0, len(examples), args.batch_size):
        items = examples[start:start + args.batch_size]
        targets = [args.output / args.kind / (item['row']['id'] + '.npy') for item in items]
        if all(p.exists() for p in targets):
            continue
        # Same batch assignment and RNG seed for both generators; algorithms differ.
        seed = args.seed + start
        torch.manual_seed(seed)
        np.random.seed(seed)
        end_key = 'feature_text_end' if args.kind == 'fd1' else 'text_end'
        inputs = dict(feature_length=torch.tensor([x['condition']['latent_length'] for x in items], device=device),
                      text=[x['condition']['text'] for x in items])
        inputs[end_key] = [x['condition']['token_text_end'] for x in items]
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            generated = model.generate(inputs)['generated']
        for item, latent, target in zip(items, generated, targets):
            row = item['row']
            gt = np.load(repo / cfg['data_root'] / 'motions' / (row['id'] + '.npy'))
            anchor = torch.tensor(gt[None, 0, :3], device=device)
            with torch.inference_mode():
                motion = decode_native(decode_motion(vae, latent[None]), anchor)[0, :row['frames']].cpu().numpy()
            assert motion.shape == gt.shape and np.isfinite(motion).all()
            np.save(target, motion)
            np.save(args.output / 'gt' / target.name, gt)
        status = dict(model=args.kind, completed=min(start + args.batch_size, len(examples)), total=len(examples),
                      seconds=time.time()-began, epoch=metadata['epoch'], seed=seed)
        (args.output / f'{args.kind}_progress.json').write_text(json.dumps(status))
        print(json.dumps(status), flush=True)
    metadata['batch_size'] = args.batch_size
    metadata['seed_policy'] = f'torch.manual_seed({args.seed} + batch_start_index)'
    (args.output / f'{args.kind}_manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
