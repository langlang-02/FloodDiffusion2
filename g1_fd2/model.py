"""CLIP conditioning through FD2's frame-aligned multi-segment mask path."""
import torch
from torch import nn
from models.diffusion_forcing_wan import DiffForcingWanModel, T5TextCrossModule


class ClipEncoder:
    """Frozen encoder kept outside DDP and optimizer state."""
    def __init__(self, path, device):
        import clip
        self.model, _ = clip.load(str(path), device=device, jit=False)
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, texts, device):
        import clip
        result = []
        # Large segmented batches contain many unique descriptions.
        for start in range(0, len(texts), 128):
            tokens = clip.tokenize(texts[start:start + 128], truncate=True).to(device)
            enc = self.model
            x = enc.token_embedding(tokens).to(enc.dtype) + enc.positional_embedding.to(enc.dtype)
            x = enc.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
            x = enc.ln_final(x).float()
            result.extend(value[:int(length)] for value, length in zip(x, tokens.argmax(-1) + 1))
        return result


class ClipTextModule(T5TextCrossModule):
    def __init__(self, path, device):
        nn.Module.__init__(self)
        self.len, self.dim = 77, 512
        self.cross_attn_norm, self.cross_rope = True, False
        self.drop_out = .1
        self.input_keys = {'text': 'text', 'text_end': 'text_end'}
        self.cache_encoded = True
        self.text_cache = {}
        self.text_encoder = ClipEncoder(path, device)

    def get_context(self, *args, **kwargs):
        result = super().get_context(*args, **kwargs)
        batch = args[0]
        lengths = args[1]
        texts = batch['text']
        ends = batch['text_end']
        self.last_condition_stats = dict(
            examples=len(texts),
            dropped=sum(t.startswith(' //dur:') and '//////////' not in t for t in result[1]['full_text']),
            gap_tokens=sum(e - (boundaries[j - 1] if j else 0)
                           for labels, boundaries in zip(texts, ends)
                           for j, (label, e) in enumerate(zip(labels, boundaries)) if not label),
            tokens=sum(lengths), segments=sum(map(len, texts)),
        )
        self._trim_cache()
        return result

    def encode(self, *args, **kwargs):
        result = super().encode(*args, **kwargs)
        self._trim_cache()
        return result

    def _trim_cache(self):
        while len(self.text_cache) > 4096:
            self.text_cache.pop(next(iter(self.text_cache)))


class G1FD2(DiffForcingWanModel):
    def __init__(self, clip_path, device, hidden_dim=1024, num_layers=8, windows=8, activation_checkpointing=True):
        super().__init__(
            input_dim=32, hidden_dim=hidden_dim, ffn_dim=hidden_dim * 2,
            num_heads=8, num_layers=num_layers, attn_type='partial',
            prediction_type='vel', rope_channel_split=[1, 0, 0],
            schedule_config=dict(noise_type='linear', chunk_size=5, steps=10,
                                 random_epsilon=0., sigma_type='zero', train_n_windows=windows),
            cfg_config=dict(text_scale=5., null_scale=-4.),
            text_module=ClipTextModule(clip_path, device),
        )
        self.model.gradient_checkpointing = activation_checkpointing

    def forward(self, batch):
        depth = int(batch.get('rollout_depth', 1))
        if depth <= 1:
            return super().forward(batch)
        from .rollout import rollout_training
        return rollout_training(self, batch, lambda data: super(G1FD2, self).forward(data))
