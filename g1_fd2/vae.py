"""Exact frozen bridge to the original G1 rot69 1D causal VAE."""
from pathlib import Path
import hashlib
import json

import torch
from models.vae_wan_1d import VAEWanModel


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def load_vae(checkpoint, device):
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    identity = ck['identity']
    if identity['representation']['feature_dim'] != 69:
        raise ValueError('Expected G1 rot69 checkpoint')
    model = VAEWanModel(input_dim=69, **identity['model_params'])
    model.load_state_dict(ck['model'], strict=True)
    if model.z_dim != 32 or model.downsample_factor != 4:
        raise ValueError('Expected 32D latent and temporal factor4')
    return model.to(device).eval().requires_grad_(False), identity


@torch.no_grad()
def encode_motion(vae, features):
    normalized = (features.float() - vae.mean) / vae.std
    padding = (-(normalized.shape[1] - 1)) % 4
    if padding:
        normalized = torch.cat((normalized, normalized[:, -1:].expand(-1, padding, -1)), 1)
    mu, _ = vae.model.encode(normalized.transpose(1, 2), [0, 1], return_dist=True)
    return mu.transpose(1, 2)


@torch.no_grad()
def decode_motion(vae, latent):
    return vae.model.decode(latent.transpose(1, 2).float(), [0, 1]).transpose(1, 2) * vae.std + vae.mean


def decode_native(feature, anchor):
    """Recover native38 using predicted yaw and only initial XY, as FD1."""
    from torch.nn import functional as F
    yaw = feature[..., 68]
    c, s = yaw.cos(), yaw.sin()
    dx, dy = feature[..., 65], feature[..., 66]
    world = torch.stack((c * dx - s * dy, s * dx + c * dy), -1)
    xy = anchor[:, None, :2] + torch.cat((world.new_zeros(world.shape[0], 1, 2), world[:, 1:].cumsum(1)), 1)
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    heading = torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape(*yaw.shape, 3, 3)
    # Match FD1's degenerate-input handling as well as its column convention.
    value = feature[..., 58:64]
    first = value[..., :3]
    norm = first.norm(dim=-1, keepdim=True)
    fallback = torch.zeros_like(first)
    fallback[..., 0] = 1
    first = torch.where(norm > 1e-8, first / norm.clamp_min(1e-8), fallback)
    second = value[..., 3:] - (value[..., 3:] * first).sum(-1, keepdim=True) * first
    norm = second.norm(dim=-1, keepdim=True)
    reference = F.one_hot(first.abs().argmin(-1), 3).to(first)
    second = torch.where(norm > 1e-8, second / norm.clamp_min(1e-8), torch.linalg.cross(first, reference))
    second = F.normalize(second, dim=-1, eps=1e-8)
    rotation = heading @ torch.stack((first, second, torch.linalg.cross(first, second)), -1)
    six = torch.cat((rotation[..., 0], rotation[..., 1]), -1)
    return torch.cat((xy, feature[..., 67:68], six, feature[..., :29]), -1)
