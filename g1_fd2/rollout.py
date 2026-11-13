"""Contiguous scheduled prediction feedback in latent space, without BPTT."""
import torch


def rollout_training(model, batch, forward_window):
    target = batch['feature']
    lengths = batch['feature_length'].long()
    depth = int(batch['rollout_depth'])
    width = model.time_scheduler.chunk_size
    probability = float(batch.get('history_probability', 0.))
    if depth < 2 or not 0 <= probability <= 1:
        raise ValueError('Invalid rollout configuration')
    noise_std = float(batch.get('history_noise_std', 0.))
    if noise_std < 0:
        raise ValueError('History noise standard deviation must be nonnegative')
    effective = ((lengths + width - 1) // width).clamp(max=depth)
    room = (lengths - width * depth).clamp(min=0)
    starts = (torch.rand(len(lengths), device=target.device) * (room + 1)).long()
    history = target.detach().clone()
    active = torch.zeros(len(lengths), device=target.device, dtype=torch.bool)
    loss = target.new_zeros(())
    selected = target.new_zeros(())
    opportunities = target.new_zeros(())
    noise_selected = target.new_zeros(())
    for k in range(depth):
        valid = k < effective
        positions = torch.minimum(starts + k * width, lengths - 1)
        if k:
            active = active | (torch.rand(len(lengths), device=target.device) < probability)
            selected = selected + (active & valid).sum()
            opportunities = opportunities + valid.sum()
        prefix = torch.where(active[:,None,None], history, target)
        # The inner forward corrupts only its shared historical input, not the
        # supervision target or the stored prefix. Each window gets a fresh
        # independent noise selection; corruption never accumulates in history.
        data = dict(batch, rollout_starts=positions.tolist(), rollout_history=prefix,
                    history_probability=probability if noise_std else 0., return_predictions=True)
        terms = forward_window(data)
        if noise_std:
            noise_selected = noise_selected + terms['history_selected_fraction'].detach()
        loss = loss + (terms['sample_losses'] * valid / effective).mean()
        updated = prefix.detach().clone()
        for i, prediction in enumerate(terms['predictions']):
            if valid[i]:
                start = int(positions[i])
                updated[i, start:start + len(prediction)] = prediction.detach()
        history = updated
    return {'total':loss, 'mse':loss,
            'history_selected_fraction':selected / opportunities.clamp(min=1),
            'history_noise_selected_fraction':noise_selected / depth}
