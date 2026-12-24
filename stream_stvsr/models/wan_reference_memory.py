"""Explicit reference positions and one-frame causal attention memory (no parameters)."""
import torch


def reference_layout(mask, batch, frames, spatial_tokens):
    if mask is None:
        raise ValueError('Latest-reference attention requires explicit sr_reference_mask (all false for no reference).')
    if mask.dtype != torch.bool or tuple(mask.shape) != (batch, frames):
        raise ValueError(f'sr_reference_mask must be bool [{batch}, {frames}].')
    # Convert once outside the layer/checkpoint loop, never infer validity from latent values.
    return tuple(tuple(i * spatial_tokens for i, valid in enumerate(row) if valid)
                 for row in mask.detach().cpu().tolist())


def latest_reference_attention(attn, q, k, v, block, history, positions, spatial, cache):
    if not block or spatial <= 0:
        raise ValueError('Latest-reference memory requires block-causal attention.')
    if cache is None:
        outputs = []
        for start in range(0, q.shape[1], block):
            end = min(start + block, q.shape[1])
            left = max(0, start-history) if history else 0
            samples = []
            for b, refs in enumerate(positions):
                available = [r for r in refs if r < end]
                latest = available[-1] if available else None
                keys, values = k[b:b+1, left:end], v[b:b+1, left:end]
                if latest is not None and latest < left:
                    keys = torch.cat([k[b:b+1, latest:latest+spatial], keys], 1)
                    values = torch.cat([v[b:b+1, latest:latest+spatial], values], 1)
                samples.append(attn(q[b:b+1, start:end], keys, values))
            outputs.append(torch.cat(samples, 0))
        return torch.cat(outputs, 1)

    if torch.is_grad_enabled() or q.shape[1] > block or cache.get('finished', False):
        raise ValueError('Cached latest-reference attention requires no_grad and an unfinished causal block.')
    offset = cache.get('seen_tokens', 0)
    retained = cache['k'].shape[1] if 'k' in cache else 0
    left = offset-retained
    old_refs = cache.get('reference_memory', [None]*q.shape[0])
    new_refs, outputs = [], []
    device = cache.get('cache_device')
    if device is None:
        device = 'cpu' if cache.get('offload_cpu') else k.device
    for b, refs in enumerate(positions):
        memory = old_refs[b]
        if refs:
            r = refs[-1]
            memory = (offset+r, k[b:b+1, r:r+spatial], v[b:b+1, r:r+spatial])
        keys, values = k[b:b+1], v[b:b+1]
        if retained:
            keys = torch.cat([cache['k'][b:b+1].to(q.device), keys], 1)
            values = torch.cat([cache['v'][b:b+1].to(q.device), values], 1)
        if memory is not None:
            index, rk, rv = memory
            if index < left:
                keys = torch.cat([rk.to(q.device), keys], 1)
                values = torch.cat([rv.to(q.device), values], 1)
            # clone prevents a one-frame view retaining the whole current block allocation.
            memory = (index, rk.to(device).clone(), rv.to(device).clone())
        new_refs.append(memory)
        outputs.append(attn(q[b:b+1], keys, values))
    if retained:
        k = torch.cat([cache['k'].to(k.device), k], 1)
        v = torch.cat([cache['v'].to(v.device), v], 1)
    limit = cache.get('history_tokens')
    if limit is not None:
        k, v = k[:, -limit:], v[:, -limit:]
    cache.update(k=k.to(device).clone(), v=v.to(device).clone(), reference_memory=new_refs,
                 seen_tokens=offset+q.shape[1], finished=q.shape[1] < block)
    return torch.cat(outputs, 0)
