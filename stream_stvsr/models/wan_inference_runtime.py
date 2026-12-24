"""Opt-in inference projections and per-stream immutable condition caching.

Original parameter names are retained. Packed buffers are nonpersistent and
share storage with the original parameters; checkpoints remain unchanged.
Training, parameter replacement, loading new weights, or moving a prepared
model falls back to the original projections until explicitly prepared again.
"""
import torch
from torch.nn import functional as F


def tensor_stamp(tensor):
    try:
        version = tensor._version
    except RuntimeError:  # No mutation counter on inference tensors: do not cache.
        return None
    return (id(tensor), tensor.data_ptr(), version, tuple(tensor.shape),
            tensor.dtype, tensor.device)


def _projection_stamp(layers):
    return tuple((tensor_stamp(layer.weight),
                  tensor_stamp(layer.bias) if layer.bias is not None else None)
                 for layer in layers)


def packed_projection(module, names, inputs):
    if not getattr(module, '_runtime_fused_enabled', False) or module.training or torch.is_grad_enabled():
        return None
    layers = [getattr(module, name) for name in names]
    if module._runtime_projection_stamp != _projection_stamp(layers):
        return None
    return F.linear(inputs, module._runtime_projection_weight,
                    module._runtime_projection_bias).split(
                        [layer.out_features for layer in layers], dim=-1)


@torch.inference_mode(False)
@torch.no_grad()
def configure_fused_projections(dit, enabled=True):
    if dit.training:
        raise ValueError('Prepare inference projections only after model.eval()')
    count = 0
    for block in dit.blocks:
        for module, names in [(block.self_attn, ('q', 'k', 'v')),
                              (block.cross_attn, ('k', 'v'))]:
            if enabled:
                layers = [getattr(module, name) for name in names]
                if not all(type(layer) is torch.nn.Linear for layer in layers):
                    raise ValueError('Inference fusion requires plain Linear projections (no active LoRA/TP)')
                stamp = _projection_stamp(layers)
                if not hasattr(module, '_runtime_projection_stamp') or module._runtime_projection_stamp != stamp:
                    weight = torch.cat([layer.weight.detach() for layer in layers], dim=0)
                    biases = [layer.bias for layer in layers]
                    if any(b is None for b in biases) and not all(b is None for b in biases):
                        raise ValueError('Cannot fuse mixed bias and bias-free projections')
                    bias = None if biases[0] is None else torch.cat([b.detach() for b in biases])
                    offset = 0
                    for layer in layers:
                        end = offset + layer.out_features
                        if torch.is_inference(layer.weight):
                            layer.weight = torch.nn.Parameter(weight[offset:end], requires_grad=layer.weight.requires_grad)
                        else:
                            layer.weight.data = weight[offset:end]
                        if bias is not None:
                            if torch.is_inference(layer.bias):
                                layer.bias = torch.nn.Parameter(bias[offset:end], requires_grad=layer.bias.requires_grad)
                            else:
                                layer.bias.data = bias[offset:end]
                        offset = end
                    module.register_buffer('_runtime_projection_weight', weight, persistent=False)
                    module.register_buffer('_runtime_projection_bias', bias, persistent=False)
                    module._runtime_projection_stamp = _projection_stamp(layers)
                count += 1
            module._runtime_fused_enabled = bool(enabled)
    return dict(enabled=bool(enabled), fused_modules=count,
                parameter_storage='Shared with original named parameters; no duplicate packed weights')


def static_condition(dit, timestep, context, cache, embed_timestep):
    """Cache only normal tensors with observable mutation counters, per stream."""
    ts, cs = tensor_stamp(timestep), tensor_stamp(context)
    key = (ts, cs)
    usable = cache is not None and not dit.training and not torch.is_grad_enabled() and ts is not None and cs is not None
    if usable and cache.get('key') == key:
        cache['hits'] = cache.get('hits', 0) + 1
        return cache['values']
    t = dit.time_embedding(embed_timestep(dit.freq_dim, timestep))
    values = (t, dit.time_projection(t).unflatten(1, (6, dit.dim)), dit.text_embedding(context))
    if usable:
        # Keep original inputs alive, so a future tensor cannot reuse their ids.
        cache.update(key=key, inputs=(timestep, context), values=values,
                     misses=cache.get('misses', 0) + 1)
    return values
