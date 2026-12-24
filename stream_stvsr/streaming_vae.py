"""Wan2.2 and Tiny causal VAE inference.

Wan keeps independent temporal convolution caches for spatial tiles. Tiny
adapts upstream TAE weights to the same first-frame and four-frame cadence.
"""

import copy
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .models.wan_video_vae import patchify, unpatchify


def _tile_tasks(height, width, size, stride):
    for h in range(0, height, stride[0]):
        if h - stride[0] >= 0 and h - stride[0] + size[0] >= height:
            continue
        for w in range(0, width, stride[1]):
            if w - stride[1] >= 0 and w - stride[1] + size[1] >= width:
                continue
            yield h, h + size[0], w, w + size[1]


def _move_cache(cache, device):
    return [item.to(device) if isinstance(item, torch.Tensor) else item for item in cache]


class CausalVAEStream:
    def __init__(self, vae, device, tiled=False, tile_size=(34, 34), tile_stride=(18, 16),
                 cache_devices=None, decode_tiled=None, decode_chunk_size=1,
                 cache_gpu_budget_gib=None, encode_cache_cpu=False):
        if not isinstance(decode_chunk_size, int) or decode_chunk_size < 1:
            raise ValueError("decode_chunk_size must be a positive integer")
        self.decode_chunk_size = decode_chunk_size
        if cache_gpu_budget_gib is not None and cache_gpu_budget_gib<=0:
            raise ValueError('cache_gpu_budget_gib must be positive')
        self.cache_gpu_budget_bytes=None if cache_gpu_budget_gib is None else int(cache_gpu_budget_gib*1024**3)
        self.encode_cache_cpu=encode_cache_cpu
        self.cache_gpu_bytes={}
        self.vae = vae
        self.device = torch.device(device)
        self.cache_devices = tuple(
            torch.device(f"cuda:{item}" if isinstance(item, int) else item)
            for item in (cache_devices or ())
        )
        if self.cache_devices:
            if self.device.type != "cuda":
                raise ValueError("GPU VAE cache storage requires a CUDA computation device.")
            if any(item.type != "cuda" or item.index is None
                   or item.index >= torch.cuda.device_count() for item in self.cache_devices):
                raise ValueError("VAE cache devices must be visible CUDA devices.")
            if len(set(self.cache_devices)) != len(self.cache_devices):
                raise ValueError("VAE cache devices must be unique.")
        self.tiled = tiled
        self.decode_tiled = tiled if decode_tiled is None else decode_tiled
        self.tile_size = tuple(tile_size)
        self.tile_stride = tuple(tile_stride)
        self.encode_caches = None
        self.decode_caches = None
        self.encode_index = 0
        self.decode_index = 0
        self.encode_shape = None
        self.decode_shape = None

    def _tasks(self, height, width, encode):
        factor = self.vae.upsampling_factor
        if not (self.tiled if encode else self.decode_tiled):
            return [(0, height, 0, width)]
        scale = factor if encode else 1
        size = tuple(value * scale for value in self.tile_size)
        stride = tuple(value * scale for value in self.tile_stride)
        return list(_tile_tasks(height, width, size, stride))

    def _mask(self, result, task, height, width, encode):
        h, h_end, w, w_end = task
        factor = self.vae.upsampling_factor
        border = (
            (self.tile_size[0] - self.tile_stride[0]) * (1 if encode else factor),
            (self.tile_size[1] - self.tile_stride[1]) * (1 if encode else factor),
        )
        return self.vae.build_mask(
            result, (h == 0, h_end >= height, w == 0, w_end >= width), border
        ).to(dtype=result.dtype, device="cpu")

    def _run(self, tensor, encode, output_device="cpu"):
        if tensor.ndim != 5 or tensor.shape[0] != 1:
            raise ValueError("Causal VAE stream expects B=1, C, T, H, W.")
        index = self.encode_index if encode else self.decode_index
        if encode:
            prefix = 1 if index == 0 else 0
            if tensor.shape[2] < prefix + 4 * (index > 0) or (tensor.shape[2] - prefix) % 4:
                raise ValueError("Encoder chunks must contain 1+4n frames initially, then 4n frames.")
            ranges = [(0, 1)] if prefix else []
            ranges.extend((start, start + 4) for start in range(prefix, tensor.shape[2], 4))
        else:
            if tensor.shape[2] == 0:
                raise ValueError("Decoder chunk must contain at least one latent frame.")
            # The first latent initializes temporal upsampling caches and emits
            # one frame. Later latents can share one causal decoder call.
            prefix = 1 if index == 0 else 0
            ranges = [(0, 1)] if prefix else []
            ranges.extend((start, min(start + self.decode_chunk_size, tensor.shape[2]))
                          for start in range(prefix, tensor.shape[2], self.decode_chunk_size))
        shape = tensor.shape[-2:]
        previous_shape = self.encode_shape if encode else self.decode_shape
        if previous_shape is not None and shape != previous_shape:
            raise ValueError("Spatial dimensions cannot change within a VAE stream.")
        tiled = self.tiled if encode else self.decode_tiled
        output_device = torch.device(output_device)
        piece_device = output_device if not tiled else torch.device("cpu")
        tasks = self._tasks(*shape, encode)
        caches = self.encode_caches if encode else self.decode_caches
        model = self.vae.model
        if caches is None:
            model.clear_cache()
            count = model._enc_conv_num if encode else model._conv_num
            caches = [[None] * count for _ in tasks]
        values = weight = None
        factor = self.vae.upsampling_factor
        if isinstance(self.vae.scale[0], torch.Tensor):
            mean = self.vae.scale[0].to(device=self.device, dtype=tensor.dtype).view(1, -1, 1, 1, 1)
            inv_std = self.vae.scale[1].to(device=self.device, dtype=tensor.dtype).view(1, -1, 1, 1, 1)
        else:
            mean, inv_std = self.vae.scale.to(device=self.device, dtype=tensor.dtype)
        for tile_index, task in enumerate(tasks):
            h, h_end, w, w_end = task
            tile = tensor[:, :, :, h:h_end, w:w_end].to(self.device)
            cache = _move_cache(caches[tile_index], self.device)
            pieces = []
            for chunk_index, (start, end) in enumerate(ranges):
                chunk = tile[:, :, start:end]
                if encode:
                    chunk = patchify(chunk, patch_size=2)
                    result, cache, _ = model.encoder(chunk, feat_cache=cache, feat_idx=[0])
                    result = model.conv1(result).chunk(2, dim=1)[0]
                    result = (result - mean) * inv_std
                else:
                    chunk = chunk / inv_std + mean
                    result = model.conv2(chunk)
                    result, cache, _ = model.decoder(
                        result, feat_cache=cache, feat_idx=[0], first_chunk=index == 0 and chunk_index == 0
                    )
                    result = unpatchify(result, patch_size=2)
                pieces.append(result.to(piece_device))
            cache_device = (
                self.cache_devices[tile_index % len(self.cache_devices)]
                if self.cache_devices else "cpu"
            )
            if self.cache_gpu_budget_bytes is not None or (encode and self.encode_cache_cpu):
                old_sizes={}
                for item in caches[tile_index]:
                    if isinstance(item,torch.Tensor) and item.device.type=='cuda':
                        key=str(item.device);old_sizes[key]=old_sizes.get(key,0)+item.numel()*item.element_size()
                for key,size in old_sizes.items():self.cache_gpu_bytes[key]=max(0,self.cache_gpu_bytes.get(key,0)-size)
                if encode and self.encode_cache_cpu:
                    cache_device='cpu'
                elif torch.device(cache_device).type=='cuda' and self.cache_gpu_budget_bytes is not None:
                    needed=sum(item.numel()*item.element_size() for item in cache if isinstance(item,torch.Tensor))
                    key=str(torch.device(cache_device))
                    free,_=torch.cuda.mem_get_info(cache_device)
                    if self.cache_gpu_bytes.get(key,0)+needed>self.cache_gpu_budget_bytes or free<needed+8*1024**3:
                        cache_device='cpu'
                if torch.device(cache_device).type=='cuda':
                    key=str(torch.device(cache_device))
                    self.cache_gpu_bytes[key]=self.cache_gpu_bytes.get(key,0)+sum(item.numel()*item.element_size() for item in cache if isinstance(item,torch.Tensor))
            caches[tile_index] = _move_cache(cache, cache_device)
            result = torch.cat(pieces, dim=2)
            if not tiled:
                # A single full spatial image needs no overlap mask, accumulator
                # or weight division. Keep encoder latents on the requested device.
                values = result
                break
            if values is None:
                out_h = shape[0] // factor if encode else shape[0] * factor
                out_w = shape[1] // factor if encode else shape[1] * factor
                values = torch.zeros((1, result.shape[1], result.shape[2], out_h, out_w), dtype=result.dtype)
                weight = torch.zeros((1, 1, 1, out_h, out_w), dtype=result.dtype)
            tiled = self.tiled if encode else self.decode_tiled
            mask = self._mask(result, task, *shape, encode) if tiled else 1
            out_h = h // factor if encode else h * factor
            out_w = w // factor if encode else w * factor
            end_h = out_h + result.shape[3]
            end_w = out_w + result.shape[4]
            values[:, :, :, out_h:end_h, out_w:end_w] += result * mask
            weight[:, :, :, out_h:end_h, out_w:end_w] += mask
        if encode:
            self.encode_caches = caches
            self.encode_index += len(ranges)
            self.encode_shape = shape
        else:
            self.decode_caches = caches
            self.decode_index += tensor.shape[2]
            self.decode_shape = shape
        if tiled:
            values = values / weight
        values = values.to(output_device)
        return values if encode else values.clamp_(-1, 1)

    def encode(self, frames, output_device="cpu"):
        """Optionally retain encoded latents on the consuming model's GPU."""
        return self._run(frames, encode=True, output_device=output_device)

    def decode(self, latent, output_device="cpu"):
        return self._run(latent, encode=False, output_device=output_device)


class ConditionalTAEW22Decoder(nn.Module):
    def __init__(self, pretrained, upstream, sr_scale=2, use_lr_condition=True):
        super().__init__()
        if pretrained.latent_channels != 48 or pretrained.patch_size != 2:
            raise ValueError('Requires Wan2.2-5B taew2_2 architecture (48 latent channels, patch_size=2)')
        if sr_scale not in (1, 2, 4):
            raise ValueError('Supported SR scales: 1, 2, 4')
        self.upstream = upstream
        self.sr_scale = sr_scale
        self.use_lr_condition = use_lr_condition
        self.spatial_pack = 16 // sr_scale
        self.condition_channels = 3 * 4 * self.spatial_pack ** 2
        self.decoder = copy.deepcopy(pretrained.decoder)
        self.frames_to_trim = pretrained.frames_to_trim
        if pretrained.t_upscale != 4:
            raise ValueError('Requires 4x temporal upsampling')
        # Both standard and super decoders begin with a 48-channel convolution.
        index = next(i for i, layer in enumerate(self.decoder) if isinstance(layer, nn.Conv2d))
        old = self.decoder[index]
        if old.in_channels != 48 or old.groups != 1:
            raise ValueError('Unexpected decoder input convolution')
        if use_lr_condition:
            new = nn.Conv2d(48 + self.condition_channels, old.out_channels,
                            old.kernel_size, old.stride, old.padding, old.dilation,
                            bias=old.bias is not None, device=old.weight.device, dtype=old.weight.dtype)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :48].copy_(old.weight)
                if old.bias is not None:
                    new.bias.copy_(old.bias)
            self.decoder[index] = new
        self.input_conv_index = index

    def pack_condition(self, latents, low_quality, first_chunk):
        if latents.ndim != 5 or latents.shape[1] != 48:
            raise ValueError('Latents must be N,48,T,H,W in normalized diffusion space')
        n, _, t, h, w = latents.shape
        p = self.spatial_pack
        expected_t = 4 * t - (3 if first_chunk else 0)
        if low_quality.shape != (n, 3, expected_t, h * p, w * p):
            raise ValueError(f'Expected LR shape {(n, 3, expected_t, h*p, w*p)}, got {tuple(low_quality.shape)}')
        low_quality = low_quality.to(device=latents.device, dtype=latents.dtype)
        if first_chunk:
            low_quality = torch.cat([low_quality[:, :, :1].expand(-1, -1, 3, -1, -1), low_quality], dim=2)
        # N,C,(T*4),(H*p),(W*p) -> N,T,(C*4*p*p),H,W.
        return low_quality.reshape(n, 3, t, 4, h, p, w, p).permute(
            0, 2, 1, 3, 5, 7, 4, 6).reshape(n, t, self.condition_channels, h, w)

    def forward(self, latents, low_quality, state=None, clamp_output=False):
        """Return (RGB NCTHW in [0,1] scale, state); state=None starts a new clip.

        Unclamped outputs preserve gradients for reconstruction loss. Pass
        clamp_output=True for inference. Retain state across chunks of one clip;
        never share it across videos. No implicit graph detach is performed.
        """
        first = state is None
        if self.use_lr_condition:
            condition = self.pack_condition(latents, low_quality, first)
            x = torch.cat([latents.transpose(1, 2), condition], dim=2)
        else:
            x = latents.transpose(1, 2)
        if first:
            state = {'memory': [None] * len(self.decoder), 'raw_frames': 0}
        queue = [self.upstream.TWorkItem(frame, 0) for frame in x.unbind(1)]
        out = []
        while queue:
            frame = self.upstream.apply_model_with_memblocks_sequential_single_step(
                self.decoder, state['memory'], queue)
            if frame is not None:
                state['raw_frames'] += 1
                if state['raw_frames'] > self.frames_to_trim:
                    frame = F.pixel_shuffle(frame, 2)
                    out.append(frame.clamp(0, 1) if clamp_output else frame)
        return torch.cat(out, dim=1).transpose(1, 2), state

    @staticmethod
    def detach_state(state):
        """Optional TBPTT boundary; preserves values, truncates prior gradients."""
        return {'memory': [x.detach() if isinstance(x, torch.Tensor) else x for x in state['memory']],
                'raw_frames': state['raw_frames']}


class CausalTAEW22Encoder(nn.Module):
    """Pretrained TAE encoder aligned to Wan's first-frame + groups-of-four grid.

    RGB inputs are NCTHW in [0,1]; outputs are normalized Wan latents N48THW.
    Prefixing three copies of frame zero makes latent k causal through frame 4k.
    This deliberately differs from upstream encode_video's end padding.
    """
    def __init__(self, pretrained, upstream):
        super().__init__()
        if (pretrained.latent_channels, pretrained.patch_size, pretrained.t_downscale) != (48, 2, 4):
            raise ValueError('Requires the Wan2.2 5B encoder architecture')
        self.encoder = copy.deepcopy(pretrained.encoder)
        self.upstream = upstream

    def _encode(self, rgb):
        frames = rgb.transpose(1, 2)
        frames = torch.cat([frames[:, :1].expand(-1, 3, -1, -1, -1), frames], dim=1)
        packed = F.pixel_unshuffle(frames, 2)
        z = self.upstream.apply_model_with_memblocks(self.encoder, packed, True, False)
        return z.transpose(1, 2)

    def forward(self, rgb):
        if rgb.ndim != 5 or rgb.shape[1] != 3 or rgb.shape[2] % 4 != 1:
            raise ValueError('Encoder requires N,3,4k+1,H,W RGB frames')
        if rgb.shape[-1] % 16 or rgb.shape[-2] % 16:
            raise ValueError('Encoder spatial dimensions must be divisible by 16')
        return self._encode(rgb)

    def encode_chunk(self, rgb, state=None):
        """Stream any positive frame count; retain state across one video only."""
        if rgb.ndim != 5 or rgb.shape[1] != 3 or rgb.shape[2] < 1:
            raise ValueError('Streaming input must be nonempty RGB NCTHW')
        n, _, _, h, w = rgb.shape
        if h % 16 or w % 16:
            raise ValueError('Encoder spatial dimensions must be divisible by 16')
        frames = rgb.transpose(1, 2)
        if state is None:
            state = {'memory': [None] * len(self.encoder), 'shape': (n, h, w)}
            frames = torch.cat([frames[:, :1].expand(-1, 3, -1, -1, -1), frames], dim=1)
        elif state['shape'] != (n, h, w):
            raise ValueError('Reset encoder state before changing video dimensions')
        packed = F.pixel_unshuffle(frames, 2)
        queue = [self.upstream.TWorkItem(frame, 0) for frame in packed.unbind(1)]
        outputs = []
        while queue:
            frame = self.upstream.apply_model_with_memblocks_sequential_single_step(
                self.encoder, state['memory'], queue)
            if frame is not None:
                outputs.append(frame)
        z = torch.cat(outputs, dim=1).transpose(1, 2) if outputs else rgb.new_empty(n, 48, 0, h//16, w//16)
        return z, state


def _load_upstream_tae(taehv_repo, module_name):
    spec = importlib.util.spec_from_file_location(module_name, Path(taehv_repo) / "taehv.py")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    return upstream


def prepare_tiny_video_inputs(frames, device, condition_dtype=torch.bfloat16,
                              need_condition=True):
    """Upload RGB bytes once; normalize encoder pixels directly to [0,1].

    Keep the decoder's historical BF16 [-1,1] arithmetic separately, since
    deriving it from rounded encoder pixels changes its conditioning values.
    """
    if hasattr(frames[0], 'batch'):
        from .streaming_gpu_input import device_pixels
        pixels = device_pixels(frames, device)
    else:
        pixels = torch.from_numpy(np.stack([np.asarray(frame, dtype=np.uint8) for frame in frames]))
        pixels = pixels.permute(3, 0, 1, 2).unsqueeze(0).to(device=device)
    rgb = pixels.to(dtype=torch.float32).mul_(1.0 / 255).to(dtype=torch.bfloat16)
    condition = None
    if need_condition:
        condition = pixels.to(dtype=condition_dtype).mul(2.0 / 255).sub(1)
    return rgb, condition


def load_tiny_vae_encoder(checkpoint, base_weights, taehv_repo, device):
    upstream = _load_upstream_tae(taehv_repo, "stream_tae_upstream")
    base = upstream.TAEHV(base_weights, arch_name="taew2_2_super")
    encoder = CausalTAEW22Encoder(base, upstream)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = saved['model'] if 'model' in saved else saved
    encoder.load_state_dict(state, strict=True)
    return encoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)


class TinyEncoderStream:
    def __init__(self, encoder, device):
        self.encoder, self.device, self.state = encoder, device, None

    def pixels(self, frames):
        # Pipeline preprocessing uses [-1,1], training encoder expects [0,1].
        return frames.to(device=self.device, dtype=torch.bfloat16).add(1).mul(.5).clamp(0, 1)

    @torch.inference_mode()
    def encode(self, frames, output_device='cpu', *, input_is_zero_one=False):
        pixels = frames.to(device=self.device, dtype=torch.bfloat16) if input_is_zero_one else self.pixels(frames)
        z, self.state = self.encoder.encode_chunk(pixels, self.state)
        return z.to(output_device)

    @torch.inference_mode()
    def reference(self, frames):
        # Independent reference images must never alter the video stream cache.
        return self.encoder(self.pixels(frames))


def load_tiny_vae_decoder(checkpoint_path, base_weights, taehv_repo, device, use_ema=True):
    upstream = _load_upstream_tae(taehv_repo, "tc_upstream_taehv_infer")
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = saved.get("config", {})
    if config.get("decoder_width_mult", 1) != 1:
        raise ValueError("Stream-STVSR requires a standard-width Tiny decoder checkpoint.")
    base = upstream.TAEHV(base_weights, arch_name=config.get('decoder_arch', 'taew2_2_super'))
    decoder = ConditionalTAEW22Decoder(
        base, upstream, sr_scale=config.get("sr_scale", 2),
        use_lr_condition=config.get("use_lr_condition", True),
    )
    if use_ema and saved.get("ema") is None:
        raise ValueError("Requested EMA but checkpoint has no EMA state")
    state = saved["ema"] if use_ema and saved.get("ema") is not None else saved["model"]
    decoder_state = {k[len("decoder."):]: v for k, v in state.items() if k.startswith("decoder.")}
    decoder.load_state_dict(decoder_state, strict=True)
    decoder = decoder.to(device=device, dtype=torch.bfloat16).eval()
    del saved, base
    return decoder
