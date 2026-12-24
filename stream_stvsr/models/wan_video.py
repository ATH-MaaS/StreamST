"""Wan2.2 TI2V-5B model loading and causal Stream-STVSR DiT inference."""

from einops import rearrange, repeat
import numpy as np
import torch

from ..loader import load_model
from .wan_inference_runtime import static_condition
from .wan_reference_memory import reference_layout
from .wan_video_dit import WanModel, sinusoidal_embedding_1d
from .wan_video_vae import WanVideoVAE38


WAN22_TI2V_5B = dict(
    dim=3072, in_dim=48, ffn_dim=14336, out_dim=48, text_dim=4096,
    freq_dim=256, eps=1e-6, patch_size=(1, 2, 2), num_heads=24, num_layers=30,
    has_image_input=False, seperated_timestep=True, require_clip_embedding=False,
    require_vae_embedding=False, fuse_vae_embedding_in_latents=True,
)


def WanVideoVAEStateDictConverter(state_dict):
    state_dict_ = {}
    if 'model_state' in state_dict:
        state_dict = state_dict['model_state']
    for name in state_dict:
        state_dict_['model.' + name] = state_dict[name]
    return state_dict_


class WanVideoPipeline:
    def __init__(self, dit, vae, device, torch_dtype):
        self.dit = dit
        self.vae = vae
        self.device = device
        self.torch_dtype = torch_dtype

    @classmethod
    def from_pretrained(cls, dit_paths, vae_path, *, device, torch_dtype):
        dit = load_model(WanModel, dit_paths, WAN22_TI2V_5B, torch_dtype, device)
        vae = load_model(
            WanVideoVAE38, vae_path, None, torch_dtype, device,
            state_dict_converter=WanVideoVAEStateDictConverter,
        )
        return cls(dit, vae, device, torch_dtype)

    def preprocess_image(self, image, torch_dtype=None, device=None):
        pixels = torch.tensor(np.array(image, dtype=np.float32))
        pixels = pixels.to(dtype=torch_dtype or self.torch_dtype, device=device or self.device)
        return repeat(pixels * (2 / 255) - 1, "h w c -> 1 c h w")

    def preprocess_video(self, video, torch_dtype=None, device=None):
        frames = [self.preprocess_image(image, torch_dtype, device) for image in video]
        return torch.stack(frames, dim=2)


def _predict_block(dit, latents, timestep, context, caches, frame_offset,
                   condition_cache, sr_reference_mask):
    if condition_cache is None:
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
        t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))
        context = dit.text_embedding(context)
    else:
        t, t_mod, context = static_condition(
            dit, timestep, context, condition_cache, sinusoidal_embedding_1d
        )

    if latents.shape[0] != context.shape[0]:
        latents = torch.cat([latents] * context.shape[0], dim=0)
    x = dit.patchify(latents)
    f, h, w = x.shape[2:]
    x = rearrange(x, "b c f h w -> b (f h w) c").contiguous()
    spatial_tokens = h * w
    block_size_tokens = dit.block_causal_frames * spatial_tokens
    history_tokens = dit.block_causal_history_frames * spatial_tokens
    reference_tokens = dit.block_causal_reference_frames * spatial_tokens
    reference_positions = (
        reference_layout(sr_reference_mask, x.shape[0], f, spatial_tokens)
        if dit.block_causal_latest_reference else None
    )
    if frame_offset < 0 or frame_offset % dit.block_causal_frames:
        raise ValueError("Cached block offset must align to a temporal block boundary.")
    for cache in caches:
        cached_tokens = cache["k"].shape[1] if "k" in cache else 0
        expected_tokens = frame_offset * spatial_tokens
        if cache.get("history_tokens") is not None:
            expected_tokens = min(expected_tokens, cache["history_tokens"] + reference_tokens)
        if cached_tokens != expected_tokens:
            raise ValueError("KV cache length does not match the absolute temporal offset.")

    if frame_offset + f > len(dit.freqs[0]):
        raise ValueError("Video exceeds the available temporal RoPE positions.")
    freqs = torch.cat([
        dit.freqs[0][frame_offset:frame_offset + f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

    for block, cache in zip(dit.blocks, caches):
        x = block(x, context, t_mod, freqs, block_size_tokens, cache,
                  history_tokens, reference_tokens, reference_positions, spatial_tokens)
    return dit.unpatchify(dit.head(x, t), (f, h, w))


class WanVideoBlockPredictor:
    """Keep causal DiT KV history while consuming one latent block at a time."""

    def __init__(self, dit, kv_cache_cpu_offload=False, kv_cache_gpu_budget_gib=None,
                 kv_cache_devices=None, kv_history_frames=None, cache_static_condition=False):
        self.dit = dit
        self.condition_cache = {} if cache_static_condition else None
        self.frames = getattr(dit, "block_causal_frames", 0)
        if self.frames <= 0 or dit.training:
            raise ValueError("Streaming predictions require an eval block-causal Wan model.")
        if kv_history_frames is None:
            kv_history_frames = getattr(dit, "block_causal_history_frames", 0) or None
        if kv_history_frames is not None and (
            isinstance(kv_history_frames, bool) or not isinstance(kv_history_frames, int)
            or kv_history_frames <= 0
        ):
            raise ValueError("KV history frames must be a positive integer.")
        self.kv_history_frames = kv_history_frames
        if kv_cache_gpu_budget_gib is not None and (
            kv_cache_cpu_offload or not 0 < kv_cache_gpu_budget_gib < float("inf")
        ):
            raise ValueError("GPU cache budget must be finite and positive, without full CPU offload.")
        if kv_cache_devices and (kv_cache_cpu_offload or kv_cache_gpu_budget_gib is None):
            raise ValueError("Peer GPU KV storage requires a primary GPU budget and no CPU offload.")
        self.peer_devices = tuple(
            torch.device(f"cuda:{device}" if isinstance(device, int) else device)
            for device in (kv_cache_devices or ())
        )
        if self.peer_devices:
            model_device = next(dit.parameters()).device
            if any(device.type != "cuda" or device.index is None
                   or device.index == model_device.index
                   or device.index >= torch.cuda.device_count() for device in self.peer_devices):
                raise ValueError("Peer KV devices must be visible CUDA devices distinct from the DiT device.")
            if len(set(self.peer_devices)) != len(self.peer_devices):
                raise ValueError("Peer KV devices must be unique.")
        self.gpu_budget_gib = kv_cache_gpu_budget_gib
        self.caches = [{"offload_cpu": True} if kv_cache_cpu_offload else {} for _ in dit.blocks]
        self.frame_offset = 0
        self.finished = False

    def predict(self, latents, timestep, context, sr_reference_mask=None):
        if self.finished or latents.ndim != 5 or not 0 < latents.shape[2] <= self.frames:
            raise ValueError("Expected one nonempty causal latent block; a short final block ends the stream.")
        spatial_tokens = (latents.shape[3] // self.dit.patch_size[1]) * (latents.shape[4] // self.dit.patch_size[2])
        if self.kv_history_frames is not None:
            for cache in self.caches:
                cache["history_tokens"] = self.kv_history_frames * spatial_tokens
        if self.gpu_budget_gib is not None:
            history = self.frame_offset if self.kv_history_frames is None else min(self.frame_offset, self.kv_history_frames)
            # Prefix and rolling history may overlap early in a stream.
            pinned_extra = min(getattr(self.dit, "block_causal_reference_frames", 0),
                               max(0, self.frame_offset - history))
            # Latest-reference memory stores one separate frame per sample/layer.
            if getattr(self.dit, "block_causal_latest_reference", False):
                pinned_extra = 1
            end = history + pinned_extra + latents.shape[2]
            tokens = end * spatial_tokens
            layer_bytes = 2 * latents.shape[0] * tokens * self.dit.blocks[0].self_attn.k.out_features * latents.element_size()
            keep_layers = min(len(self.caches), int(self.gpu_budget_gib * 1024**3) // layer_bytes)
            for index, cache in enumerate(self.caches):
                if index < keep_layers:
                    cache_device = latents.device
                elif self.peer_devices:
                    cache_device = self.peer_devices[index % len(self.peer_devices)]
                else:
                    cache_device = torch.device("cpu")
                cache["offload_cpu"] = cache_device.type == "cpu"
                cache["cache_device"] = cache_device
                if "k" in cache and cache["k"].device != cache_device:
                    cache.update(k=cache["k"].to(cache_device), v=cache["v"].to(cache_device))
        with torch.no_grad():
            prediction = _predict_block(self.dit, latents, timestep, context, self.caches,
                                        self.frame_offset, self.condition_cache, sr_reference_mask)
        self.frame_offset += latents.shape[2]
        self.finished = latents.shape[2] < self.frames
        return prediction
