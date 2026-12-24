from .wan_reference_memory import reference_layout, latest_reference_attention
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional
from einops import rearrange

try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

try:
    from sageattention import sageattn
    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False
    
    
def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int):
    if FLASH_ATTN_3_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn_interface.flash_attn_func(q, k, v)
        if isinstance(x,tuple):
            x = x[0]
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_2_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn.flash_attn_func(q, k, v)
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif SAGE_ATTN_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = sageattn(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    else:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    return x


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return (x * (1 + scale) + shift)


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(position.type(torch.float64), torch.pow(
        10000, -torch.arange(dim//2, dtype=torch.float64, device=position.device).div(dim//2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 3d rope precompute
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    # 1d rope precompute
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)
                   [: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def rope_apply(x, freqs, num_heads):
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    x_out = torch.view_as_complex(x.to(torch.float64).reshape(
        x.shape[0], x.shape[1], x.shape[2], -1, 2))
    freqs = freqs.to(torch.complex64) if freqs.device.type == "npu" else freqs
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        # FlashAttention expects matching low-precision q, k and v.
        return self.norm(x.float()).to(dtype) * self.weight.to(dtype)


class AttentionModule(nn.Module):
    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads
        
    def forward(self, q, k, v):
        x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads)
        return x


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        
        self.attn = AttentionModule(self.num_heads)

    def forward(self, x, freqs, block_size_tokens=0, kv_cache=None, history_tokens=0, reference_tokens=0, reference_positions=None, spatial_tokens=0):
        from .wan_inference_runtime import packed_projection
        projected = packed_projection(self, ('q', 'k', 'v'), x)
        q, k, v = projected if projected is not None else (self.q(x), self.k(x), self.v(x))
        q, k = self.norm_q(q), self.norm_k(k)
        q = rope_apply(q, freqs, self.num_heads)
        k = rope_apply(k, freqs, self.num_heads)
        if reference_positions is not None:
            if kv_cache is not None and self.training:
                raise ValueError("Reference KV caching requires eval mode.")
            return self.o(latest_reference_attention(self.attn, q, k, v, block_size_tokens,
                          history_tokens, reference_positions, spatial_tokens, kv_cache))
        if kv_cache is not None:
            if not block_size_tokens or self.training or torch.is_grad_enabled():
                raise ValueError("KV caching requires block-causal attention in eval/no_grad mode.")
            if q.shape[1] > block_size_tokens:
                raise ValueError("A cached call must contain at most one temporal block.")
            if "k" in kv_cache:
                if kv_cache.get("finished", False):
                    raise ValueError("Cannot append after a partial final block; start a new cache.")
                k = torch.cat([kv_cache["k"].to(k.device), k], dim=1)
                v = torch.cat([kv_cache["v"].to(v.device), v], dim=1)
            x = self.attn(q, k, v)
            cache_device = kv_cache.get("cache_device")
            if cache_device is None:
                cache_device = "cpu" if kv_cache.get("offload_cpu", False) else k.device
            history_tokens = kv_cache.get("history_tokens")
            if history_tokens is not None:
                # Clone: a sliced view would retain the full concatenated allocation.
                # Keep a fixed prefix plus the rolling tail, without duplicate tokens.
                # Cached keys already carry their original absolute RoPE positions.
                tail_start = max(reference_tokens, k.shape[1] - history_tokens)
                if reference_tokens:
                    k = torch.cat([k[:, :reference_tokens], k[:, tail_start:]], dim=1)
                    v = torch.cat([v[:, :reference_tokens], v[:, tail_start:]], dim=1)
                else:
                    k = k[:, -history_tokens:].clone()
                    v = v[:, -history_tokens:].clone()
            kv_cache.update(k=k.to(cache_device), v=v.to(cache_device),
                            finished=q.shape[1] < block_size_tokens)
        elif block_size_tokens:
            # Each query block attends to complete current/past blocks. This
            # retains FlashAttention without allocating a quadratic mask.
            outputs = []
            for start in range(0, q.shape[1], block_size_tokens):
                left = max(0, start - history_tokens) if history_tokens else 0
                end = min(start + block_size_tokens, q.shape[1])
                # Prefix ends before the local window: union, never duplicate.
                prefix_end = min(reference_tokens, left)
                keys, values = k[:, left:end], v[:, left:end]
                if prefix_end:
                    keys = torch.cat([k[:, :prefix_end], keys], dim=1)
                    values = torch.cat([v[:, :prefix_end], values], dim=1)
                outputs.append(self.attn(q[:, start:end], keys, values))
            x = torch.cat(outputs, dim=1)
        else:
            x = self.attn(q, k, v)
        return self.o(x)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, has_image_input: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.has_image_input = has_image_input
        if has_image_input:
            self.k_img = nn.Linear(dim, dim)
            self.v_img = nn.Linear(dim, dim)
            self.norm_k_img = RMSNorm(dim, eps=eps)
            
        self.attn = AttentionModule(self.num_heads)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        if self.has_image_input:
            img = y[:, :257]
            ctx = y[:, 257:]
        else:
            ctx = y
        q = self.norm_q(self.q(x))
        from .wan_inference_runtime import packed_projection
        projected = packed_projection(self, ('k', 'v'), ctx)
        k, v = projected if projected is not None else (self.k(ctx), self.v(ctx))
        k = self.norm_k(k)
        x = self.attn(q, k, v)
        if self.has_image_input:
            k_img = self.norm_k_img(self.k_img(img))
            v_img = self.v_img(img)
            y = flash_attention(q, k_img, v_img, num_heads=self.num_heads)
            x = x + y
        return self.o(x)


class GateModule(nn.Module):
    def __init__(self,):
        super().__init__()

    def forward(self, x, gate, residual):
        return x + gate * residual

class DiTBlock(nn.Module):
    def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(
            dim, num_heads, eps, has_image_input=has_image_input)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(
            approximate='tanh'), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = GateModule()

    def forward(self, x, context, t_mod, freqs, block_size_tokens=0, kv_cache=None, history_tokens=0, reference_tokens=0, reference_positions=None, spatial_tokens=0):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1
        # msa: multi-head self-attention  mlp: multi-layer perceptron
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2), scale_msa.squeeze(2), gate_msa.squeeze(2),
                shift_mlp.squeeze(2), scale_mlp.squeeze(2), gate_mlp.squeeze(2),
            )
        input_x = modulate(self.norm1(x), shift_msa, scale_msa)
        if block_size_tokens or kv_cache is not None:
            attended = self.self_attn(input_x, freqs, block_size_tokens, kv_cache, history_tokens, reference_tokens, reference_positions, spatial_tokens)
        else:
            attended = self.self_attn(input_x, freqs)
        x = self.gate(x, gate_msa, attended)
        x = x + self.cross_attn(self.norm3(x), context)
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = self.gate(x, gate_mlp, self.ffn(input_x))
        return x


class MLP(torch.nn.Module):
    def __init__(self, in_dim, out_dim, has_pos_emb=False):
        super().__init__()
        self.proj = torch.nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim)
        )
        self.has_pos_emb = has_pos_emb
        if has_pos_emb:
            self.emb_pos = torch.nn.Parameter(torch.zeros((1, 514, 1280)))

    def forward(self, x):
        if self.has_pos_emb:
            x = x + self.emb_pos.to(dtype=x.dtype, device=x.device)
        return self.proj(x)


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        if len(t_mod.shape) == 3:
            shift, scale = (self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device) + t_mod.unsqueeze(2)).chunk(2, dim=2)
            x = (self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2)))
        else:
            shift, scale = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(2, dim=1)
            x = (self.head(self.norm(x) * (1 + scale) + shift))
        return x


class WanModel(torch.nn.Module):

    _repeated_blocks = ["DiTBlock"]

    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        has_image_input: bool,
        has_image_pos_emb: bool = False,
        has_ref_conv: bool = False,
        seperated_timestep: bool = False,
        require_vae_embedding: bool = True,
        require_clip_embedding: bool = True,
        fuse_vae_embedding_in_latents: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.in_dim = in_dim
        self.freq_dim = freq_dim
        self.has_image_input = has_image_input
        self.patch_size = patch_size
        self.seperated_timestep = seperated_timestep
        self.require_vae_embedding = require_vae_embedding
        self.require_clip_embedding = require_clip_embedding
        self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents
        self.block_causal_frames = 0
        self.block_causal_history_frames = 0
        self.block_causal_reference_frames = 0
        self.block_causal_latest_reference = False

        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([
            DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps)
            for _ in range(num_layers)
        ])
        self.head = Head(dim, out_dim, patch_size, eps)
        head_dim = dim // num_heads

        self.freqs = precompute_freqs_cis_3d(head_dim)

        if has_image_input:
            self.img_emb = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
        if has_ref_conv:
            self.ref_conv = nn.Conv2d(16, dim, kernel_size=(2, 2), stride=(2, 2))
        self.has_image_pos_emb = has_image_pos_emb
        self.has_ref_conv = has_ref_conv
    def set_block_causal_attention(self, frames=0, history_frames=0, reference_frames=0, latest_reference=False):
        """Set block size and past-frame window; history_frames=0 keeps all history."""
        if isinstance(frames, bool) or not isinstance(frames, int) or frames < 0:
            raise ValueError("Block-causal frames must be a non-negative integer.")
        if frames and self.patch_size[0] != 1:
            raise ValueError("Block-causal attention currently requires temporal patch size 1.")
        if (isinstance(history_frames, bool) or not isinstance(history_frames, int)
                or history_frames < 0 or (history_frames and not frames)):
            raise ValueError("History frames must be a non-negative integer; positive history requires block-causal attention.")
        if (isinstance(reference_frames, bool) or not isinstance(reference_frames, int)
                or reference_frames < 0 or reference_frames > frames):
            raise ValueError("Pinned reference frames must be between 0 and the first block size.")
        if latest_reference and (not frames or reference_frames):
            raise ValueError("Latest-reference memory requires causal blocks and cannot be combined with a fixed prefix.")
        self.block_causal_latest_reference = bool(latest_reference)
        self.block_causal_reference_frames = reference_frames
        self.block_causal_frames = frames
        self.block_causal_history_frames = history_frames

    def _enable_sr_extra_conditioning(self, extra_channels):
        if self.in_dim != self.head.head.out_features // math.prod(self.patch_size):
            raise ValueError(
                "SR conditioning must be enabled on the original Wan DiT "
                f"input projection, got in_dim={self.in_dim}."
            )
        if extra_channels <= 0:
            raise ValueError(f"SR extra channels must be positive, got {extra_channels}.")
        original = self.patch_embedding
        expanded = nn.Conv3d(
            original.in_channels + extra_channels,
            original.out_channels,
            kernel_size=original.kernel_size,
            stride=original.stride,
            padding=original.padding,
            dilation=original.dilation,
            groups=original.groups,
            bias=original.bias is not None,
            padding_mode=original.padding_mode,
            device=original.weight.device,
            dtype=original.weight.dtype,
        )
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:, :original.in_channels].copy_(original.weight)
            if original.bias is not None:
                expanded.bias.copy_(original.bias)
        self.patch_embedding = expanded
        self.in_dim = expanded.in_channels

    def enable_sr_reference_conditioning(self):
        """Expand the input projection for the existing LR + reference path."""
        self._enable_sr_extra_conditioning(self.patch_embedding.in_channels)

    def enable_sr_residual_conditioning(self):
        """Expand the input projection for residual-state + LR + reference inputs."""
        self._enable_sr_extra_conditioning(self.patch_embedding.in_channels * 2)

    def patchify(self, x: torch.Tensor):
        return self.patch_embedding(x)

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(
            x, 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
            f=grid_size[0], h=grid_size[1], w=grid_size[2], 
            x=self.patch_size[0], y=self.patch_size[1], z=self.patch_size[2]
        )

    def forward(self,
                x: torch.Tensor,
                timestep: torch.Tensor,
                context: torch.Tensor,
                clip_feature: Optional[torch.Tensor] = None,
                y: Optional[torch.Tensor] = None,
                **kwargs,
                ):
        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep).to(x.dtype))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)
        
        if self.has_image_input:
            x = torch.cat([x, y], dim=1)  # (b, c_x + c_y, f, h, w)
            clip_embdding = self.img_emb(clip_feature)
            context = torch.cat([clip_embdding, context], dim=1)
        
        x = self.patchify(x)
        f, h, w = x.shape[2:]
        x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()
        block_size_tokens = self.block_causal_frames * h * w
        history_tokens = self.block_causal_history_frames * h * w
        reference_tokens = self.block_causal_reference_frames * h * w
        reference_positions = (reference_layout(kwargs.get("sr_reference_mask"), x.shape[0], f, h*w)
                               if self.block_causal_latest_reference else None)
        
        freqs = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

        for block in self.blocks:
            x = block(x, context, t_mod, freqs, block_size_tokens, None, history_tokens,
                      reference_tokens, reference_positions, h * w)

        x = self.head(x, t)
        x = self.unpatchify(x, (f, h, w))
        return x
