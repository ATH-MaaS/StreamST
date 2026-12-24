"""Bounded raw-frame H2D and Pillow-compatible RGB8 bilinear resize on CUDA.

The two integer separable passes retain Pillow's 22-bit coefficient rounding
and its intermediate RGB8 rounding (including antialiased downsampling).
Coefficient convention: https://github.com/python-pillow/Pillow/blob/main/src/libImaging/Resample.c
This is deliberately different from floating-point F.interpolate.
"""
from dataclasses import dataclass
import math
import time

import numpy as np
import torch
import triton
import triton.language as tl


def bilinear_coefficients(input_size, output_size):
    if min(input_size, output_size) < 1:
        raise ValueError('Resize dimensions must be positive')
    scale = input_size / output_size
    support = max(1.0, scale)
    taps = math.ceil(support) * 2 + 1
    bounds = np.zeros((output_size, 2), dtype=np.int32)
    weights = np.zeros((output_size, taps), dtype=np.int32)
    for out in range(output_size):
        center = (out + 0.5) * scale
        first = max(0, int(center - support + 0.5))
        last = min(input_size, int(center + support + 0.5))
        values = [max(0., 1. - abs((src - center + 0.5) / support)) for src in range(first, last)]
        total = sum(values)
        bounds[out] = first, last - first
        weights[out, :len(values)] = [int(0.5 + v / total * (1 << 22)) for v in values]
    return bounds, weights


@triton.jit
def _horizontal(S, D, Bounds, Weights, N: tl.constexpr, IH: tl.constexpr,
                IW: tl.constexpr, OW: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < N * IH * OW * 3
    channel = index % 3
    x = index // 3 % OW
    row = index // (3 * OW)
    start = tl.load(Bounds + 2 * x, mask, other=0)
    count = tl.load(Bounds + 2 * x + 1, mask, other=0)
    acc = tl.full((BLOCK,), 1 << 21, tl.int32)
    for tap in range(K):
        value = tl.load(S + (row * IW + start + tap) * 3 + channel,
                        mask & (tap < count), other=0).to(tl.int32)
        weight = tl.load(Weights + x * K + tap, mask, other=0)
        acc += value * weight
    tl.store(D + index, tl.minimum(255, tl.maximum(0, acc >> 22)).to(tl.uint8), mask)


@triton.jit
def _vertical(S, D, Bounds, Weights, N: tl.constexpr, IH: tl.constexpr,
              OW: tl.constexpr, OH: tl.constexpr, PW: tl.constexpr, PH: tl.constexpr,
              K: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N * PH * PW * 3
    channel = index % 3
    x = index // 3 % PW
    y = index // (3 * PW) % PH
    frame = index // (3 * PW * PH)
    mask = valid & (x < OW) & (y < OH)
    start = tl.load(Bounds + 2 * y, mask, other=0)
    count = tl.load(Bounds + 2 * y + 1, mask, other=0)
    acc = tl.full((BLOCK,), 1 << 21, tl.int32)
    for tap in range(K):
        value = tl.load(S + ((frame * IH + start + tap) * OW + x) * 3 + channel,
                        mask & (tap < count), other=0).to(tl.int32)
        weight = tl.load(Weights + y * K + tap, mask, other=0)
        acc += value * weight
    result = tl.where(mask, tl.minimum(255, tl.maximum(0, acc >> 22)), 0)
    tl.store(D + index, result.to(tl.uint8), valid)


class PillowBilinearCUDA:
    def __init__(self, device):
        self.device = torch.device(device)
        self.coefficients = {}

    def _coefficients(self, source, target):
        key = source, target
        if key not in self.coefficients:
            bounds, weights = bilinear_coefficients(source, target)
            self.coefficients[key] = (torch.from_numpy(bounds).to(self.device),
                                      torch.from_numpy(weights).to(self.device))
        return self.coefficients[key]

    def __call__(self, pixels, crop_size, canvas_size):
        if pixels.dtype != torch.uint8 or pixels.ndim != 4 or pixels.shape[-1] != 3 or not pixels.is_contiguous():
            raise ValueError('Expected contiguous CUDA RGB8 [T,H,W,3]')
        if pixels.device != self.device:
            raise ValueError('Unexpected resize device')
        n, ih, iw, _ = pixels.shape
        ow, oh = crop_size
        pw, ph = canvas_size
        if min(ow, oh) < 1 or ow > pw or oh > ph:
            raise ValueError('Canvas must contain the positive resized image')
        bx, wx = self._coefficients(iw, ow)
        by, wy = self._coefficients(ih, oh)
        # Pillow skips an axis when its source and destination sizes match.
        if iw == ow:
            intermediate = pixels
        else:
            intermediate = torch.empty((n, ih, ow, 3), dtype=torch.uint8, device=self.device)
            _horizontal[(triton.cdiv(intermediate.numel(), 256),)](
                pixels, intermediate, bx, wx, n, ih, iw, ow, wx.shape[1], 256)
        output = torch.empty((n, ph, pw, 3), dtype=torch.uint8, device=self.device)
        _vertical[(triton.cdiv(output.numel(), 256),)](
            intermediate, output, by, wy, n, ih, ow, oh, pw, ph, wy.shape[1], 256)
        return output


@dataclass
class DeviceVideoBatch:
    pixels: torch.Tensor
    ready: torch.cuda.Event
    host: torch.Tensor


@dataclass
class DeviceVideoFrame:
    batch: DeviceVideoBatch
    index: int


def device_pixels(frames, device):
    first = frames[0]
    batch = first.batch
    if len(frames) != batch.pixels.shape[0] or any(f.batch is not batch or f.index != i for i, f in enumerate(frames)):
        raise ValueError('GPU-prepared input must be consumed in its original causal blocks')
    if batch.pixels.device != torch.device(device):
        raise ValueError('GPU input and encoder devices must match')
    stream = torch.cuda.current_stream(device)
    stream.wait_event(batch.ready)
    batch.pixels.record_stream(stream)
    return batch.pixels.permute(3, 0, 1, 2).unsqueeze(0)


def device_video_tensor(frames, device, dtype):
    """Match BasePipeline.preprocess_video arithmetic on prepared RGB8 blocks."""
    return device_pixels(frames, device).to(dtype=dtype).mul(2.0 / 255).sub(1)


def gpu_prepared_video_frames(source, frame_count, padded_count, latent_block_frames,
                              crop_size, canvas_size, timings, device,
                              include_source=False, on_frame=None):
    """Called in the bounded prefetch worker; main thread waits via CUDA event.

    Each queued frame retains its whole batch and pinned host memory. With a
    frame queue of Q, at most Q + one producer block + one consumer block are
    retained. No whole-video GPU buffer or future read beyond this bound.
    """
    if frame_count < 1 or padded_count < frame_count or (padded_count - 1) % 4:
        raise ValueError('Expected positive input and a causal 1+4n padded length')
    latent_count = (padded_count - 1) // 4 + 1
    if latent_block_frames < 1:
        raise ValueError('Latent block size must be positive')
    with torch.cuda.device(device), torch.inference_mode():
        transfer = torch.cuda.Stream(device=device)
        resize = PillowBilinearCUDA(device)
        index = 0
        # Local references protect pinned buffers if a consumer exits early.
        outstanding = []
        try:
            for start in range(0, latent_count, latent_block_frames):
                frames_in_block = 4 * min(latent_block_frames, latent_count - start) - (3 if start == 0 else 0)
                raw = []
                stamp = time.perf_counter()
                for _ in range(frames_in_block):
                    frame = source[min(index, frame_count - 1)]
                    if on_frame is not None and index < frame_count:
                        on_frame(index, frame)
                    raw.append(frame)
                    index += 1
                timings['input_read_seconds'] += time.perf_counter() - stamp
                stamp = time.perf_counter()
                array = np.stack([np.asarray(frame.convert('RGB'), dtype=np.uint8) for frame in raw])
                host = torch.from_numpy(array).pin_memory()
                with torch.cuda.stream(transfer):
                    uploaded = host.to(device, non_blocking=True)
                    pixels = resize(uploaded, crop_size, canvas_size)
                    ready = torch.cuda.Event()
                    ready.record(transfer)
                batch = DeviceVideoBatch(pixels, ready, host)
                outstanding = [(event, buffer) for event, buffer in outstanding if not event.query()]
                outstanding.append((ready, host))
                timings['gpu_input_cpu_enqueue_seconds'] = timings.get('gpu_input_cpu_enqueue_seconds', 0.) + time.perf_counter() - stamp
                timings['gpu_input_upload_bytes'] = timings.get('gpu_input_upload_bytes', 0) + host.numel()
                for offset, original in enumerate(raw):
                    prepared = DeviceVideoFrame(batch, offset)
                    yield (prepared, original) if include_source else prepared
        finally:
            # Ensure pinned buffers and pending kernels survive cancellation.
            transfer.synchronize()
