"""Practical-RIFE 4.25 loading and exact-timestamp streaming interpolation."""

from contextlib import nullcontext
from fractions import Fraction
import importlib.util
from math import exp
from pathlib import Path
import sys
import time
import types

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .streaming_io import ReadyCudaFrame


def rate(value):
    result = value if isinstance(value, Fraction) else Fraction(str(value)).limit_denominator(1000000)
    if result <= 0:
        raise ValueError('FPS must be positive')
    return result


def interpolated_frame_count(frame_count, input_fps, target_fps):
    if frame_count < 1 or rate(target_fps) <= rate(input_fps):
        raise ValueError('Need source frames and an increased target FPS')
    count = frame_count * rate(target_fps) / rate(input_fps)
    return -(-count.numerator // count.denominator)


def _scene_ssim_window(size, channels, device):
    half_size = size // 2
    gaussian = torch.tensor([exp(-offset ** 2 / 4.5) for offset in range(-half_size, size - half_size)])
    gaussian /= gaussian.sum()
    spatial = torch.outer(gaussian, gaussian)
    window = spatial[:, :, None] * gaussian
    return window.expand(1, channels, size, size, size).contiguous().to(device)


def _scene_ssim(first, second, *, window=None, val_range=1):
    """SSIM for normalized RGB previews, with RGB treated as depth."""
    if window is None:
        size = min(11, first.shape[-2], first.shape[-1])
        window = _scene_ssim_window(size, 1, first.device)

    def local_mean(image):
        return F.conv3d(F.pad(image.unsqueeze(1), (5,) * 6, mode="replicate"), window)

    mean_first = local_mean(first)
    mean_second = local_mean(second)
    mean_first_squared = mean_first.pow(2)
    mean_second_squared = mean_second.pow(2)
    mean_product = mean_first * mean_second
    variance_first = local_mean(first * first) - mean_first_squared
    variance_second = local_mean(second * second) - mean_second_squared
    covariance = local_mean(first * second) - mean_product
    c1 = (0.01 * val_range) ** 2
    c2 = (0.03 * val_range) ** 2
    numerator = (2 * mean_product + c1) * (2 * covariance + c2)
    denominator = (mean_first_squared + mean_second_squared + c1) * (variance_first + variance_second + c2)
    return (numerator / denominator).mean()


def load_rife425(code_dir, eccv_code_dir, checkpoint):
    """IFNet_HDv3.py must accompany the official checkpoint in its directory."""
    checkpoint = Path(checkpoint)
    sys.path.insert(0, str(eccv_code_dir))
    spec = importlib.util.spec_from_file_location(
        'streaming_official_rife425', checkpoint.parent / 'IFNet_HDv3.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    network = module.IFNet().eval().requires_grad_(False)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    excluded = [k for k in state if k.startswith(('teacher.', 'caltime.'))]
    network.load_state_dict({k: v for k, v in state.items() if k not in excluded}, strict=True)
    network.cuda()
    print(f'Official RIFE 4.25: strict load; excluded {len(excluded)} training-only keys', flush=True)
    similarity, make_scene_window = _scene_ssim, _scene_ssim_window
    if code_dir is not None:
        code_dir = Path(code_dir)
        for name, directory in (
            ('video_superres', code_dir / 'video_superres'),
            ('video_superres.compute', code_dir / 'video_superres/compute'),
        ):
            if name not in sys.modules:
                package = types.ModuleType(name)
                package.__path__ = [str(directory)]
                sys.modules[name] = package
        from video_superres.compute.quality import ssim_matlab as similarity, _ssim_window as make_scene_window
    scene_windows = {}

    class Adapter:
        device = next(network.parameters()).device

        def _inference(self, a, b, timestep):
            return network(torch.cat((a, b), 1), timestep=timestep,
                           scale_list=[16, 8, 4, 2, 1])[2][-1]

        def _features(self, image):
            return network.encode(image[:, :3])

        def _scene_similarity(self, a, b):
            # Uploaded uint8 RGB /255 and zero padding are always in [0,1].
            # Keep the original SSIM arithmetic; avoid per-pair range detection
            # and reconstruction/upload of the same window constant.
            key = (a.device, a.shape[-2], a.shape[-1])
            if key not in scene_windows:
                scene_windows[key] = make_scene_window(min(11, a.shape[-2], a.shape[-1]), 1, a.device)
            return similarity(a, b, window=scene_windows[key], val_range=1)

        def _inference_batch(self, a, b, timesteps, features=None):
            count = len(timesteps)
            images = torch.cat((a.expand(count, -1, -1, -1), b.expand(count, -1, -1, -1)), 1)
            times = torch.tensor(timesteps, device=a.device, dtype=a.dtype).view(count, 1, 1, 1)
            original = network.encode.forward
            cached = None
            if features is not None:
                cached = iter(feature.expand(count, -1, -1, -1).contiguous() for feature in features)
                def prepared_features(image):
                    feature = next(cached)
                    if feature.shape[0] != image.shape[0]:
                        raise RuntimeError('RIFE cached feature batch mismatch')
                    return feature
                # Only the single RIFE producer owns this model. Keep upstream
                # IFNet arithmetic and checkpoint names intact.
                network.encode.forward = prepared_features
            try:
                result = network(images, timestep=times, scale_list=[16, 8, 4, 2, 1])[2][-1]
                if cached is not None and next(cached, None) is not None:
                    raise RuntimeError('Official RIFE did not consume both cached image features')
                return result
            finally:
                network.encode.forward = original

    return Adapter(), similarity, 'official_practical_rife_4.25'


def stream_interpolated_frames(frames, frame_count, input_fps, target_fps,
                               model, similarity_fn, batch_size=1, prefetch=0,
                               stats=None, scene_cut_threshold=0.6,
                               pair_batch_size=1, cache_features=False, async_output=False,
                               pair_window=0, emit_first_frame=True):
    """Yield PIL RGB frames at j/target_fps, using direct fractional timesteps.

batch_size is accepted for compatibility. The default processes one pair at a
time; pair_window selects bounded multi-pair scheduling with immediate t=0
output by default (emit_first_frame=False restores buffered t=0). Scene cuts hold the
left frame until the next source timestamp.
"""
    if prefetch:
        raise ValueError('Use the enclosing pipeline bounded output prefetch')
    if pair_window:
        yield from _stream_windowed_pairs(frames, frame_count, input_fps, target_fps, model, similarity_fn,
                                 {} if stats is None else stats, scene_cut_threshold,
                                 pair_batch_size=pair_batch_size, pair_window=pair_window,
                                 cache_features=cache_features, async_output=async_output,
                                 emit_first_frame=emit_first_frame)
        return
    if pair_batch_size != 1 or cache_features or async_output:
        yield from _stream_fast_pairs(frames, frame_count, input_fps, target_fps, model, similarity_fn,
                                 {} if stats is None else stats, scene_cut_threshold,
                                 pair_batch_size, cache_features, async_output)
        return
    total = interpolated_frame_count(frame_count, input_fps, target_fps)
    ratio = rate(input_fps) / rate(target_fps)
    stats = {} if stats is None else stats
    stats.update(input_frames=0, output_frames=0, generated_frames=0,
                 source_aligned_frames=0, tail_hold_frames=0, scene_cut_pairs=0,
                 scene_cut_hold_frames=0, max_pair_buffer_frames=2,
                 schedule='exact_rational_cfr', scene_cut_threshold=scene_cut_threshold,
                 inference_batch_size=1, model_timesteps=[])
    source = iter(frames)
    timesteps = set()
    j = 0
    try:
        try:
            previous = next(source)
        except StopIteration:
            raise ValueError('Source has fewer frames than declared') from None
        tensor_frames = isinstance(previous, torch.Tensor)
        if tensor_frames:
            if previous.dtype != torch.uint8 or previous.ndim != 3 or previous.shape[0] != 3:
                raise ValueError('Tensor frames must be uint8 CHW RGB')
            height, width = previous.shape[1:]
        else:
            width, height = previous.size
        padding = (0, (-width) % 128, 0, (-height) % 128)

        def upload(frame):
            if tensor_frames:
                if not isinstance(frame, torch.Tensor) or frame.dtype != torch.uint8 or tuple(frame.shape) != (3, height, width):
                    raise ValueError('Tensor frame format changed')
                return F.pad(frame.unsqueeze(0).to(model.device).float() / 255, padding)
            if frame.size != (width, height):
                raise ValueError('Source frame dimensions changed')
            tensor = torch.from_numpy(np.array(frame.convert('RGB'))).permute(2, 0, 1)
            return F.pad(tensor.unsqueeze(0).to(model.device).float() / 255, padding)

        stats['input_frames'] = 1
        # inference_mode must be entered in this generator's producer thread.
        with torch.inference_mode():
            a = upload(previous)
            for i in range(frame_count - 1):
                try:
                    current = next(source)
                except StopIteration:
                    raise ValueError('Source has fewer frames than declared') from None
                stats['input_frames'] += 1
                b = upload(current)
                previews = F.interpolate(torch.cat((a, b)), (32, 32), mode='bilinear', align_corners=False)
                score = float(similarity_fn(previews[:1], previews[1:]).mean())
                cut = score < scene_cut_threshold
                stats['scene_cut_pairs'] += int(cut)
                while j < total and j * ratio < i + 1:
                    fraction = j * ratio - i
                    if fraction == 0:
                        result = previous
                        stats['source_aligned_frames'] += 1
                    elif cut:
                        result = previous
                        stats['scene_cut_hold_frames'] += 1
                    else:
                        prediction = model._inference(a, b, float(fraction))
                        if not torch.isfinite(prediction).all():
                            raise RuntimeError('Nonfinite RIFE prediction')
                        pixels = prediction[0, :, :height, :width].clamp(0, 1).mul(255).round().byte()
                        if tensor_frames:
                            result = pixels.contiguous()
                            if result.device.type == 'cuda':
                                torch.cuda.synchronize(result.device)
                        else:
                            result = Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())
                        stats['generated_frames'] += 1
                        timesteps.add(str(fraction))
                        del prediction, pixels
                    j += 1
                    stats['output_frames'] = j
                    yield result
                previous, a = current, b
            while j < total:
                key = 'source_aligned_frames' if j * ratio == frame_count - 1 else 'tail_hold_frames'
                stats[key] += 1
                j += 1
                stats['output_frames'] = j
                yield previous
        if next(source, None) is not None:
            raise ValueError('Source has more frames than declared')
        stats['model_timesteps'] = sorted(timesteps, key=Fraction)
        assert j == total
    finally:
        if hasattr(source, 'close'):
            source.close()


def _stream_fast_pairs(frames, frame_count, input_fps, target_fps, model, similarity_fn,
                  stats, scene_cut_threshold, pair_batch_size=2,
                  cache_features=False, async_output=False):
    """Batch timesteps within one source pair and reuse image features."""
    if pair_batch_size < 1:
        raise ValueError('RIFE timestep batch must be positive')
    total = interpolated_frame_count(frame_count, input_fps, target_fps)
    ratio = rate(input_fps) / rate(target_fps)
    stats.update(input_frames=0, output_frames=0, generated_frames=0, source_aligned_frames=0,
                 tail_hold_frames=0, scene_cut_pairs=0, scene_cut_hold_frames=0,
                 max_pair_buffer_frames=2, schedule='exact_rational_cfr',
                 scene_cut_threshold=scene_cut_threshold, inference_batch_size=0,
                 requested_timestep_batch_size=pair_batch_size, inference_calls=0,
                 feature_extractions=0, feature_reuse=cache_features, async_output=async_output,
                 scene_decision_host_seconds=0.0, finite_check_host_seconds=0.0,
                 model_timesteps=[])
    source = iter(frames); j = 0; timesteps = set(); previous_features = None
    try:
        previous = next(source)
        tensor_frames = isinstance(previous, torch.Tensor)
        if async_output and not tensor_frames:
            raise ValueError('Asynchronous RIFE output requires tensor SR frames')
        if tensor_frames:
            if previous.dtype != torch.uint8 or previous.ndim != 3 or previous.shape[0] != 3:
                raise ValueError('Tensor frames must be uint8 CHW RGB')
            height, width = previous.shape[1:]
        else:
            width, height = previous.size
        padding = (0, (-width) % 128, 0, (-height) % 128)

        def upload(frame):
            if tensor_frames:
                if frame.dtype != torch.uint8 or tuple(frame.shape) != (3, height, width):
                    raise ValueError('Tensor frame format changed')
                return F.pad(frame.unsqueeze(0).to(model.device).float() / 255, padding)
            if frame.size != (width, height):
                raise ValueError('Source frame dimensions changed')
            value = torch.from_numpy(np.array(frame.convert('RGB'))).permute(2, 0, 1)
            return F.pad(value.unsqueeze(0).to(model.device).float() / 255, padding)

        def source_output(frame):
            # The SR producer synchronizes before publishing its uint8 tensors.
            return ReadyCudaFrame(frame) if async_output else frame

        with torch.cuda.device(model.device), torch.inference_mode():
            a = upload(previous); stats['input_frames'] = 1
            for index in range(frame_count - 1):
                try:
                    current = next(source)
                except StopIteration:
                    raise ValueError('Source has fewer frames than declared') from None
                stats['input_frames'] += 1
                b = upload(current)
                previews = F.interpolate(torch.cat((a, b)), (32, 32), mode='bilinear', align_corners=False)
                decision_started = time.perf_counter()
                cut = float(similarity_fn(previews[:1], previews[1:]).mean()) < scene_cut_threshold
                stats['scene_decision_host_seconds'] += time.perf_counter() - decision_started
                stats['scene_cut_pairs'] += int(cut)
                entries = []
                while j < total and j * ratio < index + 1:
                    entries.append(j * ratio - index); j += 1
                fractions = [fraction for fraction in entries if fraction and not cut]
                features = None; current_features = None
                if cache_features and fractions:
                    if previous_features is None:
                        previous_features = model._features(a); stats['feature_extractions'] += 1
                    current_features = model._features(b); stats['feature_extractions'] += 1
                    features = (previous_features, current_features)
                predictions = {}
                for start in range(0, len(fractions), pair_batch_size):
                    selected = fractions[start:start + pair_batch_size]
                    if len(selected) == 1 and features is None:
                        prediction = model._inference(a, b, float(selected[0]))
                    else:
                        prediction = model._inference_batch(a, b, list(map(float, selected)), features)
                    check_started = time.perf_counter()
                    finite = bool(torch.isfinite(prediction).all())
                    stats['finite_check_host_seconds'] += time.perf_counter() - check_started
                    if not finite:
                        raise RuntimeError('Nonfinite RIFE prediction')
                    pixels = prediction[:, :, :height, :width].clamp(0, 1).mul(255).round().byte()
                    event = None
                    if tensor_frames:
                        pixels = pixels.contiguous()
                        if async_output:
                            event = torch.cuda.Event(); event.record(torch.cuda.current_stream(model.device))
                        else:
                            torch.cuda.synchronize(model.device)
                    for batch_index, fraction in enumerate(selected):
                        if tensor_frames:
                            value = pixels[batch_index]
                            predictions[fraction] = ReadyCudaFrame(value, event) if async_output else value
                        else:
                            predictions[fraction] = Image.fromarray(pixels[batch_index].permute(1, 2, 0).cpu().numpy())
                        timesteps.add(str(fraction))
                    stats['inference_calls'] += 1
                    stats['inference_batch_size'] = max(stats['inference_batch_size'], len(selected))
                    del prediction, pixels
                for fraction in entries:
                    if fraction == 0:
                        result = source_output(previous); stats['source_aligned_frames'] += 1
                    elif cut:
                        result = source_output(previous); stats['scene_cut_hold_frames'] += 1
                    else:
                        result = predictions.pop(fraction); stats['generated_frames'] += 1
                    stats['output_frames'] += 1
                    yield result
                previous, a, previous_features = current, b, current_features
            while j < total:
                key = 'source_aligned_frames' if j * ratio == frame_count - 1 else 'tail_hold_frames'
                stats[key] += 1; j += 1; stats['output_frames'] += 1
                yield source_output(previous)
        if next(source, None) is not None:
            raise ValueError('Source has more frames than declared')
        stats['model_timesteps'] = sorted(timesteps, key=Fraction)
        assert j == stats['output_frames'] == total
    finally:
        if hasattr(source, 'close'):
            source.close()


def _stream_windowed_pairs(frames, frame_count, input_fps, target_fps, model, similarity_fn,
                  stats, scene_cut_threshold, pair_batch_size=2, pair_window=1,
                  cache_features=True, async_output=False,
                  emit_first_frame=True):
    """Batch multiple adjacent pairs on the same exact-CFR timeline."""
    if pair_window < 1 or pair_batch_size < 1:
        raise ValueError('RIFE pair window and timestep batch must be positive')
    total = interpolated_frame_count(frame_count, input_fps, target_fps)
    ratio = rate(input_fps) / rate(target_fps)
    device = torch.device(model.device)
    stats.update(input_frames=0, output_frames=0, generated_frames=0, source_aligned_frames=0,
                 tail_hold_frames=0, scene_cut_pairs=0, scene_cut_hold_frames=0,
                 max_pair_buffer_frames=pair_window + 1, schedule='windowed_exact_rational_cfr',
                 inference_batch_size=0, requested_timestep_batch_size=pair_batch_size,
                 pair_window=pair_window, inference_calls=0, feature_extractions=0,
                 feature_reuse=cache_features, async_output=async_output, model_timesteps=[],
                 scene_decision_host_seconds=0.0, finite_check_host_seconds=0.0,
                 scene_decision_batches=0, finite_check_batches=0,
                 cached_scene_window=hasattr(model, '_scene_similarity'),
                 immediate_first_frame=emit_first_frame)
    source = iter(frames)
    j, index, timesteps, previous_features = 0, 0, set(), None
    context = torch.cuda.device(device) if device.type == 'cuda' else nullcontext()
    try:
        try:
            previous = next(source)
        except StopIteration:
            raise ValueError('Source has fewer frames than declared') from None
        tensor_frames = isinstance(previous, torch.Tensor)
        if async_output and not tensor_frames:
            raise ValueError('Asynchronous RIFE output requires tensor frames')
        if tensor_frames:
            if previous.dtype != torch.uint8 or previous.ndim != 3 or previous.shape[0] != 3:
                raise ValueError('Tensor frames must be uint8 CHW RGB')
            height, width = previous.shape[1:]
        else:
            width, height = previous.size
        padding = (0, (-width) % 128, 0, (-height) % 128)

        def upload(frame):
            if tensor_frames:
                if frame.dtype != torch.uint8 or tuple(frame.shape) != (3, height, width):
                    raise ValueError('Source tensor format changed')
                tensor = frame
            else:
                if frame.size != (width, height):
                    raise ValueError('Source frame size changed')
                tensor = torch.from_numpy(np.array(frame.convert('RGB'))).permute(2, 0, 1)
            return F.pad(tensor.unsqueeze(0).to(device).float() / 255, padding)

        def source_output(frame):
            return ReadyCudaFrame(frame) if async_output else frame

        stats['input_frames'] = 1
        if emit_first_frame:
            # t=0 is the source frame: no future frame, scene decision, upload
            # or RIFE prediction is needed. Subsequent windows keep the same
            # jobs/batches, starting output at j=1 to avoid duplicating t=0.
            # CUDA source tensors must be ready when published by the producer.
            j = 1
            stats['source_aligned_frames'] = 1
            stats['output_frames'] = 1
            yield source_output(previous)

        with context, torch.inference_mode():
            a = upload(previous)
            preview = F.interpolate(a, (32, 32), mode='bilinear', align_corners=False)
            while index < frame_count - 1:
                count = min(pair_window, frame_count - 1 - index)
                raw, images, previews = [previous], [a], [preview]
                for _ in range(count):
                    try:
                        current = next(source)
                    except StopIteration:
                        raise ValueError('Source has fewer frames than declared') from None
                    raw.append(current)
                    b = upload(current)
                    images.append(b)
                    previews.append(F.interpolate(b, (32, 32), mode='bilinear', align_corners=False))
                    stats['input_frames'] += 1
                decision_started = time.perf_counter()
                similarity = getattr(model, '_scene_similarity', similarity_fn)
                scores = torch.stack([similarity(previews[p], previews[p+1]).mean() for p in range(count)])
                cuts = (scores < scene_cut_threshold).cpu().tolist()
                stats['scene_decision_host_seconds'] += time.perf_counter() - decision_started
                stats['scene_decision_batches'] += 1
                stats['scene_cut_pairs'] += sum(cuts)
                all_entries, jobs = [], []
                for p in range(count):
                    entries = []
                    while j < total and j * ratio < index + p + 1:
                        entries.append(j * ratio - index - p)
                        j += 1
                    all_entries.append(entries)
                    fractions = [fraction for fraction in entries if fraction and not cuts[p]]
                    current_features, features = None, None
                    if cache_features and fractions:
                        if previous_features is None:
                            previous_features = model._features(images[p])
                            stats['feature_extractions'] += 1
                        current_features = model._features(images[p+1])
                        stats['feature_extractions'] += 1
                        features = (previous_features, current_features)
                    jobs.extend((p, fraction, features) for fraction in fractions)
                    previous_features = current_features
                predictions, finite_checks = {}, []
                batch_limit = pair_window * pair_batch_size
                for start in range(0, len(jobs), batch_limit):
                    selected = jobs[start:start + batch_limit]
                    first = torch.cat([images[p] for p, _, _ in selected])
                    second = torch.cat([images[p+1] for p, _, _ in selected])
                    features = None
                    if cache_features:
                        features = tuple(torch.cat([feature[k] for _, _, feature in selected]) for k in [0, 1])
                    prediction = model._inference_batch(first, second, [float(t) for _, t, _ in selected], features)
                    finite_checks.append(torch.isfinite(prediction).all())
                    pixels = prediction[:, :, :height, :width].clamp(0, 1).mul(255).round().byte().contiguous()
                    event = None
                    if tensor_frames and async_output and device.type == 'cuda':
                        event = torch.cuda.Event()
                        event.record(torch.cuda.current_stream(device))
                    for k, (p, fraction, _) in enumerate(selected):
                        value = pixels[k]
                        if not tensor_frames:
                            value = Image.fromarray(value.permute(1, 2, 0).cpu().numpy())
                        elif async_output:
                            value = ReadyCudaFrame(value, event)
                        predictions[p, fraction] = value
                        timesteps.add(str(fraction))
                    stats['inference_calls'] += 1
                    stats['inference_batch_size'] = max(stats['inference_batch_size'], len(selected))
                if finite_checks:
                    check_started = time.perf_counter()
                    finite = bool(torch.stack(finite_checks).all())
                    stats['finite_check_host_seconds'] += time.perf_counter() - check_started
                    stats['finite_check_batches'] += 1
                    if not finite:
                        raise RuntimeError('Nonfinite RIFE prediction')
                for p, entries in enumerate(all_entries):
                    for fraction in entries:
                        if fraction == 0:
                            result = source_output(raw[p])
                            stats['source_aligned_frames'] += 1
                        elif cuts[p]:
                            result = source_output(raw[p])
                            stats['scene_cut_hold_frames'] += 1
                        else:
                            result = predictions.pop((p, fraction))
                            stats['generated_frames'] += 1
                        stats['output_frames'] += 1
                        yield result
                index += count
                previous, a, preview = raw[-1], images[-1], previews[-1]
            while j < total:
                key = 'source_aligned_frames' if j * ratio == frame_count - 1 else 'tail_hold_frames'
                stats[key] += 1
                stats['output_frames'] += 1
                j += 1
                yield source_output(previous)
        if next(source, None) is not None:
            raise ValueError('Source has more frames than declared')
        stats['model_timesteps'] = sorted(timesteps, key=Fraction)
        assert j == stats['output_frames'] == total
    finally:
        if hasattr(source, 'close'):
            source.close()
