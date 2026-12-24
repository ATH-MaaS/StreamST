"""Video probing, preprocessing, bounded queues, and MP4 output."""

from concurrent.futures import CancelledError
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
from threading import Lock
import time

import imageio
import numpy as np
from PIL import Image
import torch


class VideoData:
    def __init__(self, video_file):
        self.reader = imageio.get_reader(video_file)
        self.length = None

    def set_length(self, length):
        self.length = length

    def __len__(self):
        return self.reader.count_frames() if self.length is None else self.length

    def __getitem__(self, index):
        return Image.fromarray(self.reader.get_data(index)).convert("RGB")

    def close(self):
        self.reader.close()


def probe_media(path):
    import av

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"Input has no video stream: {path}")
        video = container.streams.video[0]
        fps = video.average_rate or video.base_rate
        if fps is None or fps <= 0:
            raise ValueError(f"Invalid input frame rate: {path}")
        num_frames = video.frames or None
        # MP4 edit lists can hide frames still counted in the sample table.
        # Let VideoData count decoded frames when the reported total is too high.
        if num_frames and video.duration and video.time_base and video.average_rate:
            if num_frames > math.ceil(video.duration * video.time_base * video.average_rate):
                num_frames = None
        return {
            "fps": float(fps),
            "fps_exact": Fraction(fps),
            "num_frames": num_frames,
            "has_audio": bool(container.streams.audio),
            "width": video.width,
            "height": video.height,
            "codec": video.codec_context.name,
            "pix_fmt": video.pix_fmt,
        }


def probe_codec_iframe_indices(path, num_frames):
    """Read I frames in presentation order, matching the input decoder indices.

    PyAV returns frame types in the same presentation order as the model input.
    """
    import av
    indices = []
    frame_count = 0
    with av.open(str(path)) as container:
        if container.streams.video[0].codec_context.name in {"ffv1", "rawvideo"}:
            raise ValueError(
                "codec_iframe requires an inter-frame codec input. Re-encode the actual "
                "observations as libx264/yuv444p/CRF0 before selecting I frames."
            )
        for frame in container.decode(video=0):
            if frame_count >= num_frames:
                break
            if int(frame.pict_type) == 1:  # AV_PICTURE_TYPE_I
                indices.append(frame_count)
            frame_count += 1
    if frame_count < num_frames:
        raise ValueError(
            f"Decoded {frame_count} video frames, fewer than the "
            f"{num_frames} frames requested from {path}."
        )
    if not indices:
        raise ValueError(f"No codec I frames were found in {path}.")
    return indices


def mux_source_audio(video_path, source_path):
    """Mux the first source audio stream into an already encoded SR video."""
    from imageio_ffmpeg import get_ffmpeg_exe

    base, extension = os.path.splitext(video_path)
    copy_output = f"{base}.audio-copy-{os.getpid()}{extension}"
    aac_output = f"{base}.audio-aac-{os.getpid()}{extension}"
    common = [
        get_ffmpeg_exe(), "-y", "-v", "error",
        "-i", video_path,
        "-i", source_path,
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-c:v", "copy",
    ]
    try:
        copied = subprocess.run(common + ["-c:a", "copy", copy_output], capture_output=True, text=True)
        if copied.returncode == 0 and os.path.isfile(copy_output) and os.path.getsize(copy_output) > 0:
            os.replace(copy_output, video_path)
            return "copy"

        encoded = subprocess.run(
            common + ["-c:a", "aac", "-b:a", "192k", aac_output],
            capture_output=True,
            text=True,
        )
        if encoded.returncode != 0 or not os.path.isfile(aac_output) or os.path.getsize(aac_output) == 0:
            raise RuntimeError(
                "Unable to mux input audio. "
                f"copy error: {copied.stderr.strip()}; "
                f"AAC error: {encoded.stderr.strip()}"
            )
        os.replace(aac_output, video_path)
        return "aac_192k"
    finally:
        for temporary in (copy_output, aac_output):
            if os.path.exists(temporary):
                os.remove(temporary)


def load_codec_reference_policy():
    path = Path(__file__).with_name("configs") / "codec_reference.json"
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_observations(source, destination, stride, *, policy=None):
    """Subsample and encode the observations used for codec I-frame selection."""
    import av

    if stride < 2:
        raise ValueError("Temporal subsampling requires a stride of at least two.")
    if policy is None:
        policy = load_codec_reference_policy()
    encoding = policy["encoding"]

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)

    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        partial = Path(scratch) / "observations.mp4"
        with av.open(str(source)) as reader:
            if not reader.streams.video:
                raise ValueError(f"Input has no video stream: {source}")
            video = reader.streams.video[0]
            if not video.average_rate or video.average_rate <= 0:
                raise ValueError(f"Invalid input frame rate: {source}")
            fps = Fraction(video.average_rate) / stride
            width, height = video.width, video.height
            count = 0
            with av.open(str(partial), "w") as writer:
                stream = writer.add_stream(encoding["codec"], rate=fps)
                stream.width, stream.height = width, height
                stream.pix_fmt = encoding["pix_fmt"]
                stream.codec_context.gop_size = encoding["gop_size"]
                stream.options = {
                    "crf": str(encoding["crf"]),
                    "preset": encoding["preset"],
                    "x264-params": (
                        f'keyint={encoding["gop_size"]}:min-keyint={encoding["min_keyint"]}:'
                        f'scenecut={encoding["scenecut"]}'
                    ),
                }
                for index, frame in enumerate(reader.decode(video=0)):
                    if index % stride:
                        continue
                    rgb = av.VideoFrame.from_ndarray(frame.to_ndarray(format="rgb24"), format="rgb24")
                    rgb.pts = count
                    rgb.time_base = 1 / fps
                    for packet in stream.encode(rgb):
                        writer.mux(packet)
                    count += 1
                if not count:
                    raise ValueError(f"No decoded frames in {source}")
                for packet in stream.encode():
                    writer.mux(packet)

        with av.open(str(partial)) as reader:
            stream = reader.streams.video[0]
            actual = (stream.codec_context.name, stream.pix_fmt, stream.width, stream.height,
                      stream.frames, stream.average_rate)
            expected = ("h264", encoding["pix_fmt"], width, height, count, fps)
            if actual != expected:
                raise RuntimeError(f"Encoded observations have stream properties {actual}, expected {expected}")
        os.link(partial, destination)

    return {
        "policy": policy["policy"],
        "temporal_stride": stride,
        "encoding": encoding,
        "width": width,
        "height": height,
        "fps": str(fps),
        "num_frames": count,
    }


def prepared_video_frames(source, frame_count, padded_count, crop_size, canvas_size, timings, include_source=False, on_frame=None):
    """Keep the serial PIL resize/padding semantics, including repeated tail frames.

    Producer timings are CPU wall time and overlap inference when prefetched.
    Use the consumer's input_wait_seconds for additive pipeline accounting.
    """
    if frame_count < 1 or padded_count < frame_count:
        raise ValueError("Expected positive frame count and sufficient padded count")
    for index in range(padded_count):
        stamp = time.perf_counter()
        frame = source[min(index, frame_count - 1)]
        timings["input_read_seconds"] += time.perf_counter() - stamp
        if on_frame is not None and index < frame_count:
            on_frame(index, frame)
        stamp = time.perf_counter()
        resized = frame.convert("RGB").resize(crop_size, resample=Image.Resampling.BILINEAR)
        padded = Image.new("RGB", canvas_size)
        padded.paste(resized, (0, 0))
        timings["input_resize_seconds"] += time.perf_counter() - stamp
        yield (padded, frame) if include_source else padded


@contextmanager
def _prefetched(source, capacity, *, stats=None, name=None):
    """Bounded producer with exception propagation and cooperative cancellation."""
    measured = None
    if stats is not None:
        if not name or name in stats:
            raise ValueError('A profiled queue needs a unique name')
        measured = dict(capacity=capacity, produced=0, consumed=0, peak_pending=0,
                        producer_next_seconds=0.0, put_seconds=0.0, get_seconds=0.0)
        stats[name] = measured
    if capacity == 0:
        try:
            yield iter(source)
        finally:
            if hasattr(source, 'close'):
                source.close()
        return
    pending = queue.Queue(maxsize=capacity)
    stop = threading.Event()
    def put(item):
        started = time.perf_counter() if measured is not None else None
        while not stop.is_set():
            try:
                pending.put(item, timeout=.05)
                if measured is not None:
                    measured['put_seconds'] += time.perf_counter() - started
                    measured['peak_pending'] = max(measured['peak_pending'], pending.qsize())
                return
            except queue.Full:
                pass
    def produce():
        iterator = iter(source)
        try:
            while not stop.is_set():
                try:
                    started = time.perf_counter() if measured is not None else None
                    value = next(iterator)
                    if measured is not None:
                        measured['producer_next_seconds'] += time.perf_counter() - started
                        measured['produced'] += 1
                except StopIteration:
                    break
                put(('value', value))
        except BaseException as exc:
            put(('error', exc))
        finally:
            if hasattr(iterator, 'close'):
                iterator.close()
            put(('end', None))
    def consume():
        while True:
            started = time.perf_counter() if measured is not None else None
            kind, value = pending.get()
            if measured is not None:
                measured['get_seconds'] += time.perf_counter() - started
            if kind == 'error':
                raise value
            if kind == 'end':
                return
            if measured is not None:
                measured['consumed'] += 1
            yield value
    worker = threading.Thread(target=produce, name='rife-prefetch-'+str(id(pending)), daemon=True)
    worker.start()
    try:
        yield consume()
    finally:
        stop.set()
        # Stop downstream before upstream closes a decoder still in use.
        worker.join()


class RealtimeReplay:
    """Pace file reads and measure latency at the video writer."""

    def __init__(self, source, count, input_fps, output_fps,
                 clock=time.perf_counter, sleep=time.sleep):
        if count < 1 or not all(math.isfinite(x) and x > 0 for x in (input_fps, output_fps)):
            raise ValueError('Replay requires positive frame count and FPS')
        self.source, self.count = source, count
        self.input_fps, self.output_fps = input_fps, output_fps
        self.clock, self.sleep = clock, sleep
        self.started = None
        self.reads, self.outputs = [], []
        self.reference_reads = []
        self.start_lock = Lock()

    def start(self):
        with self.start_lock:
            if self.started is None:
                self.started = self.clock()

    def wait_for_arrival(self, index, stop=None):
        if not 0 <= index < self.count:
            raise IndexError(index)
        self.start()
        due = self.started + index / self.input_fps
        while True:
            if stop is not None and stop.is_set():
                raise CancelledError('Reference reader stopped')
            remaining = due - self.clock()
            if remaining <= 0:
                break
            self.sleep(min(remaining, .05))

    def read_reference(self, index, load_image, stop=None):
        """Independent file reader, gated by the SAME clock as SR input.

Only the requested reference frame is returned; no future-reference lookahead.
Queue capacity separately bounds running/finished reference work.
"""
        self.wait_for_arrival(index, stop)
        read_started = self.clock() - self.started
        frame = load_image(index)
        self.reference_reads.append(dict(index=index, arrival_seconds=index / self.input_fps,
            read_started_seconds=read_started, read_seconds=self.clock() - self.started))
        return frame

    def __getitem__(self, index):
        self.wait_for_arrival(index)
        frame = self.source[index]
        self.reads.append(dict(index=index, read_seconds=self.clock() - self.started,
                               arrival_seconds=index / self.input_fps))
        return frame

    def output_written(self, index):
        elapsed = self.clock() - self.started
        pts = index / self.output_fps
        arrived = min(self.count, int(elapsed * self.input_fps) + 1)
        completed = min(self.count, int(pts * self.input_fps + 1e-6) + 1)
        self.outputs.append(dict(index=index, pts_seconds=pts, written_seconds=elapsed,
                                 latency_seconds=elapsed - pts,
                                 pending_source_frames=max(0, arrived - completed)))

    def summary(self):
        if not self.outputs:
            return dict(output_frames=0)
        latency = np.array([x['latency_seconds'] for x in self.outputs])
        quartile = max(1, len(latency) // 4)
        elapsed = self.outputs[-1]['written_seconds']
        steady = [x for x in self.outputs if 5 <= x['written_seconds'] <= (self.count - 1) / self.input_fps]
        return dict(
            simulation='fixed-rate file replay, lossless virtual backlog, no network jitter',
            latency_endpoint='RGB frame accepted by video writer, not encoded packet or display',
            input_fps=self.input_fps, target_output_fps=self.output_fps,
            output_frames=len(self.outputs), first_frame_seconds=self.outputs[0]['written_seconds'],
            last_frame_seconds=elapsed, latency_p50_seconds=float(np.median(latency)),
            latency_p95_seconds=float(np.percentile(latency, 95)), latency_max_seconds=float(latency.max()),
            first_quarter_latency_p50_seconds=float(np.median(latency[:quartile])),
            last_quarter_latency_p50_seconds=float(np.median(latency[-quartile:])),
            max_pending_source_frames=max(x['pending_source_frames'] for x in self.outputs),
            max_read_lag_seconds=max(x['read_seconds'] - x['arrival_seconds'] for x in self.reads),
            steady_output_fps=((len(steady)-1)/(steady[-1]['written_seconds']-steady[0]['written_seconds']) if len(steady)>1 else None),
            drain_seconds=elapsed - (self.count-1)/self.input_fps,
            dropped_frames=0, input_trace=self.reads, output_trace=self.outputs,
            reference_read_trace=self.reference_reads)


@dataclass
class ReadyCudaFrame:
    tensor: torch.Tensor
    event: object = None


@dataclass
class HostFrame:
    array: object
    event: object = None
    slot: object = None


class AsyncHostFrames:
    """A slot remains owned by the writer until its pipe write has returned.

    CUDA inputs must already be ready, or carry a producing-stream event.
    Copies use one dedicated stream per source device; storage lifetime is
    registered with that stream before the producer releases its reference.
    """
    def __init__(self, source, slots=3, stats=None):
        if slots < 2:
            raise ValueError("Asynchronous readback needs at least two slots")
        self.source = iter(source)
        self.stats = {} if stats is None else stats
        self.stats.update(async_output_slots=slots, async_output_frames=0,
                          async_copy_enqueue_seconds=0.0, async_copy_wait_seconds=0.0,
                          async_readback_bytes=0, async_max_pending=0)
        self.pending = queue.Queue(maxsize=slots)
        self.free = queue.Queue(maxsize=slots)
        for slot in range(slots):
            self.free.put(slot)
        self.buffers = {}
        self.streams = {}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._produce, name="video-readback", daemon=True)

    def _put(self, value):
        while not self.stop.is_set():
            try:
                self.pending.put(value, timeout=.05)
                self.stats['async_max_pending'] = max(self.stats['async_max_pending'], self.pending.qsize())
                return
            except queue.Full:
                pass

    def _produce(self):
        try:
            with torch.inference_mode():
                while not self.stop.is_set():
                    try:
                        slot = self.free.get(timeout=.05)
                    except queue.Empty:
                        continue
                    try:
                        frame = next(self.source)
                    except StopIteration:
                        self.free.put(slot)
                        break
                    stamp = time.perf_counter()
                    ready = frame.event if isinstance(frame, ReadyCudaFrame) else None
                    tensor = frame.tensor if isinstance(frame, ReadyCudaFrame) else frame
                    if isinstance(tensor, torch.Tensor):
                        if tensor.dtype != torch.uint8 or tensor.ndim != 3 or tensor.shape[0] != 3:
                            raise ValueError('Video writer expects uint8 CHW RGB')
                        if tensor.device.type == 'cuda':
                            device = tensor.device
                            shape = (tensor.shape[1], tensor.shape[2], 3)
                            if slot not in self.buffers or tuple(self.buffers[slot].shape) != shape:
                                self.buffers[slot] = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
                            if device not in self.streams:
                                self.streams[device] = torch.cuda.Stream(device=device)
                            stream = self.streams[device]
                            with torch.cuda.device(device), torch.cuda.stream(stream):
                                if ready is not None:
                                    stream.wait_event(ready)
                                packed = tensor.permute(1, 2, 0).contiguous()
                                self.buffers[slot].copy_(packed, non_blocking=True)
                                tensor.record_stream(stream)
                                event = torch.cuda.Event()
                                event.record(stream)
                            item = HostFrame(self.buffers[slot].numpy(), event, slot)
                            self.stats['async_readback_bytes'] += tensor.numel()
                            del packed
                        else:
                            item = HostFrame(tensor.permute(1, 2, 0).contiguous().numpy(), slot=slot)
                    else:
                        item = HostFrame(np.array(tensor), slot=slot)
                    self.stats['async_copy_enqueue_seconds'] += time.perf_counter() - stamp
                    self._put(('frame', item))
                    del tensor, frame, item
        except BaseException as exc:
            self._put(('error', exc))
        finally:
            try:
                if hasattr(self.source, 'close'):
                    self.source.close()
                for stream in self.streams.values():
                    stream.synchronize()
            except BaseException as exc:
                self._put(('error', exc))
            self._put(('end', None))

    def __enter__(self):
        self.thread.start()
        return self

    def __iter__(self):
        while True:
            kind, value = self.pending.get()
            if kind == 'end':
                return
            if kind == 'error':
                raise value
            yield value

    def array(self, frame):
        stamp = time.perf_counter()
        if frame.event is not None:
            frame.event.synchronize()
        self.stats['async_copy_wait_seconds'] += time.perf_counter() - stamp
        self.stats['async_output_frames'] += 1
        return frame.array

    def release(self, frame):
        self.free.put(frame.slot)

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def save_video_profiled(frames, save_path, fps, quality, ffmpeg_params, codec, pix_fmt,
                        macro_block_size, timing, prefix, replay=None,
                        async_output=False, async_output_slots=3):
    """Time generator waits separately from CPU conversion, pipe writes and close.

    Append timing includes encoder backpressure, not isolated FFmpeg CPU time.
    Async producers may overlap these intervals; do not add nested stage totals.
    """
    from tqdm import tqdm
    save_started = time.perf_counter()
    counters = dict(open_seconds=0.0, next_seconds=0.0, array_seconds=0.0,
                    append_seconds=0.0, close_seconds=0.0, frames_written=0)
    stamp = time.perf_counter()
    writer = imageio.get_writer(save_path, fps=float(fps), quality=quality,
                               input_params=[] if float(fps).is_integer() else ["-r", str(fps)],
                               output_params=ffmpeg_params, codec=codec, pixelformat=pix_fmt,
                               macro_block_size=macro_block_size)
    counters["open_seconds"] = time.perf_counter() - stamp
    host_frames = None
    if async_output:
        host_frames = AsyncHostFrames(frames, slots=async_output_slots, stats=timing)
        host_frames.__enter__()
        iterator = iter(host_frames)
    else:
        iterator = iter(frames)
    try:
        with tqdm(desc="Saving video", unit="frames") as progress:
            while True:
                stamp = time.perf_counter()
                try:
                    frame = next(iterator)
                except StopIteration:
                    counters["next_seconds"] += time.perf_counter() - stamp
                    break
                counters["next_seconds"] += time.perf_counter() - stamp
                stamp = time.perf_counter()
                if host_frames is not None:
                    array = host_frames.array(frame)
                elif isinstance(frame, torch.Tensor):
                    if frame.dtype != torch.uint8 or frame.ndim != 3 or frame.shape[0] != 3:
                        raise ValueError('Video writer expects uint8 CHW tensor frames')
                    # The only RGB GPU->CPU transfer in the tensor RIFE path.
                    array = frame.permute(1, 2, 0).contiguous().cpu().numpy()
                else:
                    array = np.array(frame)
                counters["array_seconds"] += time.perf_counter() - stamp
                stamp = time.perf_counter()
                try:
                    writer.append_data(array)
                finally:
                    if host_frames is not None:
                        host_frames.release(frame)
                if replay is not None:
                    replay.output_written(counters['frames_written'])
                if counters["frames_written"] == 0:
                    timing[prefix + "_first_frame_seconds"] = time.perf_counter() - save_started
                counters["frames_written"] += 1
                counters["append_seconds"] += time.perf_counter() - stamp
                progress.update()
    finally:
        stamp = time.perf_counter()
        try:
            writer.close()
        finally:
            try:
                if host_frames is not None:
                    host_frames.__exit__(None, None, None)
            finally:
                if hasattr(iterator, "close"):
                    iterator.close()
        counters["close_seconds"] = time.perf_counter() - stamp
        timing.update({prefix + "_" + key: value for key, value in counters.items()})
