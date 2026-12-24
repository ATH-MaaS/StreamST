"""StrSR reference generation, prefetch, and worker communication."""

import atexit
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
from multiprocessing import shared_memory
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
from threading import Event, RLock
import time

import numpy as np
from PIL import Image


def validate_reference_image(image, width, height, path):
    image = image.convert("RGB")
    if image.size != (width, height):
        raise ValueError(
            f"Reference image must be exactly {width}x{height}, got "
            f"{image.size[0]}x{image.size[1]}: {path}"
        )
    return image


def pad_reference_image(
    image,
    content_width,
    content_height,
    internal_width,
    internal_height,
    path,
):
    image = validate_reference_image(
        image, content_width, content_height, path
    )
    padded = Image.new("RGB", (internal_width, internal_height))
    padded.paste(image, (0, 0))
    return padded


def _strsr_paths(args):
    """Validate the same external installation for both inference modes."""
    paths = []
    for name in ("python_executable", "script_path", "base_model_path", "qwen_model_path", "weight_path"):
        value = getattr(args, "strsr_" + name)
        if not value:
            raise ValueError(f"External StrSR requires --strsr_{name}. See README.md for setup.")
        # Keep the venv's interpreter path intact, including its symlink.
        path = Path(value).expanduser().absolute()
        if name in ("python_executable", "script_path"):
            if not path.is_file():
                raise FileNotFoundError(f"Missing external StrSR file for --strsr_{name}: {path}. See README.md.")
        elif not path.is_dir():
            raise FileNotFoundError(f"Missing StrSR directory for --strsr_{name}: {path}. See README.md.")
        paths.append(str(path))
    return paths


def _provider_log():
    """Keep external tracebacks and model paths separate from video artifacts."""
    return tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix="stream_stvsr-strsr-", suffix=".log", delete=False
    )


def generate_strsr_references(args, source_frames, ref_indices):
    if args.ref_strsr_cache_dir is None:
        raise ValueError("--ref_mode strsr requires --ref_strsr_cache_dir.")
    source_width, source_height = source_frames[0].size
    content_width = args.output_crop_width
    content_height = args.output_crop_height
    if content_width % source_width or content_height % source_height:
        raise ValueError(
            "StrSR requires an integer upscale matching the target resolution."
        )
    width_scale = content_width // source_width
    height_scale = content_height // source_height
    if width_scale != height_scale:
        raise ValueError(
            f"StrSR target scale differs by axis: {width_scale} and {height_scale}."
        )
    cache_dir = os.path.join(
        args.ref_strsr_cache_dir,
        os.path.splitext(os.path.basename(args.input_video))[0],
    )
    if args.ref_mode == "codec_iframe" and any(Path(cache_dir).glob("frame_*.png")):
        raise ValueError("Codec references require a fresh --ref_strsr_cache_dir.")
    os.makedirs(cache_dir, exist_ok=True)
    references = []
    for frame_index in ref_indices:
        cache_path = os.path.join(cache_dir, f"frame_{frame_index:05d}.png")
        if not os.path.isfile(cache_path):
            python, script, base, qwen, weights = _strsr_paths(args)
            with tempfile.TemporaryDirectory() as temp_dir:
                input_path = os.path.join(temp_dir, "input_frame.png")
                generated_path = os.path.join(temp_dir, "output_frame.png")
                source_frames[frame_index].save(input_path)
                command = [
                    python,
                    script,
                    "--input_lq",
                    input_path,
                    "--output",
                    generated_path,
                    "--base_model_path",
                    base,
                    "--qwen_model_path",
                    qwen,
                    "--weight_path",
                    weights,
                    "--tile",
                    "1024",
                    "--overlap",
                    "64",
                    "--precision",
                    "bf16",
                    "--model_t",
                    "800",
                    "--conditioning",
                    "qwen",
                    "--coeff_t",
                    "800",
                    "--lora_rank",
                    "256",
                    "--bicubic-scale",
                    str(width_scale),
                ]
                result = subprocess.run(
                    command,
                    cwd=os.path.dirname(script),
                    env=os.environ.copy(),
                    capture_output=True,
                    text=True,
                )
                if result.returncode != 0:
                    with _provider_log() as log:
                        log.write(result.stdout)
                        log.write(result.stderr)
                    raise RuntimeError(
                        f"StrSR failed for frame {frame_index} (exit {result.returncode}). "
                        f"See {log.name} for the external process log."
                    )
                if not os.path.isfile(generated_path):
                    raise FileNotFoundError(generated_path)
                generated = validate_reference_image(
                    Image.open(generated_path),
                    content_width,
                    content_height,
                    generated_path,
                )
                generated.save(cache_path)
        references.append(
            pad_reference_image(
                Image.open(cache_path),
                content_width,
                content_height,
                args.width,
                args.height,
                cache_path,
            )
        )
    return references, cache_dir


def _shape(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 3 or value[2] != 3
            or any(type(v) is not int or v <= 0 for v in value)):
        raise ValueError('Shared RGB requires positive HWC dimensions with three channels')
    return tuple(value)


class SharedRGB:
    def __init__(self, shape, pixels=None):
        self.shape = _shape(shape)
        self.nbytes = self.shape[0] * self.shape[1] * 3
        self.memory = shared_memory.SharedMemory(create=True, size=self.nbytes)
        try:
            if pixels is not None:
                self.write(pixels)
        except BaseException:
            self.close()
            raise

    @property
    def descriptor(self):
        return dict(name=self.memory.name, shape=list(self.shape), dtype='uint8', nbytes=self.nbytes)

    def write(self, pixels):
        if pixels.dtype != np.uint8 or pixels.shape != self.shape:
            raise ValueError('Shared RGB pixel shape/dtype mismatch')
        np.copyto(np.ndarray(self.shape, dtype=np.uint8, buffer=self.memory.buf), pixels)

    def read(self):
        return np.ndarray(self.shape, dtype=np.uint8, buffer=self.memory.buf).copy()

    def close(self):
        if self.memory is not None:
            memory, self.memory = self.memory, None
            try:
                memory.close()
            finally:
                memory.unlink()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _mapped_copy(descriptor, pixels=None):
    shape = _shape(descriptor['shape'])
    nbytes = shape[0] * shape[1] * 3
    name = descriptor['name']
    if (descriptor.get('dtype') != 'uint8' or descriptor.get('nbytes') != nbytes
            or not isinstance(name, str) or not name.startswith('psm_')
            or '/' in name or '\\' in name):
        raise ValueError('Invalid shared RGB descriptor')
    writable = pixels is not None
    fd = os.open('/dev/shm/' + name, (os.O_RDWR if writable else os.O_RDONLY) | os.O_NOFOLLOW)
    try:
        if os.fstat(fd).st_size != nbytes:
            raise ValueError('Shared RGB allocation size mismatch')
        with mmap.mmap(fd, nbytes, access=mmap.ACCESS_WRITE if writable else mmap.ACCESS_READ) as region:
            view = np.ndarray(shape, dtype=np.uint8, buffer=region)
            try:
                if writable:
                    if pixels.dtype != np.uint8 or pixels.shape != shape:
                        raise ValueError('Shared RGB pixel shape/dtype mismatch')
                    np.copyto(view, pixels)
                    return None
                return view.copy()
            finally:
                del view
    finally:
        os.close(fd)


def read_shared_rgb(descriptor):
    return _mapped_copy(descriptor)


def write_shared_rgb(descriptor, pixels):
    _mapped_copy(descriptor, pixels)


def load_shared_input(module, descriptor):
    return module.transforms.ToTensor()(read_shared_rgb(descriptor)).unsqueeze(0)


def publish_shared_output(module, tensor, descriptor):
    # Match upstream clamping and CPU ToPILImage quantization, including truncation.
    image = module.transforms.ToPILImage()(tensor.clamp(0, 1).squeeze(0).cpu())
    write_shared_rgb(descriptor, np.asarray(image))


class ReferenceArchive:
    def __init__(self, capacity=2, compress_level=1):
        if capacity < 1:
            raise ValueError('Archive capacity must be positive')
        self.queue = queue.Queue(maxsize=capacity)
        self.compress_level = compress_level
        self.error = None
        self.closed = False
        self.stats = dict(capacity=capacity, peak_pending=0, submitted=0, saved=0,
                          enqueue_seconds=0.0, save_seconds=0.0, close_wait_seconds=0.0)
        self.thread = threading.Thread(target=self._run, name='strsr-rgb-archive', daemon=True)
        self.thread.start()

    def _check(self):
        if self.error is not None:
            raise RuntimeError('Reference PNG archive failed') from self.error

    def submit(self, path, image):
        if self.closed:
            raise RuntimeError('Reference archive is closed')
        self._check()
        stamp = time.perf_counter()
        self.queue.put((Path(path), image.copy()))
        self.stats['enqueue_seconds'] += time.perf_counter() - stamp
        self.stats['submitted'] += 1
        self.stats['peak_pending'] = max(self.stats['peak_pending'], self.queue.qsize())
        self._check()

    def _run(self):
        while True:
            job = self.queue.get()
            try:
                if job is None:
                    return
                if self.error is None:
                    path, image = job
                    stamp = time.perf_counter()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    image.save(path, compress_level=self.compress_level)
                    self.stats['save_seconds'] += time.perf_counter() - stamp
                    self.stats['saved'] += 1
            except BaseException as error:
                self.error = error
            finally:
                self.queue.task_done()

    def close(self):
        if self.closed:
            return
        self.closed = True
        stamp = time.perf_counter()
        self.queue.put(None)
        self.thread.join()
        self.stats['close_wait_seconds'] += time.perf_counter() - stamp
        self._check()


class ReferenceQueue:
    def __init__(self, provider, capacity=2):
        if capacity < 1:
            raise ValueError('Reference capacity must be positive')
        self.provider = provider
        self.capacity = capacity
        self.futures = {}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='strsr-prefetch')
        self.wait_seconds = 0.0
        self.wait_intervals = []
        self.peak_pending = 0
        self.schedule = None
        self.lock = RLock()
        self.stopped = Event()

    def start(self, indices, load_image, size):
        """Prefetch sparse file references independently of the SR input cursor.

        Only the consumer modifies futures; one worker owns decoding/generation.
        Completed images count toward capacity, so memory remains bounded.
        """
        if self.schedule is not None or self.futures:
            raise RuntimeError('Reference schedule already started')
        indices = list(indices)
        if indices != sorted(set(indices)):
            raise ValueError('Reference indices must be unique and ordered')
        self.schedule = iter(indices)
        self.load_image = load_image
        self.size = size
        self._refill()

    def _refill(self):
        if self.schedule is None:
            return
        while len(self.futures) < self.capacity:
            index = next(self.schedule, None)
            if index is None:
                break
            self.futures[index] = self.executor.submit(self._generate_index, index)
            self.peak_pending = max(self.peak_pending, len(self.futures))

    def _generate_index(self, index):
        return self._generate(index, lambda:self.load_image(index), self.size)

    def _generate(self, index, load, size):
        return self.provider.generate(index, load(), size)

    def submit(self, index, image, size):
        with self.lock:
            if index in self.futures:
                return True
            if len(self.futures) >= self.capacity:
                return False
            self.futures[index] = self.executor.submit(self._generate, index, lambda:image, size)
            self.peak_pending = max(self.peak_pending, len(self.futures))
            return True

    def get(self, index, image, size):
        if self.schedule is not None and (not self.futures or index != next(iter(self.futures))):
            raise RuntimeError('Scheduled references must be consumed in order')
        if not self.submit(index, image, size):
            raise RuntimeError('Reference queue filled out of temporal order')
        stamp = time.perf_counter()
        try:
            with self.lock:
                future = self.futures[index]
            result = future.result()
        finally:
            finished = time.perf_counter()
            self.wait_seconds += finished-stamp
            self.wait_intervals.append(dict(frame_index=index, start=stamp, end=finished))
            with self.lock:
                self.futures.pop(index)
        self._refill()
        return result

    def close(self):
        self.stopped.set()
        self.executor.shutdown(wait=True, cancel_futures=True)


def configure_runtime(model, *, merge_lora=False, compile_model=False,
                      compile_mode='default', compile_strategy='regional'):
    import torch
    if compile_model and not merge_lora:
        raise ValueError('StrSR compilation requires explicit fixed-LoRA merging')
    if compile_mode not in ('default', 'reduce-overhead', 'max-autotune'):
        raise ValueError('Unsupported StrSR compile mode')
    if compile_strategy not in ('regional', 'full'):
        raise ValueError('Unsupported StrSR compilation strategy')
    report = dict(merge_lora=merge_lora, compile=compile_model,
                  compile_mode=compile_mode, compile_strategy=compile_strategy,
                  merge_seconds=0.0, compile_setup_seconds=0.0,
                  merged_layers=0, compiled_modules=[])
    if merge_lora:
        from peft.tuners.tuners_utils import BaseTunerLayer
        count = sum(isinstance(m, BaseTunerLayer) for m in model.G.modules())
        previous_merge = getattr(model, '_strsr_fixed_lora_merge', None)
        if previous_merge is not None:
            if count:
                raise RuntimeError('LoRA wrappers were reattached after fixed merging')
            report.update(previous_merge, merge_seconds=0.0, merge_reused=True)
        elif not count or not callable(getattr(model.G, 'merge_and_unload', None)):
            raise ValueError('Expected an unmerged PEFT LoRA generator')
        else:
            started = time.perf_counter()
            # Form W + BA in FP32 before restoring inference precision.
            with torch.no_grad():
                model.G.to(dtype=torch.float32)
                model.G = model.G.merge_and_unload(safe_merge=True)
                model.G.to(dtype=model.weight_dtype).eval().requires_grad_(False)
            if str(model.device).startswith('cuda'):
                torch.cuda.synchronize(model.device)
            report.update(merged_layers=count, merge_seconds=time.perf_counter()-started,
                          merge_dtype='float32', inference_dtype=str(model.weight_dtype))
            model._strsr_fixed_lora_merge = {k: report[k] for k in ('merged_layers','merge_dtype','inference_dtype')}
        if any(isinstance(m, BaseTunerLayer) for m in model.G.modules()):
            raise RuntimeError('LoRA wrappers remain after merging')
    if compile_model:
        started = time.perf_counter()
        if torch._dynamo.config.suppress_errors:
            raise ValueError('StrSR compilation requires compiler errors to propagate')
        # Torch 2.8 tries to trace packaging.Version inside the BF16 upsample
        # guard. The installed Torch version cannot change during this worker;
        # evaluate this pure string comparison at capture time instead.
        from diffusers.models import upsampling
        if not getattr(upsampling.is_torch_version, '_strsr_constant_version_guard', False):
            original_version_check = upsampling.is_torch_version
            def fixed_version_check(operation, version):
                return original_version_check(operation, version)
            fixed_version_check = torch.compiler.assume_constant_result(fixed_version_check)
            fixed_version_check._strsr_constant_version_guard = True
            upsampling.is_torch_version = fixed_version_check
        report['constant_folded_version_guard'] = 'diffusers.models.upsampling.is_torch_version'
        kwargs = dict(mode=compile_mode, fullgraph=True, dynamic=False)
        if compile_strategy == 'regional':
            names = getattr(model.G, '_repeated_blocks', ())
            blocks = [m for m in model.G.modules() if type(m).__name__ in names]
            if not blocks or not callable(getattr(model.G, 'compile_repeated_blocks', None)):
                raise ValueError('Generator does not support regional compilation')
            model.G.compile_repeated_blocks(**kwargs)
            report['compiled_modules'].append(dict(name='G.repeated_blocks', count=len(blocks)))
        else:
            model.G.compile(**kwargs)
            report['compiled_modules'].append(dict(name='G', count=1))
        # Leave latent_dist.sample() outside compilation, retaining the existing
        # RNG calls and keeping VAE return-object construction out of the graph.
        for name in ('encoder', 'decoder'):
            component = getattr(model.vae, name)
            component.compile(**kwargs)
            report['compiled_modules'].append(dict(name='vae.'+name, count=1))
        report['compile_setup_seconds'] = time.perf_counter()-started
    return report


def warmup_synthetic(module, model, lq_size, target_size, report):
    """Compile using synthetic pixels; never read a future stream frame.

    Restore all RNG state so preloading cannot change subsequent references.
    Cold compilation and warmup are deliberately outside the arrival clock.
    """
    import torch
    if not report['compile']:
        return
    width, height = lq_size
    if min(width, height, *target_size) <= 0:
        raise ValueError('Positive synthetic warmup dimensions required')
    device = torch.device(model.device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    started = time.perf_counter()
    with torch.random.fork_rng(devices=devices), torch.inference_mode():
        torch.manual_seed(42)
        lq = torch.zeros((1, 3, height, width))
        hr = prepare_reference_target(module, lq, target_size)
        for _ in range(2):
            if device.type=='cuda':
                torch.compiler.cudagraph_mark_step_begin()
            output = module.infer_tiled(hr, model, image_tensor_lq=lq,
                                       conditioning='qwen', tile=1024, overlap=64)
            if device.type=='cuda':
                torch.cuda.synchronize(device)
            if not torch.isfinite(output).all():
                raise RuntimeError('Nonfinite compiled StrSR warmup output')
            del output
    report.update(synthetic_warmup=True, warmup_input_size=list(lq_size),
                  warmup_target_size=list(target_size), warmup_rounds=2,
                  warmup_seconds=time.perf_counter()-started, warmup_rng_restored=True)
    from torch._dynamo.utils import counters
    report['compiler_statistics'] = dict(unique_graphs=counters['stats']['unique_graphs'],
         calls_captured=counters['stats']['calls_captured'],
         graph_breaks=sum(counters['graph_break'].values()), suppress_errors=bool(torch._dynamo.config.suppress_errors))


def save_reference_input(image, directory, fast_io=False):
    """Lossless worker input; BMP avoids PNG compression on the critical path."""
    path = Path(directory) / ('input.bmp' if fast_io else 'input.png')
    image.save(path)
    return path


def save_reference_output(module, tensor, path, fast_io=False):
    if not fast_io:
        return module.save_tensor_image(tensor, path)
    # Preserve upstream clamping and ToPILImage quantization exactly. Only the
    # lossless PNG compression level changes, so decoded reference RGB is equal.
    image = module.transforms.ToPILImage()(tensor.clamp(0, 1).squeeze(0).cpu())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    image.save(path, compress_level=1)


def prepare_reference_target(module, lq, target_size):
    """Preserve the native LQ condition and resize the HR VAE input to target."""
    import torch.nn.functional as functional
    tw, th = target_size
    if min(tw, th) <= 0:
        raise ValueError('StrSR target dimensions must be positive')
    h, w = lq.shape[-2:]
    if tw % w == 0 and th % h == 0 and tw // w == th // h:
        # Keep established integer-scale reference pixels unchanged.
        return module.bicubic_upscale(lq, scale_factor=tw // w)
    # infer_tiled uses native LQ only for the global Qwen condition; it does
    # not require an integer relationship between LQ and its HR-sized input.
    return functional.interpolate(lq, size=(th, tw), mode='bicubic',
                                  align_corners=False).clamp(0, 1)


class StreamingStrSR:
    def __init__(self, args):
        self.python, script, base, qwen, weights = _strsr_paths(args)
        if not args.ref_strsr_cache_dir:
            raise ValueError('Online StrSR requires a fresh --ref_strsr_cache_dir for generated artifacts')
        self.output = Path(args.ref_strsr_cache_dir) / Path(args.input_video).stem
        if self.output.exists() and any(self.output.iterdir()):
            raise ValueError(f'Online reference output must be empty (cache reuse is disabled): {self.output}')
        self.output.mkdir(parents=True, exist_ok=True)
        self.config = dict(script=script, base=base, qwen=qwen, weights=weights,
                           dedicated_cuda_stream=(getattr(args,"strsr_prefetch_frames",0)>0
                                                  or getattr(args,"strsr_prefetch_references",0)>0
                                                  or getattr(args,"strsr_on_arrival",False)))
        self.config.update(merge_lora=getattr(args, 'strsr_merge_lora', False),
                           compile=getattr(args, 'strsr_compile', False),
                           compile_mode=getattr(args, 'strsr_compile_mode', 'default'),
                           compile_strategy=getattr(args, 'strsr_compile_strategy', 'regional'),
                           compile_cache_dir=getattr(args, 'strsr_compile_cache_dir', None))
        if self.config['compile'] and not self.config['merge_lora']:
            raise ValueError('StrSR compilation requires --strsr_merge_lora')
        if self.config['compile']:
            # Only inspect container metadata before the arrival clock starts.
            import av
            with av.open(str(args.input_video)) as container:
                stream = container.streams.video[0]
                self.config['warmup_lq_size'] = [stream.width, stream.height]
            self.config['warmup_target_size'] = [args.output_crop_width, args.output_crop_height]
        self.worker_gpu = getattr(args,"strsr_gpu",None)
        if self.worker_gpu is not None and (not self.worker_gpu.strip() or "," in self.worker_gpu):
            raise ValueError("StrSR worker must select exactly one GPU index or UUID")
        self.fast_io = getattr(args, 'strsr_fast_io', False)
        self.shared_memory = getattr(args, 'strsr_shared_memory', True)
        self.archive = None
        self.request_lock = threading.Lock()
        self.process = None
        self.log = None
        self.stats = dict(generated_frames=[], worker_model_load_seconds=0.0,
                          generation_cuda_synchronized_seconds=0.0, request_wall_seconds=0.0,
                          worker_max_cuda_memory_gib=0.0, preload_wall_seconds=0.0,
                          loading_in_streaming_seconds=False, generation_intervals=[],
                          fast_io=self.fast_io, input_save_seconds=0.0,
                          output_read_seconds=0.0, worker_stage_seconds={},
                          transport='shared_rgb' if self.shared_memory else 'image_files',
                          shared_input_copy_seconds=0.0, shared_output_copy_seconds=0.0,
                          shared_input_bytes=0, shared_output_bytes=0,
                          tile_batch_size=1, tile_layout='square',
                          dedicated_cuda_stream=self.config["dedicated_cuda_stream"],
                          reference_geometry=[])
        atexit.register(self.close)

    def preload(self):
        if self.process is not None:
            return
        start = time.perf_counter()
        if self.process is None:
            self.log = _provider_log()
            (self.output / 'worker.log').write_text(
                f"External StrSR diagnostics: {self.log.name}\n", encoding="utf-8"
            )
            env = dict(os.environ)
            if self.worker_gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = self.worker_gpu
            # The worker's Python wrapper owns its dependency set.
            self.process = subprocess.Popen([self.python, str(Path(__file__).resolve()),
                                             '--worker', json.dumps(self.config)],
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.log, text=True, bufsize=1, env=env)
        self.process.stdin.write(json.dumps({'preload': True})+'\n')
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f'StrSR preload failed; see {self.output / "worker.log"}')
        response = json.loads(line)
        if 'error' in response:
            raise RuntimeError(f'StrSR preload failed. See {self.log.name} for the traceback.')
        self.stats['worker_model_load_seconds'] = response['model_load_seconds']
        self.stats['worker_max_cuda_memory_gib'] = response['max_cuda_memory_gib']
        self.stats['preload_wall_seconds'] = time.perf_counter()-start
        self.stats['worker_device'] = response['worker_device']
        self.stats['runtime_optimizations'] = response.get('runtime_optimizations', {})

    def generate(self, frame_index, image, target_size):
        with self.request_lock:
            return self._generate(frame_index, image, target_size)

    def _request(self, request, frame_index):
        if os.environ.get('STRSR_FRAME_SEED') is not None:
            request['seed'] = int(os.environ['STRSR_FRAME_SEED']) + frame_index
        self.process.stdin.write(json.dumps(request)+'\n')
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f'StrSR worker exited; see {self.output / "worker.log"}')
        response = json.loads(line)
        if 'error' in response:
            raise RuntimeError(f'StrSR failed for frame {frame_index}. See {self.log.name} for the traceback.')
        return response

    def _generate(self, frame_index, image, target_size):
        if self.process is None:
            raise RuntimeError('Call preload() before starting streaming inference')
        start = time.perf_counter()
        output = self.output/f'frame_{frame_index:05d}.png'
        if self.shared_memory:
            tw, th = target_size
            if type(tw) is not int or type(th) is not int or min(tw, th) <= 0:
                raise ValueError('StrSR target dimensions must be positive integers')
            stamp = time.perf_counter()
            pixels = np.asarray(image.convert('RGB'))
            with SharedRGB(pixels.shape, pixels) as incoming, SharedRGB((th, tw, 3)) as outgoing:
                self.stats['shared_input_copy_seconds'] += time.perf_counter() - stamp
                response = self._request(dict(input_rgb=incoming.descriptor, output_rgb=outgoing.descriptor,
                    target=list(target_size), fast_io=self.fast_io), frame_index)
                if response.get('output_shape') != [th, tw, 3]:
                    raise ValueError('Unexpected StrSR shared RGB output shape')
                stamp = time.perf_counter()
                result = Image.fromarray(outgoing.read())
                self.stats['shared_output_copy_seconds'] += time.perf_counter() - stamp
                self.stats['shared_input_bytes'] += incoming.nbytes
                self.stats['shared_output_bytes'] += outgoing.nbytes
            if self.archive is None:
                self.archive = ReferenceArchive(compress_level=1 if self.fast_io else 6)
                self.stats['reference_archive'] = self.archive.stats
            self.archive.submit(output, result)
        else:
            with tempfile.TemporaryDirectory(prefix='strsr-frame-') as tmp:
                stamp = time.perf_counter()
                inp = save_reference_input(image, tmp, self.fast_io)
                self.stats['input_save_seconds'] += time.perf_counter() - stamp
                response = self._request(dict(input=str(inp), output=str(output), target=list(target_size),
                                             fast_io=self.fast_io), frame_index)
            stamp = time.perf_counter()
            with Image.open(output) as result:
                if result.size != tuple(target_size):
                    raise ValueError(f'Unexpected StrSR output size: {result.size}')
                result = result.convert('RGB').copy()
            self.stats['output_read_seconds'] += time.perf_counter() - stamp
        self.stats['generated_frames'].append(frame_index)
        self.stats['reference_geometry'].append(dict(frame_index=frame_index,
            input_size=list(image.size), target_size=list(target_size),
            resize='bicubic_align_corners_false_clamp_0_1; native LQ retained for Qwen'))
        self.stats['generation_intervals'].append(dict(frame_index=frame_index, start=response['generation_start'], end=response['generation_end']))
        self.stats['worker_model_load_seconds'] += response['model_load_seconds']
        self.stats['generation_cuda_synchronized_seconds'] += response['generation_seconds']
        self.stats['worker_max_cuda_memory_gib'] = max(self.stats['worker_max_cuda_memory_gib'], response['max_cuda_memory_gib'])
        self.stats['request_wall_seconds'] += time.perf_counter()-start
        for name, seconds in response.get('stage_seconds', {}).items():
            self.stats['worker_stage_seconds'][name] = self.stats['worker_stage_seconds'].get(name, 0.0) + seconds
        return result

    def flush_archive(self):
        if self.archive is not None:
            self.archive.close()

    def close(self):
        try:
            self._close_worker()
        finally:
            self.flush_archive()

    def _close_worker(self):
        if self.process is not None:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None
        if self.log:
            self.log.close()
            self.log = None


def _load_strsr_provider(script):
    """Import the selected external script in the isolated StrSR process."""
    import importlib.util
    import sys

    path = Path(script)
    spec = importlib.util.spec_from_file_location("strsr_inference", path)
    if spec is None or spec.loader is None:
        raise ImportError("Expected a Python inference script for --strsr_script_path.")
    sys.path.insert(0, str(path.resolve().parent))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not callable(getattr(module, "infer_tiled", None)):
        raise TypeError("The external StrSR script must export infer_tiled().")
    return module


def _create_strsr_model(module, config, *, device, weight_dtype):
    """Prefer a provider factory. Stock StrSR declares its model on infer_tiled."""
    common = dict(base_model_path=config["base"], weight_path=config["weights"],
                  qwen_model_path=config["qwen"], device=device, weight_dtype=weight_dtype)
    factory = getattr(module, "create_model", None)
    if callable(factory):
        return factory(**common)

    # Support the upstream script directly, without editing its source or
    # importing its model dependencies into the video inference environment.
    from typing import get_type_hints
    model_type = get_type_hints(module.infer_tiled).get("model")
    if not isinstance(model_type, type):
        raise TypeError("StrSR requires create_model() or a concrete model type on infer_tiled().")
    return model_type(
        **common, conditioning="qwen", lora_rank=256, model_t=800, coeff_t=800,
        lora_modules=["to_q", "to_k", "to_v", "to_out.0", "add_k_proj", "add_q_proj",
                      "add_v_proj", "to_add_out", "to_out", "to_qkv_mlp_proj"],
    )


def worker(config):
    import contextlib
    import sys
    import traceback
    protocol = sys.stdout
    model = None
    runtime_report = {}
    if config.get('compile_cache_dir'):
        os.environ['TORCHINDUCTOR_CACHE_DIR'] = config['compile_cache_dir']
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        module = _load_strsr_provider(config['script'])
    work_stream = torch.cuda.Stream() if config.get("dedicated_cuda_stream") else None
    for line in sys.stdin:
        try:
            req = json.loads(line)
            stream_context = torch.cuda.stream(work_stream) if work_stream is not None else contextlib.nullcontext()
            with contextlib.redirect_stdout(sys.stderr), torch.inference_mode(), stream_context:
                load_seconds = 0.0
                if model is None:
                    stamp = time.perf_counter()
                    model = _create_strsr_model(module, config, device=torch.device('cuda'),
                                                weight_dtype=torch.bfloat16)
                    if config.get('merge_lora') or config.get('compile'):
                        runtime_report = configure_runtime(model, merge_lora=config.get('merge_lora', False),
                            compile_model=config.get('compile', False), compile_mode=config.get('compile_mode', 'default'),
                            compile_strategy=config.get('compile_strategy', 'regional'))
                        warmup_synthetic(module, model, config.get('warmup_lq_size', (0, 0)),
                                         config.get('warmup_target_size', (0, 0)), runtime_report)
                    torch.cuda.synchronize()
                    load_seconds = time.perf_counter()-stamp
                if req.get('preload'):
                    result = dict(model_load_seconds=load_seconds, generation_seconds=0.0,
                                  runtime_optimizations=runtime_report,
                                  worker_device=dict(visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),name=torch.cuda.get_device_name(),uuid=str(getattr(torch.cuda.get_device_properties(0),"uuid","unknown"))),
                                  max_cuda_memory_gib=torch.cuda.max_memory_allocated()/1024**3)
                else:
                    stamp = time.perf_counter()
                    stage_seconds = {}
                    if 'seed' in req:
                        torch.manual_seed(req['seed'])
                        torch.cuda.manual_seed_all(req['seed'])
                    stage_started = time.perf_counter()
                    if 'input_rgb' in req:
                        lq = load_shared_input(module, req['input_rgb'])
                    else:
                        lq = module.load_image_as_tensor(req['input'])
                    stage_seconds['input_load'] = time.perf_counter() - stage_started
                    stage_started = time.perf_counter()
                    hr = prepare_reference_target(module, lq, req['target'])
                    if config.get('compile'):
                        torch.compiler.cudagraph_mark_step_begin()
                    output = module.infer_tiled(hr, model, image_tensor_lq=lq,
                                               conditioning='qwen', prompt=None, tile=1024, overlap=64)
                    torch.cuda.synchronize()
                    stage_seconds['inference_synchronized'] = time.perf_counter() - stage_started
                    stage_started = time.perf_counter()
                    if 'output_rgb' in req:
                        publish_shared_output(module, output, req['output_rgb'])
                    else:
                        save_reference_output(module, output, req['output'], req.get('fast_io', False))
                    torch.cuda.synchronize()
                    output_stage = 'output_shared_rgb_synchronized' if 'output_rgb' in req else 'output_save_synchronized'
                    stage_seconds[output_stage] = time.perf_counter() - stage_started
                    result = dict(model_load_seconds=load_seconds, generation_seconds=time.perf_counter()-stamp,
                                  generation_start=stamp, generation_end=time.perf_counter(),
                                  stage_seconds=stage_seconds,
                                  max_cuda_memory_gib=torch.cuda.max_memory_allocated()/1024**3)
                    if 'output_rgb' in req:
                        result['output_shape'] = req['output_rgb']['shape']
                    del lq,hr,output
        except Exception:
            traceback.print_exc(file=sys.stderr)
            result = {'error': True}
        protocol.write(json.dumps(result)+'\n')
        protocol.flush()
        if 'error' in result:
            return


if __name__ == '__main__':
    import sys
    if len(sys.argv) != 3 or sys.argv[1] != '--worker':
        raise SystemExit('Use --worker CONFIG_JSON')
    worker(json.loads(sys.argv[2]))
