if __name__ == "__main__":
    # Apply the selected environment before importing Torch.
    from .__main__ import main as launch

    launch(manual=True)
    raise SystemExit

import math
import argparse
import json
from itertools import chain, islice
import os
import time
from fractions import Fraction
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file

from .loader import load_state_dict
from .models.wan_video import WanVideoPipeline, WanVideoBlockPredictor
from .streaming_io import (
    RealtimeReplay, VideoData, _prefetched, load_codec_reference_policy, mux_source_audio,
    prepare_observations, prepared_video_frames, probe_codec_iframe_indices, probe_media,
    save_video_profiled,
)
from .streaming_rife import interpolated_frame_count, load_rife425, stream_interpolated_frames
from .streaming_strsr import generate_strsr_references, pad_reference_image
from .streaming_vae import (
    CausalVAEStream, TinyEncoderStream, load_tiny_vae_decoder,
    load_tiny_vae_encoder, prepare_tiny_video_inputs,
)


def build_parser(**parser_options):
    parser = argparse.ArgumentParser(
        description="Run a Wan SR model from LR to HR with flow-matching denoising steps.",
        **parser_options,
    )
    parser.add_argument("--input_video", required=True)
    parser.add_argument("--output_video", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--dit_path",
        required=True,
        action="append",
        help=(
            "Base DiT checkpoint. Repeat this option for sharded checkpoints, "
            "for example Wan2.2-TI2V-5B's three safetensors shards."
        ),
    )
    parser.add_argument("--vae_path", required=True)
    parser.add_argument("--tiny_vae_checkpoint", help="PyTorch checkpoint for a standard-width Tiny decoder.")
    parser.add_argument("--tiny_vae_base_weights")
    parser.add_argument("--tiny_vae_taehv_repo")
    parser.add_argument("--tiny_vae_encoder_checkpoint", help="Raw CausalTAEW22Encoder state dict; replace video and reference encoding")
    parser.add_argument("--reference_encoder", choices=("auto", "wan"),
                        help="Streaming reference encoder: auto follows the video encoder; wan keeps the original Wan VAE for references only.")
    parser.add_argument("--tiny_vae_use_ema", action=argparse.BooleanOptionalAction)
    parser.add_argument("--context_path", required=True)
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--output_crop_height", type=int)
    parser.add_argument("--output_crop_width", type=int)
    parser.add_argument(
        "--fps",
        type=Fraction,
        help="Playback FPS without interpolation. By default, preserve the input video's average frame rate.",
    )
    parser.add_argument(
        "--interpolate_fps", type=Fraction,
        help="Run streaming RIFE after SR/VAE decoding and encode at this FPS (for example 30 from 24).",
    )
    parser.add_argument("--vae_device", help="CUDA device for Wan VAE encoding and VAE/Tiny decoding; defaults to the DiT device")
    parser.add_argument("--rife_scene_cut_threshold", type=float, help="Skip RIFE and repeat the previous frame when 32x32 RGB SSIM is below this threshold")
    parser.add_argument("--rife_device", help="RIFE CUDA device visible to the main process, e.g. cuda:1")
    parser.add_argument("--rife_sr_prefetch", type=int, help="Bounded SR chunk queue for a separate RIFE GPU")
    parser.add_argument("--sr_rife_transfer", choices=['cpu', 'cuda'],
                        help="Keep quantized SR frames on GPU through RIFE when CUDA transfer is selected.")
    parser.add_argument("--rife_timestep_batch_size", type=int,
                        help="Official4.25: batch predictions at different times within one pair.")
    parser.add_argument("--rife_pair_window", type=int,
                        help="Official4.25: bounded pair window; 0 processes a single pair, 1 caches SSIM, >1 batches pairs.")
    parser.add_argument("--rife_immediate_first_frame", action=argparse.BooleanOptionalAction,
                        help="Windowed RIFE: emit source frame 0 before collecting/predicting the first window.")
    parser.add_argument("--rife_feature_cache", action=argparse.BooleanOptionalAction,
                        help="Official4.25: reuse image-head features across timesteps and adjacent pairs.")
    parser.add_argument("--async_video_output", action=argparse.BooleanOptionalAction,
                        help="Overlap bounded pinned-memory RGB readback with inference and CPU encoding.")
    parser.add_argument("--async_output_slots", type=int)
    parser.add_argument("--output_preset", choices=['ultrafast','superfast','veryfast','faster','fast','medium','slow','slower','veryslow','placebo'],
                        help="Explicit libx264 preset; omitted preserves the encoder default.")
    parser.add_argument("--vae_decode_chunk_size", type=int, help="Latents per causal VAE decoder call after the initial latent.")
    parser.add_argument("--sr_input_prefetch", type=int, help="Prepared SR input frames queued on CPU; 0 disables prefetch.")
    parser.add_argument('--gpu_input_preprocess', action=argparse.BooleanOptionalAction,
                        help='Upload bounded raw RGB8 blocks asynchronously; reproduce Pillow bilinear resize on CUDA.')
    parser.add_argument('--dit_fused_projections', action=argparse.BooleanOptionalAction,
                        help='Inference-only packed self QKV and cross KV; preserve checkpoint parameter names.')
    parser.add_argument('--dit_cache_static_condition', action=argparse.BooleanOptionalAction,
                        help='Cache fixed timestep and text embeddings per causal prediction stream.')
    parser.add_argument("--simulate_realtime", action="store_true", help="Pace file reads at source FPS, disable future reference lookahead, and measure writer latency.")
    parser.add_argument("--strsr_on_arrival", action="store_true", help="Submit references asynchronously as the input reader receives them, before resize or block assembly.")
    parser.add_argument('--strsr_independent_arrival', action='store_true',
                        help='Independent bounded reference reader gated by the realtime replay clock.')
    parser.add_argument('--strsr_arrival_capacity', type=int,
                        help='Maximum scheduled/running/completed references for the independent reader.')
    parser.add_argument('--encode_before_reference_wait', action='store_true',
                        help='Encode the current LR block before waiting for online references.')
    parser.add_argument("--rife_prefetch", type=int, help="Bounded input/output queue capacity; 0 disables async overlap.")
    parser.add_argument(
        "--rife_code_dir",
        help="Optional external scene-cut SSIM implementation.",
    )
    parser.add_argument(
        "--rife_checkpoint",
        help="RIFE IFNet flownet.pkl checkpoint, used with --interpolate_fps.",
    )
    parser.add_argument(
        "--rife_eccv_code_dir",
        help="Directory providing model.warplayer used by official IFNet_HDv3.py.",
    )
    parser.add_argument("--sigma", type=float)
    parser.add_argument(
        "--num_inference_steps", type=int, choices=(1,),
        help="Stream-STVSR uses one flow-matching denoising step.",
    )
    parser.add_argument(
        "--add_lr_noise",
        action="store_true",
        help="Add flow-matching noise to the LR latent before the one-step DiT forward.",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--num_frames",
        type=int,
        help="Optional leading-frame limit. By default, process the complete video.",
    )
    parser.add_argument("--input_temporal_stride", type=int,
                        help="Take every Nth input frame, then encode observations before codec I-frame selection.")
    parser.add_argument("--pad_frames_to_vae_length", action=argparse.BooleanOptionalAction)
    parser.add_argument("--output_codec", choices=("libx264",))
    parser.add_argument("--output_crf", type=int)
    parser.add_argument("--output_profile", help="FFmpeg profile for yuv420p output.")
    parser.add_argument(
        "--output_pix_fmt",
        choices=("yuv420p", "yuv444p"),
    )
    parser.add_argument("--vae_tiled", action="store_true")
    parser.add_argument("--vae_decode_tiled", action=argparse.BooleanOptionalAction,
                        help="Override spatial tiling for VAE decoding only; defaults to --vae_tiled.")
    parser.add_argument("--vae_cache_devices", type=int, nargs="+",
                        help="Visible CUDA device indices for causal VAE tile caches; use 0 for the compute GPU or 1 2 3 for peers.")
    parser.add_argument('--vae_cache_gpu_budget_gib',type=float,help='Optional per-device VAE cache budget; excess exact cache tensors reside on CPU.')
    parser.add_argument('--vae_encode_cache_cpu',action='store_true',help='Keep encoder tile caches on CPU, preserving GPU cache capacity for decoding.')
    parser.add_argument("--wan_block_causal_frames", type=int,
                        help="Temporal attention block size in latent frames; match the training configuration.")
    parser.add_argument("--wan_block_causal_latest_reference", action=argparse.BooleanOptionalAction,
                        help="Keep the most recent valid reference frame KV instead of a fixed prefix.")
    parser.add_argument("--wan_block_causal_reference_frames", type=int,
                        help="Permanently retain initial latent frames in DiT KV; 1 pins the first reference. Must not exceed chunk size.")
    parser.add_argument("--wan_kv_history_frames", type=int,
                        help="Keep only this many past latent frames in streaming DiT KV; positive multiple of block size. Omit for full history.")
    parser.add_argument("--wan_kv_cache_cpu_offload", action="store_true",
                        help="Keep streaming DiT history in CPU memory between layers, preserving the full attention history.")
    parser.add_argument("--wan_kv_cache_gpu_budget_gib", type=float,
                        help="Keep as many complete layer KV caches on GPU as fit this budget; offload only the rest. Leave room for model and temporary tensors.")
    parser.add_argument("--wan_kv_cache_devices", type=int, nargs="+",
                        help="Visible peer CUDA device indices for KV caches exceeding the primary GPU budget, e.g. 1 2 3.")
    parser.add_argument("--vae_tile_size", type=int, nargs=2)
    parser.add_argument("--vae_tile_stride", type=int, nargs=2)
    parser.add_argument(
        "--sr_reference_conditioning",
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument(
        "--sr_residual_sft",
        action="store_true",
        help="Use residual-SFT inference: predict HR-LR from [state, LR, reference].",
    )
    parser.add_argument(
        "--ref_mode",
        choices=("no_ref", "strsr", "codec_iframe"),
        help="Reference selection. The codec policy controls the minimum interval between I-frame references.",
    )
    parser.add_argument("--ref_indices", type=int, nargs="*")
    parser.add_argument("--ref_guidance_scale", type=float)
    parser.add_argument("--strsr_gpu", help="Physical GPU index or UUID exposed only to the isolated StrSR worker; default inherits the main process device.")
    parser.add_argument("--strsr_prefetch_frames", type=int, help="Bounded future-frame lookahead for async StrSR; 0 keeps serial execution.")
    parser.add_argument("--strsr_prefetch_references", type=int, help="Offline video: independently prefetch this many reference images; overrides frame lookahead when positive.")
    parser.add_argument("--streaming_strsr", action=argparse.BooleanOptionalAction, help="Generate StrSR references on demand in a persistent worker; requires a fresh artifact directory.")
    parser.add_argument("--strsr_fast_io", action=argparse.BooleanOptionalAction,
                        help="Lossless BMP worker input and PNG level1 reference output; preserves decoded RGB.")
    parser.add_argument('--strsr_shared_memory', action=argparse.BooleanOptionalAction,
                        help='Transfer reference RGB through shared memory; archive PNGs in a bounded background queue.')
    # Accept the defaults recorded by earlier inference commands.
    parser.add_argument('--no-strsr_memory_optimizations', '--no-gpu3_dynamic_scheduler',
                        action='store_true', default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument('--streaming_pipeline', '--wan_streaming_dit',
                        action='store_true', default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument('--rife_version', choices=('4.25',), default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument('--sigma_shift', type=float, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument('--strsr_tile_batch_size', type=int, choices=[1], help=argparse.SUPPRESS)
    parser.add_argument('--strsr_tile_layout', choices=['square'], help=argparse.SUPPRESS)
    parser.add_argument('--strsr_merge_lora', action=argparse.BooleanOptionalAction,
                        help='Opt-in fixed StrSR LoRA merge in FP32, then restore BF16 inference.')
    parser.add_argument('--strsr_compile', action=argparse.BooleanOptionalAction,
                        help='Compile the StrSR generator and VAE with synthetic warmup. Requires --strsr_merge_lora.')
    parser.add_argument('--strsr_compile_mode', choices=['default','reduce-overhead','max-autotune'])
    parser.add_argument('--strsr_compile_strategy', choices=['regional','full'])
    parser.add_argument('--strsr_compile_cache_dir', help='Rebuildable local TorchInductor cache for the StrSR worker.')
    parser.add_argument("--ref_strsr_cache_dir")
    parser.add_argument("--strsr_python_executable")
    parser.add_argument("--strsr_script_path", help="Trusted external StrSR inference script (default: Stream-STVSR-StrSR/reference.py).")
    parser.add_argument("--strsr_base_model_path")
    parser.add_argument("--strsr_qwen_model_path")
    parser.add_argument("--strsr_weight_path")
    return parser


def parse_args(argv=None):
    from .__main__ import parse_inference_args

    args, _ = parse_inference_args(argv, manual=True)
    return args


def load_finetuned_dit(pipe, checkpoint_path):
    state_dict = load_state_dict(checkpoint_path, torch_dtype=torch.bfloat16, device="cpu")
    prefix = "pipe.dit."
    prefixed_state_dict = {
        key[len(prefix):]: value
        for key, value in state_dict.items()
        if key.startswith(prefix)
    }
    # Full Accelerate checkpoints include frozen modules such as ``pipe.vae``;
    # one-step inference restores only the trained DiT weights.
    if prefixed_state_dict:
        state_dict = prefixed_state_dict
    incompatible = pipe.dit.load_state_dict(state_dict, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: {incompatible}")
    del state_dict


def wan_frame_to_latent_index(frame_index: int) -> int:
    """Map a zero-based source frame to its causal 1 + 4n latent group.

    Latent 0 contains frame 0; latent k > 0 contains frames 4k-3..4k.
    This is group membership, not a claim about the encoder receptive field.
    """
    if frame_index < 0:
        raise ValueError("frame_index must be non-negative")
    return (frame_index + 3) // 4


def resolve_reference_indices(num_frames, ref_mode, ref_indices, *, minimum_interval=None):
    if ref_mode == "no_ref":
        if ref_indices is not None:
            raise ValueError("--ref_indices cannot be used with --ref_mode no_ref.")
        return []
    if ref_mode == "codec_iframe" and ref_indices is None:
        raise ValueError("codec_iframe mode requires probed codec I-frame indices.")
    if minimum_interval is None:
        minimum_interval = load_codec_reference_policy()["minimum_reference_interval_input_frames"]
    if ref_indices is None:
        ref_indices = [0]
    ref_indices = sorted(set(ref_indices))
    if not ref_indices:
        raise ValueError(f"--ref_mode {ref_mode} requires at least one reference index.")
    if ref_indices[0] < 0 or ref_indices[-1] >= num_frames:
        raise ValueError(
            f"Reference indices {ref_indices} are invalid for {num_frames} frames."
        )
    if ref_mode == "codec_iframe":
        selected = []
        for index in ref_indices:
            if not selected or index - selected[-1] >= minimum_interval:
                selected.append(index)
        ref_indices = selected
    for left, right in zip(ref_indices, ref_indices[1:]):
        if right - left < minimum_interval:
            raise ValueError(
                f"Reference frame interval must be at least {minimum_interval}, got {left} and {right}."
            )
    latent_indices = [wan_frame_to_latent_index(frame_index) for frame_index in ref_indices]
    if len(set(latent_indices)) != len(latent_indices):
        raise ValueError(
            f"Reference indices map to duplicate Wan latent positions: {ref_indices}."
        )
    return ref_indices


_stream_model_cache = {}

def run_streaming_pipeline(args):
    """Run one-step causal SR with bounded input, VAE and output buffers."""
    if args.wan_block_causal_frames <= 0:
        raise ValueError("--wan_block_causal_frames must be positive.")
    if args.num_inference_steps != 1:
        raise ValueError("--streaming_pipeline currently supports exactly one denoising step.")
    if args.interpolate_fps is not None and args.fps is not None:
        raise ValueError("Use --interpolate_fps alone; --fps only changes playback speed.")

    started = time.perf_counter()
    overhead = {}
    queue_timings = {}
    source_video = args.input_video
    observations = None
    reference_policy = load_codec_reference_policy()
    reference_min_interval = reference_policy["minimum_reference_interval_input_frames"]
    if args.input_temporal_stride > 1:
        output = Path(args.output_video)
        observed_input = output.with_name(output.stem + ".observations.mp4")
        observations = prepare_observations(
            source_video, observed_input, args.input_temporal_stride, policy=reference_policy,
        )
        args.input_video = str(observed_input)
    input_media = probe_media(args.input_video)
    source_has_audio = input_media["has_audio"] or (
        observations is not None and probe_media(source_video)["has_audio"]
    )
    output_fps = args.interpolate_fps if args.interpolate_fps is not None else args.fps
    if output_fps is None:
        output_fps = input_media["fps_exact"]
    if not math.isfinite(output_fps) or output_fps <= 0:
        raise ValueError(f"fps must be positive, got {output_fps}")
    source_reader = VideoData(video_file=args.input_video)
    source_frames = source_reader
    input_num_frames = observations["num_frames"] if observations else (input_media["num_frames"] or len(source_frames))
    source_frames.set_length(input_num_frames)
    if args.num_frames is not None:
        input_num_frames = min(input_num_frames, args.num_frames)
    if input_num_frames < 1:
        raise RuntimeError("Input video has no decodable frames.")
    if args.interpolate_fps is not None:
        interpolated_frame_count(input_num_frames, input_media["fps_exact"], output_fps)
        if args.rife_code_dir is not None and not (Path(args.rife_code_dir) / "video_superres/compute/quality.py").is_file():
            raise FileNotFoundError(f"RIFE scene-cut SSIM module not found: {args.rife_code_dir}")
        for path in (Path(args.rife_checkpoint), Path(args.rife_checkpoint).with_name("IFNet_HDv3.py"),
                     Path(args.rife_eccv_code_dir) / "model/warplayer.py"):
            if not path.is_file():
                raise FileNotFoundError(path)
    replay = None
    if args.simulate_realtime:
        if args.strsr_prefetch_references or args.strsr_prefetch_frames:
            raise ValueError('Realtime replay forbids future reference lookahead')
        if args.ref_mode == 'codec_iframe' or (args.sr_reference_conditioning and not args.streaming_strsr):
            raise ValueError('Realtime replay requires an explicit reference schedule and online generation')
        replay = RealtimeReplay(source_frames, input_num_frames, input_media['fps'], float(output_fps))
        source_frames = replay
    padding_num_frames = (1 - input_num_frames) % 4
    if padding_num_frames and not args.pad_frames_to_vae_length:
        raise ValueError(f"Wan VAE requires frame count = 4n+1, got {input_num_frames}.")
    vae_num_frames = input_num_frames + padding_num_frames
    latent_count = 1 + (vae_num_frames - 1) // 4
    requested_ref_indices = args.ref_indices
    if args.ref_mode == "codec_iframe":
        if requested_ref_indices is not None:
            raise ValueError("--ref_indices cannot be used with --ref_mode codec_iframe.")
        requested_ref_indices = probe_codec_iframe_indices(args.input_video, input_num_frames)
    ref_indices = resolve_reference_indices(
        input_num_frames, args.ref_mode, requested_ref_indices, minimum_interval=reference_min_interval,
    )
    references, reference_source = [], None
    online_reference = None
    reference_queue = None
    sr_compute_intervals = []
    if args.strsr_prefetch_frames < 0 or (args.strsr_prefetch_frames and not args.streaming_strsr):
        raise ValueError("StrSR prefetch requires online StrSR and a nonnegative frame count")
    if args.strsr_prefetch_references < 0 or (args.strsr_prefetch_references and not args.streaming_strsr):
        raise ValueError("Reference prefetch requires online StrSR and a nonnegative capacity")
    if args.streaming_strsr:
        if args.ref_mode not in ("strsr", "codec_iframe") or not args.sr_reference_conditioning:
            raise ValueError("Online StrSR requires strsr/codec_iframe and SR reference conditioning")
        from .streaming_strsr import StreamingStrSR

        online_reference = StreamingStrSR(args)
        reference_source = str(online_reference.output)
    if args.ref_mode in ("strsr", "codec_iframe") and not args.streaming_strsr:
        references, reference_source = generate_strsr_references(args, source_frames, ref_indices)

    overhead["input_and_reference_setup_seconds"] = time.perf_counter() - started
    model_load_started = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    global _stream_model_cache
    key = (tuple(args.dit_path), args.vae_path, args.checkpoint,
           args.sr_residual_sft, args.sr_reference_conditioning)
    if key not in _stream_model_cache:
        pipe = WanVideoPipeline.from_pretrained(
            args.dit_path, args.vae_path, torch_dtype=torch.bfloat16, device="cuda",
        )
        if args.sr_residual_sft:
            pipe.dit.enable_sr_residual_conditioning()
        elif args.sr_reference_conditioning:
            pipe.dit.enable_sr_reference_conditioning()
        load_finetuned_dit(pipe, args.checkpoint)
        _stream_model_cache[key] = pipe
    else:
        pipe = _stream_model_cache[key]
    pipe.device = torch.device(pipe.device)
    if pipe.device.type == "cuda" and pipe.device.index is None:
        pipe.device = torch.device("cuda", torch.cuda.current_device())
    vae_device = torch.device(args.vae_device) if args.vae_device else pipe.device
    if vae_device.type != "cuda" or vae_device.index is None or vae_device.index >= torch.cuda.device_count():
        raise ValueError("VAE requires an explicit visible CUDA device")
    pipe.vae.to(vae_device)
    tiny_decoder = None
    if args.tiny_vae_checkpoint:
        tiny_key = (args.tiny_vae_checkpoint, args.tiny_vae_use_ema, args.tiny_vae_base_weights, str(vae_device))
        if tiny_key not in _stream_model_cache:
            _stream_model_cache[tiny_key] = load_tiny_vae_decoder(
                args.tiny_vae_checkpoint, args.tiny_vae_base_weights,
                args.tiny_vae_taehv_repo, vae_device, args.tiny_vae_use_ema)
        tiny_decoder = _stream_model_cache[tiny_key]
    pipe.dit.eval()
    pipe.vae.eval()
    from .models.wan_inference_runtime import configure_fused_projections
    fusion_report = configure_fused_projections(pipe.dit, args.dit_fused_projections)
    tiny_encoder_stream = None
    if args.tiny_vae_encoder_checkpoint:
        encoder = load_tiny_vae_encoder(
            args.tiny_vae_encoder_checkpoint, args.tiny_vae_base_weights,
            args.tiny_vae_taehv_repo, vae_device,
        )
        tiny_encoder_stream = TinyEncoderStream(encoder, vae_device)
    pipe.dit.set_block_causal_attention(args.wan_block_causal_frames, reference_frames=args.wan_block_causal_reference_frames, latest_reference=args.wan_block_causal_latest_reference)
    if online_reference is not None:
        online_reference.preload()
        if args.strsr_prefetch_frames or args.strsr_prefetch_references or args.strsr_on_arrival or args.strsr_independent_arrival:
            from .streaming_strsr import ReferenceQueue

            # Arrival mode is bounded by input prefetch + current block + one
            # producer-held frame. Do not block input midway through a block.
            capacity = (args.strsr_arrival_capacity if args.strsr_independent_arrival else
                        args.sr_input_prefetch + 4 * args.wan_block_causal_frames + 1
                        if args.strsr_on_arrival else args.strsr_prefetch_references or 2)
            reference_queue = ReferenceQueue(online_reference, capacity=capacity)
    model_loaded = time.perf_counter()

    tile_size = tuple(args.vae_tile_size)
    tile_stride = tuple(args.vae_tile_stride)
    vae_stream = CausalVAEStream(
        pipe.vae, vae_device, args.vae_tiled, tile_size, tile_stride,
        cache_devices=args.vae_cache_devices, decode_tiled=args.vae_decode_tiled,
        decode_chunk_size=args.vae_decode_chunk_size,
        cache_gpu_budget_gib=args.vae_cache_gpu_budget_gib,encode_cache_cpu=args.vae_encode_cache_cpu,
    )
    reference_latents = {}
    def encode_reference(image_tensor):
        if tiny_encoder_stream is not None and args.reference_encoder != "wan":
            return tiny_encoder_stream.reference(image_tensor)
        return pipe.vae.encode(image_tensor, device=vae_device, tiled=args.vae_tiled,
                               tile_size=tile_size, tile_stride=tile_stride)

    timings = {"vae_video_encode_seconds": 0.0, "vae_reference_encode_seconds": 0.0,
               "dit_forward_seconds": 0.0, "vae_decode_seconds": 0.0}
    if args.sr_reference_conditioning:
        timer = time.perf_counter()
        for image, frame_index in zip(references, ref_indices):
            image_tensor = pipe.preprocess_image(image).transpose(0, 1).unsqueeze(0)
            image_tensor = image_tensor.to(dtype=pipe.torch_dtype)
            latent = encode_reference(image_tensor)
            if latent.shape[2] != 1:
                raise ValueError("Reference VAE must produce exactly one latent frame.")
            reference_latents[wan_frame_to_latent_index(frame_index)] = latent[:, :, :1].to("cpu")
        timings["vae_reference_encode_seconds"] = time.perf_counter() - timer
    del references
    context = load_file(args.context_path, device="cpu")["context"].to(
        dtype=pipe.torch_dtype, device=pipe.device
    )
    generator = torch.Generator(device=pipe.device).manual_seed(args.seed)
    # The single residual-SFT step starts at sigma 1 at all Wan shifts.
    sigma = torch.tensor(1.0 if args.sr_residual_sft else args.sigma,
                         dtype=torch.float32, device=pipe.device)
    timestep = torch.full(
        (1,), sigma * 1000,
        dtype=pipe.torch_dtype, device=pipe.device,
    )
    if args.dit_cache_static_condition:
        # main() uses inference_mode; normal copies provide mutation counters.
        with torch.inference_mode(False):
            context, timestep = context.clone(), timestep.clone()
    predictor_budget = args.wan_kv_cache_gpu_budget_gib
    if args.ref_guidance_scale != 1.0 and predictor_budget is not None:
        predictor_budget /= 2
    predictor = WanVideoBlockPredictor(
        pipe.dit, args.wan_kv_cache_cpu_offload, predictor_budget,
        args.wan_kv_cache_devices, args.wan_kv_history_frames,
        cache_static_condition=args.dit_cache_static_condition,
    )
    unconditioned_predictor = (
        WanVideoBlockPredictor(
            pipe.dit, args.wan_kv_cache_cpu_offload, predictor_budget,
            args.wan_kv_cache_devices, args.wan_kv_history_frames,
            cache_static_condition=args.dit_cache_static_condition,
        )
        if args.sr_reference_conditioning and args.ref_guidance_scale != 1.0 else None
    )

    overhead["post_load_setup_seconds"] = time.perf_counter() - model_loaded - timings["vae_reference_encode_seconds"]
    overhead.update(input_read_seconds=0.0, input_resize_seconds=0.0, output_pixels_seconds=0.0, input_wait_seconds=0.0)

    def encode_lr_input(input_frames):
        timer = time.perf_counter()
        if tiny_encoder_stream is not None:
            encoder_pixels, video_tensor = prepare_tiny_video_inputs(
                input_frames, vae_device, condition_dtype=pipe.torch_dtype,
                need_condition=tiny_decoder is not None)
            lr_latents = tiny_encoder_stream.encode(
                encoder_pixels, output_device=pipe.device, input_is_zero_one=True)
            del encoder_pixels
        else:
            if args.gpu_input_preprocess:
                from .streaming_gpu_input import device_video_tensor
                video_tensor = device_video_tensor(input_frames, vae_device, pipe.torch_dtype)
            else:
                video_tensor = pipe.preprocess_video(
                    input_frames, device="cpu", torch_dtype=pipe.torch_dtype)
            lr_latents = vae_stream.encode(video_tensor, output_device=pipe.device)
        lr_latents = lr_latents.to(dtype=pipe.torch_dtype, device=pipe.device)
        torch.cuda.synchronize(pipe.device)
        timings["vae_video_encode_seconds"] += time.perf_counter() - timer
        tiny_condition = None
        if tiny_decoder is not None:
            tiny_condition = torch.nn.functional.interpolate(
                video_tensor.to(device=vae_device, dtype=pipe.torch_dtype),
                size=(video_tensor.shape[2], args.height // tiny_decoder.sr_scale, args.width // tiny_decoder.sr_scale),
                mode="trilinear", align_corners=False,
            )
        del video_tensor
        return lr_latents, tiny_condition

    def sr_frames_from_inputs(prepared):
        emitted = 0
        tiny_state = None
        pending_inputs = []
        next_input_index = 0
        consumed_inputs = 0
        for block_start in range(0, latent_count, args.wan_block_causal_frames):
            block_end = min(block_start + args.wan_block_causal_frames, latent_count)
            input_started = time.perf_counter()
            block_frame_count = 4 * (block_end - block_start) - (3 if block_start == 0 else 0)
            if online_reference is None:
                input_frames = [next(prepared) for _ in range(block_frame_count)]
            else:
                # Causal groups align with this block; lookahead is only for async StrSR.
                lookahead = 0 if args.strsr_prefetch_references else args.strsr_prefetch_frames
                wanted = min(block_frame_count + lookahead, vae_num_frames - consumed_inputs)
                while len(pending_inputs) < wanted:
                    padded, raw = next(prepared)
                    pending_inputs.append((next_input_index, padded, raw))
                    next_input_index += 1
                if reference_queue is not None and not args.strsr_prefetch_references and not args.strsr_on_arrival and not args.strsr_independent_arrival:
                    for idx,_,raw in pending_inputs:
                        if idx in ref_indices and wan_frame_to_latent_index(idx) >= block_start:
                            if not reference_queue.submit(idx,raw,(args.output_crop_width,args.output_crop_height)):
                                break
                input_frames = [item[1] for item in pending_inputs[:block_frame_count]]
                current_references = [(idx,raw) for idx,_,raw in pending_inputs
                                      if idx in ref_indices and block_start <= wan_frame_to_latent_index(idx) < block_end]
                pending_inputs = pending_inputs[block_frame_count:]
                consumed_inputs += block_frame_count
            overhead["input_wait_seconds"] += time.perf_counter() - input_started
            if args.encode_before_reference_wait:
                encode_started = time.perf_counter()
                lr_latents, tiny_condition = encode_lr_input(input_frames)
                del input_frames
                sr_compute_intervals.append(dict(block_start=block_start, stage='video_encode',
                                                 start=encode_started, end=time.perf_counter()))
            if online_reference is not None:
                reference_latents.clear()
                for frame_index, raw in current_references:
                    torch.cuda.synchronize(pipe.device)
                    image = (reference_queue.get if reference_queue is not None else online_reference.generate)(frame_index, raw,
                                (args.output_crop_width, args.output_crop_height))
                    image = pad_reference_image(image, args.output_crop_width, args.output_crop_height,
                                                args.width, args.height, reference_source)
                    stamp = time.perf_counter()
                    image_tensor = pipe.preprocess_image(image).transpose(0,1).unsqueeze(0).to(dtype=pipe.torch_dtype)
                    latent = encode_reference(image_tensor)
                    if latent.shape[2] != 1:
                        raise ValueError("Reference VAE must produce one latent frame")
                    reference_latents[wan_frame_to_latent_index(frame_index)] = latent[:,:,:1].to("cpu")
                    torch.cuda.synchronize(pipe.device)
                    timings["vae_reference_encode_seconds"] += time.perf_counter()-stamp
                    del image_tensor,latent,image
                    print(f"Online StrSR reference frame {frame_index}, latent {wan_frame_to_latent_index(frame_index)}", flush=True)
                del current_references
            timer = time.perf_counter()
            sr_compute_started = timer
            if not args.encode_before_reference_wait:
                lr_latents, tiny_condition = encode_lr_input(input_frames)
                del input_frames
            ref_mask = torch.zeros((lr_latents.shape[0], lr_latents.shape[2]), dtype=torch.bool, device=lr_latents.device)
            ref_block = None
            if args.sr_reference_conditioning:
                ref_block = torch.zeros_like(lr_latents)
                for latent_index in range(block_start, block_end):
                    if latent_index in reference_latents:
                        ref_mask[:, latent_index-block_start] = True
                        ref_block[:, :, latent_index - block_start] = reference_latents[latent_index].to(pipe.device)[:, :, 0]
            if args.sr_residual_sft:
                state = torch.randn(lr_latents.shape, dtype=lr_latents.dtype,
                                    device=pipe.device, generator=generator)
            elif args.add_lr_noise:
                noise = torch.randn(lr_latents.shape, dtype=lr_latents.dtype,
                                    device=pipe.device, generator=generator)
                state = (1.0 - args.sigma) * lr_latents + args.sigma * noise
            else:
                state = lr_latents
            if args.sr_residual_sft:
                conditioned = torch.cat([state, lr_latents, ref_block], dim=1)
            elif args.sr_reference_conditioning:
                conditioned = torch.cat([state, ref_block], dim=1)
            else:
                conditioned = state
            timer = time.perf_counter()
            prediction = predictor.predict(conditioned, timestep, context, sr_reference_mask=ref_mask)
            if unconditioned_predictor is not None:
                if args.sr_residual_sft:
                    unconditioned = torch.cat([state, lr_latents, torch.zeros_like(ref_block)], dim=1)
                else:
                    unconditioned = torch.cat([state, torch.zeros_like(ref_block)], dim=1)
                unconditioned_prediction = unconditioned_predictor.predict(unconditioned, timestep, context, sr_reference_mask=torch.zeros_like(ref_mask))
                prediction = unconditioned_prediction + args.ref_guidance_scale * (
                    prediction - unconditioned_prediction
                )
            if args.sr_residual_sft:
                velocity = (state - prediction) / sigma
                hr_latents = lr_latents - sigma * velocity
            else:
                hr_latents = state - sigma * prediction
            torch.cuda.synchronize(pipe.device)
            timings["dit_forward_seconds"] += time.perf_counter() - timer
            del conditioned, state, prediction, lr_latents, ref_block
            timer = time.perf_counter()
            if tiny_decoder is not None:
                decoded, tiny_state = tiny_decoder(
                    hr_latents.to(vae_device), tiny_condition, state=tiny_state, clamp_output=True,
                )
                decoded = decoded.mul(2).sub(1)
                if args.sr_rife_transfer == 'cpu':
                    decoded = decoded.to("cpu")
                del tiny_condition
            else:
                decoded = vae_stream.decode(hr_latents, output_device=vae_device if args.sr_rife_transfer == 'cuda' else 'cpu')
            torch.cuda.synchronize(vae_device)
            timings["vae_decode_seconds"] += time.perf_counter() - timer
            del hr_latents
            sr_compute_intervals.append(dict(block_start=block_start,start=sr_compute_started,end=time.perf_counter()))
            tensor_pixels = None
            if args.sr_rife_transfer == 'cuda':
                pixels_started = time.perf_counter()
                # Preserve the legacy uint8 truncation before RIFE, rather than
                # changing its input to unquantized decoder floats.
                tensor_pixels = decoded[0].float().add(1).mul(127.5).clamp(0, 255).byte()
                tensor_pixels = tensor_pixels[:, :, :args.output_crop_height, :args.output_crop_width].permute(1, 0, 2, 3).contiguous()
                # Publish ready tensors across producer/consumer threads.
                torch.cuda.synchronize(vae_device)
                overhead["output_pixels_seconds"] += time.perf_counter() - pixels_started
            for frame_index in range(decoded.shape[2]):
                if emitted >= input_num_frames:
                    break
                if tensor_pixels is not None:
                    yield tensor_pixels[frame_index]
                    emitted += 1
                    continue
                pixels_started = time.perf_counter()
                pixels = (
                    decoded[0, :, frame_index].float().add(1).mul(127.5)
                    .clamp(0, 255).byte().permute(1, 2, 0).contiguous().numpy()
                )
                output_frame = Image.fromarray(pixels, mode="RGB").crop(
                    (0, 0, args.output_crop_width, args.output_crop_height)
                )
                overhead["output_pixels_seconds"] += time.perf_counter() - pixels_started
                yield output_frame
                emitted += 1
            print(f"Streaming SR latent block {block_end}/{latent_count}, output frames {emitted}/{input_num_frames}", flush=True)
        if emitted != input_num_frames:
            raise RuntimeError(f"Streaming SR emitted {emitted} frames; expected {input_num_frames}.")

    reference_submissions = []
    def reference_arrived(index, image):
        if index in ref_indices:
            if not reference_queue.submit(index, image, (args.output_crop_width, args.output_crop_height)):
                raise RuntimeError('Arrival reference queue exceeded the bounded input pipeline')
            reference_submissions.append(dict(index=index,
                submitted_seconds=time.perf_counter() - replay.started if replay is not None else None))

    def sr_frames():
        reference_reader = None
        input_kwargs = dict(include_source=online_reference is not None,
                            on_frame=reference_arrived if args.strsr_on_arrival and not args.strsr_independent_arrival else None)
        if args.gpu_input_preprocess:
            from .streaming_gpu_input import gpu_prepared_video_frames
            inputs = gpu_prepared_video_frames(
                source_frames, input_num_frames, vae_num_frames, args.wan_block_causal_frames,
                (args.output_crop_width, args.output_crop_height), (args.width, args.height),
                overhead, vae_device, **input_kwargs)
        else:
            inputs = prepared_video_frames(
                source_frames, input_num_frames, vae_num_frames,
                (args.output_crop_width, args.output_crop_height),
                (args.width, args.height), overhead, **input_kwargs)
        try:
            if args.strsr_independent_arrival:
                # Separate decoder and shared arrival clock: SR queue backpressure
                # cannot postpone an eligible reference, unless the bounded
                # reference queue itself is full or the StrSR worker is busy.
                reference_reader = VideoData(video_file=args.input_video)
                replay.start()
                def read_arrived_reference(index):
                    image = replay.read_reference(index, reference_reader.__getitem__, reference_queue.stopped)
                    reference_submissions.append(dict(index=index,
                        submitted_seconds=time.perf_counter() - replay.started))
                    return image
                reference_queue.start(ref_indices, read_arrived_reference,
                                      (args.output_crop_width, args.output_crop_height))
            elif args.strsr_prefetch_references:
                # Separate reader: never seek the SR decoder from another thread.
                # Start inside the timed stream, not during model loading.
                reference_reader = VideoData(video_file=args.input_video)
                reference_queue.start(ref_indices, reference_reader.__getitem__,
                                      (args.output_crop_width, args.output_crop_height))
            with torch.cuda.device(pipe.device), torch.inference_mode(), _prefetched(inputs, args.sr_input_prefetch, stats=queue_timings, name='input') as prepared:
                yield from sr_frames_from_inputs(prepared)
        finally:
            if reference_queue is not None:
                reference_queue.close()
            if reference_reader is not None:
                reference_reader.close()
            source_reader.close()
            if online_reference is not None:
                online_reference.close()

    os.makedirs(os.path.dirname(os.path.abspath(args.output_video)), exist_ok=True)
    ffmpeg_params = ["-crf", str(args.output_crf)]
    if args.output_preset:
        ffmpeg_params.extend(["-preset", args.output_preset])
    output_profile = None
    if args.output_pix_fmt == "yuv420p" and args.output_profile:
        output_profile = args.output_profile
        ffmpeg_params.extend(["-profile:v", output_profile])
    rife_device = torch.device(args.rife_device) if args.rife_device else torch.device(pipe.device)
    if args.rife_sr_prefetch < 0:
        raise ValueError("RIFE SR prefetch must be nonnegative")
    if args.rife_device or args.rife_sr_prefetch or args.sr_rife_transfer == 'cuda':
        if args.interpolate_fps is None:
            raise ValueError("Separate-device RIFE requires interpolation")
        if rife_device.type != "cuda" or rife_device.index is None or rife_device.index >= torch.cuda.device_count():
            raise ValueError("RIFE requires an explicit visible CUDA device")
        if args.rife_sr_prefetch and rife_device == torch.device(pipe.device):
            raise ValueError("Concurrent SR chunk prefetch requires a separate RIFE GPU")
    if args.sr_rife_transfer == "cuda" and vae_device != rife_device:
        if not torch.cuda.can_device_access_peer(vae_device.index, rife_device.index):
            raise ValueError("GPU tensor transfer requires peer access. Use --sr_rife_transfer cpu.")
    video_encode_started = time.perf_counter()
    rife_model_family = None
    rife_stats = {}
    if args.interpolate_fps is None:
        save_video_profiled(sr_frames(), args.output_video, fps=output_fps, quality=None,
                            ffmpeg_params=ffmpeg_params, codec=args.output_codec, pix_fmt=args.output_pix_fmt,
                            macro_block_size=1, timing=overhead, prefix="final", replay=replay,
                            async_output=args.async_video_output, async_output_slots=args.async_output_slots)
        output_num_frames = input_num_frames
    else:
        rife_load_started = time.perf_counter()
        with torch.cuda.device(rife_device):
            rife_model, similarity_fn, rife_model_family = load_rife425(
                args.rife_code_dir, args.rife_eccv_code_dir, args.rife_checkpoint
            )
        if torch.device(rife_model.device) != rife_device:
            raise ValueError(f"RIFE loaded on {rife_model.device}, expected {rife_device}")
        overhead["rife_load_seconds"] = time.perf_counter() - rife_load_started
        rife_events = []
        rife_inference = rife_model._inference

        def timed_rife_inference(image0, image1, timestep):
            # Events run on the producer's CUDA stream and exclude CPU encoding
            # and upstream SR work. Read after all output transfers complete.
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            result = rife_inference(image0, image1, timestep)
            end.record()
            rife_events.append((begin, end))
            return result

        rife_model._inference = timed_rife_inference

        def profile_rife_method(method):
            def measured(*positional, **keywords):
                begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
                begin.record(); result = method(*positional, **keywords); end.record()
                rife_events.append((begin, end))
                return result
            return measured
        for method_name in ['_inference_batch', '_features']:
            if hasattr(rife_model, method_name):
                setattr(rife_model, method_name, profile_rife_method(getattr(rife_model, method_name)))

        def sr_chunks():
            frames = sr_frames()
            emitted = 0
            try:
                for start in range(0, latent_count, args.wan_block_causal_frames):
                    end = min(start + args.wan_block_causal_frames, latent_count)
                    count = min(4 * (end - start) - (3 if start == 0 else 0),
                                input_num_frames - emitted)
                    chunk = list(islice(frames, count))
                    if len(chunk) != count:
                        raise RuntimeError("SR chunk ended before its declared frame count")
                    emitted += count
                    yield chunk
                # Resume the generator's final accounting and close its worker.
                if next(frames, None) is not None:
                    raise RuntimeError("SR produced extra frames")
            finally:
                frames.close()

        def parallel_arbitrary_frames():
            with torch.cuda.device(rife_device), _prefetched(
                sr_chunks(), args.rife_sr_prefetch, stats=queue_timings, name='sr_to_rife'
            ) as chunks:
                yield from stream_interpolated_frames(
                    chain.from_iterable(chunks), input_num_frames, input_media['fps_exact'], output_fps,
                    rife_model, similarity_fn, stats=rife_stats,
                    scene_cut_threshold=args.rife_scene_cut_threshold,
                    pair_batch_size=args.rife_timestep_batch_size, cache_features=args.rife_feature_cache,
                    pair_window=args.rife_pair_window,
                    emit_first_frame=args.rife_immediate_first_frame,
                    async_output=args.async_video_output and args.sr_rife_transfer == 'cuda')
        output_frames = parallel_arbitrary_frames()
        interpolation_mode = 'chunk_exact_rational_cfr'
        # With a separate RIFE device, a bounded SR producer runs on GPU0;
        # interpolation consumes its chunks on the selected RIFE GPU.
        with _prefetched(output_frames, args.rife_prefetch, stats=queue_timings, name='rife_to_output') as frames:
            save_video_profiled(frames, args.output_video, fps=output_fps, quality=None,
                                ffmpeg_params=ffmpeg_params, codec=args.output_codec, pix_fmt=args.output_pix_fmt,
                                macro_block_size=1, timing=overhead, prefix="final", replay=replay,
                            async_output=args.async_video_output, async_output_slots=args.async_output_slots)
        torch.cuda.synchronize(pipe.device)
        torch.cuda.synchronize(rife_device)
        timings["rife_forward_cuda_seconds"] = sum(
            begin.elapsed_time(end) for begin, end in rife_events
        ) / 1000
        output_num_frames = interpolated_frame_count(
            input_num_frames, input_media["fps_exact"], output_fps
        )
    streaming_processing_seconds = time.perf_counter() - video_encode_started
    audio_started = time.perf_counter()
    audio_mode = "none"
    if source_has_audio:
        audio_mode = mux_source_audio(args.output_video, source_video)
    overhead["audio_mux_seconds"] = time.perf_counter() - audio_started
    finished = time.perf_counter()
    metadata = {
        "input_video": os.path.abspath(source_video),
        "model_input_video": os.path.abspath(args.input_video),
        "observations": observations,
        "input_fps_rational": str(input_media["fps_exact"]),
        "model_input_stream": {key: input_media[key] for key in ("width", "height", "codec", "pix_fmt")},
        "output_video": os.path.abspath(args.output_video),
        "checkpoint": os.path.abspath(args.checkpoint),
        "base_dit_paths": [os.path.abspath(path) for path in args.dit_path],
        "streaming_pipeline": True,
        "pipeline_queue_timings": queue_timings,
        "realtime_replay": replay.summary() if replay is not None else None,
        "strsr_on_arrival": args.strsr_on_arrival,
        "strsr_independent_arrival": args.strsr_independent_arrival,
        "strsr_arrival_capacity": args.strsr_arrival_capacity,
        "encode_before_reference_wait": args.encode_before_reference_wait,
        "strsr_reference_submissions": reference_submissions,
        "sr_rife_transfer": args.sr_rife_transfer,
        "encoder_type": "causal_taew22" if args.tiny_vae_encoder_checkpoint else "wan_original",
        "tiny_vae_encoder_checkpoint": args.tiny_vae_encoder_checkpoint,
        "tiny_encoder_reference_encoding": bool(args.tiny_vae_encoder_checkpoint) and args.reference_encoder != "wan",
        "reference_encoder_type": "causal_taew22" if args.tiny_vae_encoder_checkpoint and args.reference_encoder != "wan" else "wan_original",
        "decoder_type": "conditional_taew22_super" if args.tiny_vae_checkpoint else "wan_original",
        "tiny_vae_checkpoint": args.tiny_vae_checkpoint,
        "tiny_vae_use_ema": args.tiny_vae_use_ema if args.tiny_vae_checkpoint else None,
        "vae_decode_chunk_size": args.vae_decode_chunk_size,
        "sr_input_prefetch": args.sr_input_prefetch,
        "streaming_latent_block_frames": args.wan_block_causal_frames,
        "operation": "flow_matching_lr_to_hr",
        "sigma": args.sigma,
        "num_inference_steps": args.num_inference_steps,
        "add_lr_noise": args.add_lr_noise,
        "sr_residual_sft": args.sr_residual_sft,
        "seed": args.seed,
        "width": args.width,
        "height": args.height,
        "output_crop_width": args.output_crop_width,
        "output_crop_height": args.output_crop_height,
        "fps": float(output_fps),
        "output_fps_rational": str(output_fps),
        "input_fps": input_media["fps"],
        "input_has_audio": source_has_audio,
        "audio_mode": audio_mode,
        "num_frames": output_num_frames,
        "vae_input_num_frames": vae_num_frames,
        "padding_num_frames": padding_num_frames,
        "interpolation": "official_practical_rife_4.25_streaming" if args.interpolate_fps is not None else None,
        "interpolation_schedule": interpolation_mode if args.interpolate_fps is not None else None,
        "rife_scene_cut_threshold": args.rife_scene_cut_threshold,
        "rife_prefetch": args.rife_prefetch,
        "rife_timestep_batch_size": args.rife_timestep_batch_size,
        "rife_pair_window": args.rife_pair_window,
        "rife_immediate_first_frame": rife_stats.get('immediate_first_frame', False),
        "rife_feature_cache": args.rife_feature_cache,
        "async_video_output": args.async_video_output,
        "async_output_slots": args.async_output_slots,
        "output_preset": args.output_preset,
        "rife_stats": rife_stats if args.interpolate_fps is not None else None,
        "rife_model_family": rife_model_family,
        "rife_checkpoint": os.path.abspath(args.rife_checkpoint) if args.interpolate_fps is not None else None,
        "output_codec": args.output_codec,
        "output_crf": args.output_crf,
        "output_profile": output_profile,
        "output_pix_fmt": args.output_pix_fmt,
        "vae_tiled": args.vae_tiled,
        "vae_decode_tiled": args.vae_decode_tiled,
        "vae_tile_size": args.vae_tile_size,
        "vae_tile_stride": args.vae_tile_stride,
        "vae_cache_devices": args.vae_cache_devices,
        "sr_reference_conditioning": args.sr_reference_conditioning,
        "wan_block_causal_frames": args.wan_block_causal_frames,
        "wan_streaming_dit": True,
        "wan_kv_cache_cpu_offload": args.wan_kv_cache_cpu_offload,
        "wan_kv_cache_gpu_budget_gib": args.wan_kv_cache_gpu_budget_gib,
        "wan_kv_cache_devices": args.wan_kv_cache_devices,
        "wan_kv_history_frames": args.wan_kv_history_frames,
        "wan_block_causal_reference_frames": args.wan_block_causal_reference_frames,
        "wan_block_causal_latest_reference": args.wan_block_causal_latest_reference,
        "ref_mode": args.ref_mode,
        "ref_indices": ref_indices,
        "codec_iframe_candidates": requested_ref_indices if args.ref_mode == "codec_iframe" else None,
        "codec_iframe_min_interval": reference_min_interval if args.ref_mode == "codec_iframe" else None,
        "reference_latent_indices": [wan_frame_to_latent_index(i) for i in ref_indices],
        "reference_latent_mapping": "causal_1_plus_4n",
        "ref_guidance_scale": args.ref_guidance_scale,
        "reference_source": reference_source,
        "streaming_strsr": args.streaming_strsr,
        "strsr_prefetch_frames": args.strsr_prefetch_frames,
        "strsr_prefetch_references": args.strsr_prefetch_references,
        "gpu_input_preprocess": args.gpu_input_preprocess,
        "dit_fused_projections": fusion_report,
        "dit_condition_cache": {k: v for k, v in (predictor.condition_cache or {}).items() if k in ('hits', 'misses')},
        "strsr_fast_io": args.strsr_fast_io,
        "strsr_shared_memory": args.strsr_shared_memory,
        "strsr_tile_batch_size": args.strsr_tile_batch_size,
        "strsr_tile_layout": args.strsr_tile_layout,
        "strsr_merge_lora": args.strsr_merge_lora,
        "strsr_compile": args.strsr_compile,
        "dit_device": str(pipe.device),
        "vae_device": str(vae_device),
        "vae_device_uuid": str(getattr(torch.cuda.get_device_properties(vae_device), "uuid", "unknown")),
        "vae_gpu_peak_memory_gib": torch.cuda.max_memory_allocated(vae_device)/1024**3,
        "rife_device": str(rife_device),
        "rife_device_uuid": str(getattr(torch.cuda.get_device_properties(rife_device),"uuid","unknown")),
        "rife_sr_prefetch": args.rife_sr_prefetch,
        "rife_gpu_peak_memory_gib": torch.cuda.max_memory_allocated(rife_device)/1024**3,
        "strsr_async_wait_seconds": reference_queue.wait_seconds if reference_queue else None,
        "strsr_reference_wait_intervals": reference_queue.wait_intervals if reference_queue else None,
        "strsr_peak_pending": reference_queue.peak_pending if reference_queue else None,
        "sr_compute_intervals": sr_compute_intervals,
        "strsr_timings": online_reference.stats if online_reference is not None else None,
        "memory_scope": "main process only; StrSR worker peak is reported separately" if online_reference else "main process",
        "model_load_seconds": model_loaded - model_load_started,
        "pipeline_elapsed_seconds": finished - started,
        "streaming_processing_seconds": streaming_processing_seconds,
        "max_cuda_memory_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "overhead_timings": overhead,
        **timings,
    }
    with open(args.output_video + ".json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


@torch.inference_mode()
def main(args=None):
    if args is None:
        from .__main__ import main as launch

        return launch(manual=True)
    if not math.isfinite(args.rife_scene_cut_threshold) or not -1 <= args.rife_scene_cut_threshold <= 1:
        raise ValueError("RIFE scene-cut SSIM threshold must be finite and within [-1, 1]")
    if args.vae_decode_chunk_size < 1:
        raise ValueError("VAE decode chunk size must be positive.")
    if args.sr_input_prefetch < 0:
        raise ValueError("SR input prefetch must be non-negative.")
    if args.rife_timestep_batch_size < 1 or args.async_output_slots < 2:
        raise ValueError('Need positive RIFE timestep batch and at least two output slots')
    if args.rife_pair_window < 0:
        raise ValueError('RIFE pair window must be nonnegative')
    if args.rife_pair_window and args.interpolate_fps is None:
        raise ValueError('Pair-window scheduling requires streaming official RIFE4.25 interpolation')
    if args.rife_prefetch < 0:
        raise ValueError("RIFE prefetch must be nonnegative.")
    if args.vae_decode_tiled is None:
        args.vae_decode_tiled = args.vae_tiled
    if args.wan_kv_history_frames is not None and args.wan_kv_history_frames <= 0:
        raise ValueError("KV history must be a positive number of latent frames.")
    if args.wan_kv_cache_gpu_budget_gib is not None:
        if args.wan_kv_cache_cpu_offload or not 0 < args.wan_kv_cache_gpu_budget_gib < float("inf"):
            raise ValueError("A GPU KV budget must be finite and positive and cannot be combined with full CPU offload.")
    if args.wan_kv_cache_devices:
        if args.wan_kv_cache_gpu_budget_gib is None or args.wan_kv_cache_cpu_offload:
            raise ValueError("Peer GPU KV storage requires a primary GPU budget and no CPU offload.")
        if len(set(args.wan_kv_cache_devices)) != len(args.wan_kv_cache_devices) or any(
            device < 1 or device >= torch.cuda.device_count() for device in args.wan_kv_cache_devices
        ):
            raise ValueError("Peer KV devices must be distinct visible CUDA devices other than device 0.")
    if args.vae_cache_devices:
        if len(set(args.vae_cache_devices)) != len(args.vae_cache_devices) or any(
            device < 0 or device >= torch.cuda.device_count() for device in args.vae_cache_devices
        ):
            raise ValueError("VAE cache devices must be distinct visible CUDA devices (0 is allowed).")
    if args.wan_block_causal_frames <= 0:
        raise ValueError("--wan_block_causal_frames must be positive.")
    if args.wan_block_causal_latest_reference and args.wan_block_causal_reference_frames:
        raise ValueError("Latest-reference memory cannot be combined with a fixed prefix.")
    if not 0 <= args.wan_block_causal_reference_frames <= args.wan_block_causal_frames:
        raise ValueError("Pinned reference frames must be between 0 and the causal block size.")
    if not 0.0 < args.sigma <= 1.0:
        raise ValueError(f"sigma must be in (0, 1], got {args.sigma}")
    if args.tiny_vae_checkpoint and Path(args.tiny_vae_checkpoint).suffix.lower() == ".safetensors":
        raise ValueError("--tiny_vae_checkpoint requires a PyTorch checkpoint for a standard-width Tiny decoder.")
    for path in (
        args.input_video,
        args.checkpoint,
        args.vae_path,
        args.context_path,
        *args.dit_path,
    ):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
    if args.tiny_vae_checkpoint:
        for path in (args.tiny_vae_checkpoint, args.tiny_vae_base_weights, args.tiny_vae_taehv_repo):
            if not path or not os.path.exists(path):
                raise FileNotFoundError(path)
    if args.tiny_vae_encoder_checkpoint:
        if args.vae_tiled:
            raise ValueError("Tiny encoder does not support spatial tiling.")
        for path in (args.tiny_vae_encoder_checkpoint, args.tiny_vae_base_weights, args.tiny_vae_taehv_repo):
            if not path or not os.path.exists(path):
                raise FileNotFoundError(path)
    if args.sr_rife_transfer == 'cuda' and args.interpolate_fps is None:
        raise ValueError('CUDA SR/RIFE transfer requires interpolation.')
    if args.strsr_independent_arrival and (not args.simulate_realtime or not args.streaming_strsr
            or not args.strsr_on_arrival or args.strsr_arrival_capacity < 1):
        raise ValueError('Independent arrival requires realtime replay, online arrival StrSR and a positive capacity')
    if args.strsr_compile and not args.strsr_merge_lora:
        raise ValueError('--strsr_compile requires --strsr_merge_lora')
    if (args.strsr_merge_lora or args.strsr_compile) and not args.streaming_strsr:
        raise ValueError('StrSR merge/compile options require --streaming_strsr')
    if args.strsr_on_arrival and (not args.streaming_strsr
                                 or args.strsr_prefetch_frames or args.strsr_prefetch_references):
        raise ValueError('Arrival StrSR requires online streaming generation with both lookahead modes disabled')
    if os.path.abspath(args.input_video) == os.path.abspath(args.output_video):
        raise ValueError("Input and output video paths must be different.")
    if os.path.splitext(args.output_video)[1].lower() != ".mp4":
        raise ValueError("SR output video must use the .mp4 container.")
    if not 0 <= args.output_crf <= 51:
        raise ValueError(f"SR output CRF must be in [0, 51], got {args.output_crf}.")
    if args.ref_mode != "no_ref" and not args.sr_reference_conditioning:
        raise ValueError(
            "Reference modes require --sr_reference_conditioning."
        )
    if args.sr_residual_sft and not args.sr_reference_conditioning:
        raise ValueError("--sr_residual_sft requires --sr_reference_conditioning.")
    if not math.isfinite(args.ref_guidance_scale) or args.ref_guidance_scale < 0:
        raise ValueError("--ref_guidance_scale must be finite and nonnegative.")
    if args.output_crop_width is None or args.output_crop_height is None:
        raise ValueError("--output_crop_width and --output_crop_height are required.")
    if min(args.width, args.height, args.output_crop_width, args.output_crop_height) < 1:
        raise ValueError("Internal and output dimensions must be positive.")
    if args.output_crop_width > args.width or args.output_crop_height > args.height:
        raise ValueError("Output crop dimensions cannot exceed internal dimensions.")
    if not args.sr_reference_conditioning and args.ref_guidance_scale != 1.0:
        raise ValueError(
            "--ref_guidance_scale requires --sr_reference_conditioning."
        )

    if args.num_frames is not None and args.num_frames < 1:
        raise ValueError("--num_frames must be positive.")
    if args.input_temporal_stride < 1:
        raise ValueError("--input_temporal_stride must be positive.")
    return run_streaming_pipeline(args)
