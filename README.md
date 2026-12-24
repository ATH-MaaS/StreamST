# Stream-STVSR: Real-Time Streaming Space-Time Video Super-Resolution with Diffusion Models

[![arXiv 2612.14373](https://img.shields.io/badge/arXiv-2612.14373-b31b1b.svg)](https://arxiv.org/abs/2612.14373)
[![License · CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-16796f.svg)](LICENSE)
[![Hugging Face · Model Weights](https://img.shields.io/badge/🤗%20Hugging%20Face-Model%20Weights-yellow)](https://huggingface.co/ATH-MaaS/Stream-STVSR)

[![Stream-STVSR speed and quality compared with other methods, alongside a VideoLQ frame before and after restoration](docs/assets/teaser.png)](docs/assets/teaser.png)

Space-time video super-resolution (STVSR) aims to increase both the spatial resolution and frame rate of a video. Existing diffusion models restore fine detail, but their computational cost makes it difficult to process continuous video streams in real time. To address this challenge, we introduce Stream-STVSR. To our knowledge, it is the first diffusion-based framework for real-time streaming STVSR. Stream-STVSR uses block-causal modeling to gather temporal context, restores input frames to high resolution in a single step, and uses the restored frames to guide the generation of intermediate frames.

We introduce rolling reference memory (RRM) and image prior distillation (IPD) to draw on the spatial priors of image super-resolution models. RRM enhances selected input frames with an image super-resolution model and retains the latest reference so that subsequent chunks can use it even after it leaves the history window. IPD transfers spatial priors from an image super-resolution teacher to the video model, improving detail recovery and perceptual quality. On synthetic and real-world benchmarks, Stream-STVSR achieves competitive perceptual quality while delivering 1080p video at 48 FPS in real time. Its processing throughput is 40.3× that of OSDEnhancer, an existing diffusion-based STVSR method.

## Installation

The default Stream-STVSR setup uses Linux, Python 3.10+, and two NVIDIA GPUs. See [`pyproject.toml`](pyproject.toml) for the main dependencies. Install PyTorch 2.6+ and [FlashAttention 3](https://github.com/Dao-AILab/flash-attention) for your CUDA environment, then install Stream-STVSR from the repository root.

```bash
pip install -e .
```

Stream-STVSR uses [StrSR](https://github.com/jkwang28/StrSR) to generate reference frames. From the `Stream-STVSR/` repository root, clone StrSR into the `Stream-STVSR-StrSR/` subdirectory.

```bash
git clone https://github.com/jkwang28/StrSR.git Stream-STVSR-StrSR
```

Follow the [StrSR installation guide](https://github.com/jkwang28/StrSR#environment) in your preferred Python environment. Stream-STVSR uses `.venv-strsr/bin/python` by default. To use a different interpreter, pass its path with `--strsr_python_executable` when running Stream-STVSR.

In `Stream-STVSR-StrSR/`, find the inference script (`test_*.py`) that matches your base model. Create a symlink named `reference.py` pointing to that script in the same directory, or pass the script path directly with `--strsr_script_path`.

```text
Stream-STVSR/
├── stream_stvsr/
└── Stream-STVSR-StrSR/  # StrSR source code
    ├── HYPIR/
    └── reference.py
```

## Model weights

| Model | Description | Download |
| --- | --- | --- |
| Stream-STVSR | Video super-resolution and frame interpolation | [Hugging Face](https://huggingface.co/ATH-MaaS/Stream-STVSR) |
| StrSR | Reference frame generation | [Official repository](https://github.com/jkwang28/StrSR#models) |

## Model preparation

Copy the `pretrained_models/` folder from the Stream-STVSR download to the repository root. Then add the [StrSR](https://github.com/jkwang28/StrSR#models) weights under `pretrained_models/StrSR/`. Place the 4B base model in `base_model/`, Qwen3-VL-4B-Instruct in `qwen/`, and the matching StrSR checkpoint in `checkpoints/`.

```text
pretrained_models/
├── Wan2.2-TI2V-5B/
│   ├── diffusion_pytorch_model-00001-of-00003.safetensors
│   ├── diffusion_pytorch_model-00002-of-00003.safetensors
│   ├── diffusion_pytorch_model-00003-of-00003.safetensors
│   └── Wan2.2_VAE.pth
├── Stream-STVSR/
│   ├── dit.safetensors
│   ├── empty_context.safetensors
│   ├── tiny_encoder.pt
│   └── tiny_decoder.pt
├── taehv/
│   └── taew2_2_super.pth
├── rife425/
│   ├── flownet.pkl
│   └── IFNet_HDv3.py
└── StrSR/
    ├── base_model/
    ├── qwen/
    └── checkpoints/
        ├── state_dict.pth
        └── projector.pth
```

## Quick start

### Run the demo

Once the models are in place, run the following command from the repository root to enhance [`sample/sample.mp4`](sample/sample.mp4) from 640 × 360 at 25 FPS to 2560 × 1440 at 50 FPS.

```bash
python -m stream_stvsr.demo
```

| Output path | Contents |
| --- | --- |
| `outputs/sample/restored.mp4` | 2560 × 1440 video at 50 FPS, encoded with `libx264`, `yuv444p`, and `CRF 0` by default |
| `outputs/sample/restored.mp4.json` | Input and output properties, reference indices, interpolation statistics, stage timings, and peak GPU memory use |
| `outputs/sample/references/sample/` | StrSR reference frames and `worker.log`, which points to the full diagnostics in the system temporary directory |

Use a fresh output directory for each run. StrSR requires an empty reference directory for the current clip. For a second run, append `--output_video outputs/sample-02/restored.mp4` to keep the new video, metadata, and references together.

### Choose a resolution and frame rate

For a 960 × 540 clip at 30 FPS named `clip.mp4`, this command produces 1920 × 1080 video at 60 FPS.

```bash
python -m stream_stvsr.demo \
  --input_video clip.mp4 \
  --output_video outputs/clip-1080p/restored.mp4 \
  --output_crop_width 1920 --output_crop_height 1080 \
  --interpolate_fps 60
```

- Set the final dimensions with `--output_crop_width` and `--output_crop_height`. Match the input aspect ratio. The demo pads the video internally and crops it back to the requested size after restoration.
- Set the output frame rate with `--interpolate_fps`. It must exceed the input frame rate. Conversions such as 24 → 60 FPS also work. For elapsed processing time, see `pipeline_elapsed_seconds` in the JSON file.
- Choose an output path with `--output_video`. It must end in `.mp4` and differ from the input path.

## Citation

If you use Stream-STVSR in your research, please cite [the paper](https://arxiv.org/abs/2612.14373).

```bibtex
@article{sun2026stream-stvsr,
  title   = {{Stream-STVSR}: Real-Time Streaming Space-Time Video Super-Resolution with Diffusion Models},
  author  = {Sun, Peilin and Wang, Guo-Hua and Chen, Xiaohao and Chen, Qing-Guo and Xu, Zhao and Luo, Weihua},
  journal = {arXiv preprint arXiv:2612.14373},
  year    = {2026}
}
```

## License and acknowledgments

The Stream-STVSR source code and model weights are licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en).

Stream-STVSR is intended for academic research only. The license prohibits all commercial use of the source code and model weights.

Third-party code and models retain their respective licenses.

We thank the teams behind [Wan2.2](https://github.com/Wan-Video/Wan2.2), [TAEHV](https://github.com/madebyollin/taehv), [StrSR](https://github.com/jkwang28/StrSR), and [Practical-RIFE](https://github.com/hzwer/Practical-RIFE).
