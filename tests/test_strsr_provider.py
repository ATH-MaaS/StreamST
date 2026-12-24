"""CPU checks for the boundary between Stream-STVSR and an external StrSR script."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from stream_stvsr.streaming_strsr import (
    StreamingStrSR,
    _create_strsr_model,
    _load_strsr_provider,
    generate_strsr_references,
)


class StrSRProviderTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.script = self.root / "reference.py"
        self.args = SimpleNamespace(
            strsr_python_executable=sys.executable, strsr_script_path=str(self.script),
            strsr_base_model_path=temp.name, strsr_qwen_model_path=temp.name,
            strsr_weight_path=temp.name, ref_strsr_cache_dir=str(self.root / "refs"),
            ref_mode="codec_iframe", input_video="clip.mp4",
            output_crop_width=12, output_crop_height=8, width=16, height=16,
        )

    def test_factory_and_upstream_constructor(self):
        self.script.write_text(
            "from __future__ import annotations\n"
            "class Model:\n"
            "    def __init__(self, **options): self.options = options\n"
            "def infer_tiled(image, model: Model): pass\n"
        )
        worker = StreamingStrSR(self.args)
        self.addCleanup(worker.close)
        with patch.dict(sys.modules), patch.object(sys, "path", sys.path.copy()):
            provider = _load_strsr_provider(worker.config["script"])
            model = _create_strsr_model(provider, worker.config, device="cpu", weight_dtype="bf16")
            self.assertEqual(model.options["model_t"], 800)
            self.assertEqual(model.options["coeff_t"], 800)
            self.assertEqual(model.options["conditioning"], "qwen")
            self.assertEqual(model.options["lora_rank"], 256)
            provider.create_model = Mock(return_value=model)
            self.assertIs(_create_strsr_model(provider, worker.config, device="cpu", weight_dtype="bf16"), model)
            provider.create_model.assert_called_once_with(
                base_model_path=str(self.root), weight_path=str(self.root),
                qwen_model_path=str(self.root), device="cpu", weight_dtype="bf16",
            )

    def test_missing_entry_fails_before_starting_worker(self):
        with self.assertRaisesRegex(FileNotFoundError, "--strsr_script_path"):
            StreamingStrSR(self.args)
        self.assertFalse(Path(self.args.ref_strsr_cache_dir).exists())

    def test_offline_entry_and_padding(self):
        self.script.write_text(
            "import sys\n"
            "from PIL import Image\n"
            "def arg(name): return sys.argv[sys.argv.index(name) + 1]\n"
            "assert arg('--conditioning') == 'qwen' and arg('--bicubic-scale') == '4'\n"
            "Image.open(arg('--input_lq')).resize((12, 8)).save(arg('--output'))\n"
        )
        inputs = [Image.new("RGB", (3, 2), color) for color in ("blue", "red")]
        frames, folder = generate_strsr_references(self.args, inputs, [1])
        self.assertTrue((Path(folder) / "frame_00001.png").is_file())
        self.assertEqual(frames[0].size, (16, 16))
        self.assertEqual(frames[0].getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(frames[0].getpixel((12, 8)), (0, 0, 0))
