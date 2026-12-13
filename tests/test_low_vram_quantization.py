import json
import os
import tempfile
import unittest
from types import SimpleNamespace

from backend.low_vram.exceptions import LowVRAMConfigError
from backend.low_vram.quantization import (
    apply_quantization_policy,
    inspect_checkpoint_quantization,
)
from backend.low_vram.dtypes import select_load_dtype


class QuantizationDetectionTests(unittest.TestCase):
    def test_detects_gguf_without_loading_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "transformer-qint8.gguf")
            with open(path, "wb") as stream:
                stream.write(b"gguf")
            report = inspect_checkpoint_quantization(directory)
        self.assertTrue(report.quantized)
        self.assertEqual(report.format, "gguf")

    def test_detects_checkpoint_quantization_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            with open(
                os.path.join(directory, "config.json"),
                "w",
                encoding="utf-8",
            ) as stream:
                json.dump(
                    {"quantization_config": {"quant_method": "bitsandbytes"}},
                    stream,
                )
            report = inspect_checkpoint_quantization(directory)
        self.assertTrue(report.quantized)
        self.assertEqual(report.format, "bitsandbytes")

    def test_prequantized_checkpoint_is_never_requantized(self):
        report = inspect_checkpoint_quantization(
            pipe=SimpleNamespace(
                transformer=SimpleNamespace(is_loaded_in_8bit=True),
                text_encoder=None,
                vae=None,
            )
        )
        pipe = SimpleNamespace(transformer=SimpleNamespace())
        status = apply_quantization_policy(
            pipe,
            {"transformer_quantization": "qint8"},
            SimpleNamespace(),
            report,
        )
        self.assertTrue(status["prequantized"])
        self.assertEqual(status["converted_layers"], 0)
        self.assertEqual(status["applied"], "bitsandbytes-8bit")

    def test_missing_qint8_backend_is_an_explicit_error(self):
        report = inspect_checkpoint_quantization()
        with self.assertRaisesRegex(LowVRAMConfigError, "backend PyTorch"):
            apply_quantization_policy(
                SimpleNamespace(transformer=object()),
                {"transformer_quantization": "qint8"},
                SimpleNamespace(),
                report,
            )


class DtypePolicyTests(unittest.TestCase):
    def test_lock_dtype_omits_conversion_at_checkpoint_load(self):
        torch_stub = SimpleNamespace(
            float16="float16",
            bfloat16="bfloat16",
            float32="float32",
        )
        selected = select_load_dtype(
            torch_stub,
            {"lock_dtype": True},
            device="cuda",
            bf16_supported=True,
        )
        self.assertIsNone(selected)

    def test_explicit_bf16_requires_hardware_support(self):
        torch_stub = SimpleNamespace(
            float16="float16",
            bfloat16="bfloat16",
            float32="float32",
        )
        with self.assertRaisesRegex(LowVRAMConfigError, "BF16 explicite"):
            select_load_dtype(
                torch_stub,
                {"convert_float_weights_to": "bf16"},
                device="cuda",
                bf16_supported=False,
            )

    def test_lora_incompatible_quantization_is_rejected(self):
        report = inspect_checkpoint_quantization()
        fake_torch = SimpleNamespace(
            qint8=object(),
            nn=SimpleNamespace(Linear=type("Linear", (), {})),
            ao=SimpleNamespace(
                quantization=SimpleNamespace(
                    quantize_dynamic=lambda *_args, **_kwargs: None
                )
            ),
        )
        with self.assertRaisesRegex(LowVRAMConfigError, "LoRA"):
            apply_quantization_policy(
                SimpleNamespace(
                    transformer=object(),
                    peft_config={"adapter": object()},
                ),
                {"transformer_quantization": "qint8"},
                fake_torch,
                report,
            )


if __name__ == "__main__":
    unittest.main()
