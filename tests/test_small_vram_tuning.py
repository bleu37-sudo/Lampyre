import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from backend import hardware
from backend.config import normalize_settings
from backend.engine import FiboTurboEngine
from backend.low_vram.quantization import resolve_gpu_quantization_mode


class SmallVRAMTuningTests(unittest.TestCase):
    def test_cuda_dtype_follows_bf16_support_not_the_6gb_profile(self):
        for capability, expected in (((8, 6), torch.bfloat16), ((7, 5), torch.float16)):
            fake_torch = SimpleNamespace(
                float32=torch.float32,
                float16=torch.float16,
                bfloat16=torch.bfloat16,
                cuda=SimpleNamespace(
                    get_device_capability=lambda _index, cc=capability: cc,
                    is_bf16_supported=lambda cc=capability: cc[0] >= 8,
                ),
            )
            with self.subTest(capability=capability), patch.object(
                hardware, "simulated_compute_capability", return_value=None
            ):
                self.assertIs(
                    hardware.select_cuda_dtype(fake_torch, "cuda", "6gb"), expected
                )

    def test_config_normalizes_small_vram_settings(self):
        settings = normalize_settings(
            {
                "small_vram_optimizations": "off",
                "transformer_weight_format": "int8_wo",
                "transformer_pinning": "prepin",
                "transformer_placement": "resident",
            }
        )
        self.assertEqual(settings["small_vram_optimizations"], "off")
        self.assertEqual(settings["transformer_weight_format"], "int8_wo")
        self.assertEqual(settings["transformer_pinning"], "prepin")
        self.assertEqual(settings["transformer_placement"], "resident")

        invalid = normalize_settings(
            {
                "small_vram_optimizations": "bad",
                "transformer_weight_format": "bad",
                "transformer_pinning": "bad",
                "transformer_placement": "bad",
            }
        )
        self.assertEqual(invalid["small_vram_optimizations"], "auto")
        self.assertEqual(invalid["transformer_weight_format"], "auto")
        self.assertEqual(invalid["transformer_pinning"], "auto")
        self.assertEqual(invalid["transformer_placement"], "auto")

    def test_capacitary_gating_targets_only_6gb_and_8gb_gpus(self):
        tuning = hardware.resolve_small_vram_tuning(
            {"small_vram_optimizations": "auto"},
            device="cuda",
            profile="8gb",
            total_vram_mb=8192,
            bnb_available=False,
            torchao_available=False,
        )
        self.assertIsNotNone(tuning)
        self.assertEqual(tuning.profile, "8gb")
        self.assertEqual(tuning.transformer_weight_format, "fp8_storage")

        for profile, total in (("high", 12288), ("8gb", 32768)):
            with self.subTest(profile=profile, total=total):
                self.assertIsNone(
                    hardware.resolve_small_vram_tuning(
                        {},
                        device="cuda",
                        profile=profile,
                        total_vram_mb=total,
                    )
                )
        self.assertIsNone(
            hardware.resolve_small_vram_tuning(
                {"small_vram_optimizations": "off"},
                device="cuda",
                profile="8gb",
                total_vram_mb=8192,
            )
        )
        self.assertIsNone(
            hardware.resolve_small_vram_tuning(
                {},
                device="cpu",
                profile="6gb",
                total_vram_mb=6144,
            )
        )

    def test_legacy_values_override_generic_defaults(self):
        for tier, residency_mb in (
            ("gtx_1070_ti", 5200.0),
            ("gtx_1070", 4800.0),
        ):
            with self.subTest(tier=tier):
                spec = hardware.LEGACY_GTX_SPECS[tier]
                tuning = hardware.resolve_small_vram_tuning(
                    {},
                    device="cuda",
                    profile="8gb",
                    total_vram_mb=8192,
                    legacy_spec=spec,
                    bnb_available=False,
                    torchao_available=False,
                )
                self.assertIsNotNone(tuning)
                self.assertEqual(tuning.text_encoder_image_size, 512)
                self.assertEqual(
                    tuning.qwen_resident_vram_mb, residency_mb
                )

    def test_weight_format_resolution_and_fallbacks(self):
        self.assertEqual(
            hardware.resolve_transformer_weight_format(
                "auto",
                profile="8gb",
                bnb_available=True,
                torchao_available=True,
            ),
            "nf4",
        )
        self.assertEqual(
            hardware.resolve_transformer_weight_format(
                "auto",
                profile="6gb",
                bnb_available=True,
                torchao_available=True,
            ),
            "int8_wo",
        )
        self.assertEqual(
            hardware.resolve_transformer_weight_format(
                "nf4",
                profile="8gb",
                bnb_available=False,
                torchao_available=False,
            ),
            "fp8_storage",
        )
        self.assertEqual(
            hardware.resolve_transformer_weight_format(
                "auto",
                profile="high",
                bnb_available=True,
                torchao_available=True,
            ),
            "native",
        )

    def test_nf4_tuning_drives_gpu_quantization_config(self):
        tuning = hardware.resolve_small_vram_tuning(
            {},
            device="cuda",
            profile="8gb",
            total_vram_mb=8192,
            bnb_available=True,
            torchao_available=False,
        )
        self.assertIsNotNone(tuning)
        self.assertEqual(tuning.transformer_weight_format, "nf4")
        self.assertEqual(
            resolve_gpu_quantization_mode(
                {},
                None,
                tuning=tuning,
                bnb_available=True,
            ),
            "bnb_nf4",
        )

    def test_resident_nf4_size_cap_and_estimator_match_measurements(self):
        # Pics mesurés hors poids sur NF4 résident, VAE tuilé : 768 px -> 1110 Mo, 1024 px -> 1359 Mo.
        self.assertAlmostEqual(hardware.estimate_dit_activation_mb(768, 768), 1110.0, delta=80)
        self.assertAlmostEqual(hardware.estimate_dit_activation_mb(1024, 1024), 1359.0, delta=80)
        nf4 = int(hardware.NF4_TRANSFORMER_MB * 1024 ** 2)
        # Beaucoup de marge : la taille complète tient.
        self.assertEqual(hardware.max_resident_side(7700, nf4, 1024), 1024)
        # Bureau à 1,5 Go sur 8 Go : taille réduite plutôt qu'un OOM.
        reduced = hardware.max_resident_side(6692, nf4, 1024)
        self.assertGreaterEqual(reduced, 640)
        self.assertLess(reduced, 1024)
        # Trop peu de VRAM : repli FP8.
        self.assertIsNone(hardware.max_resident_side(6000, nf4, 1024))

    def test_vae_tile_size_is_lowered_so_tiling_really_applies(self):
        class _Vae:
            tile_sample_min_size = 1024
            tile_latent_min_size = 128

        engine = FiboTurboEngine()
        engine.pipe = type("_Pipe", (), {"vae": _Vae()})()
        self.assertTrue(engine._configure_vae_tile_size(512))
        self.assertEqual(engine.pipe.vae.tile_sample_min_size, 512)
        self.assertEqual(engine.pipe.vae.tile_latent_min_size, 64)
        self.assertFalse(engine._configure_vae_tile_size(512))

    def test_auto_max_edit_side_is_capped_by_resident_nf4_only_when_auto(self):
        engine = FiboTurboEngine()
        engine._small_vram_tuning = hardware.resolve_small_vram_tuning(
            {},
            device="cuda",
            profile="8gb",
            total_vram_mb=8192,
            bnb_available=True,
            torchao_available=False,
        )
        engine._small_vram_tuning = replace(
            engine._small_vram_tuning, resident_max_side=704
        )
        self.assertEqual(engine._resolve_max_edit_side({"max_edit_side": 0}, "8gb"), 704)
        self.assertEqual(engine._resolve_max_edit_side({"max_edit_side": 1024}, "8gb"), 1024)

    def test_nf4_compute_dtype_follows_model_dtype_without_legacy_spec(self):
        from backend.low_vram.quantization import build_bnb_quantization_config

        generic = build_bnb_quantization_config(
            "bnb_nf4", None, torch, load_dtype=torch.bfloat16
        )
        self.assertEqual(
            generic.quant_mapping["transformer"].bnb_4bit_compute_dtype,
            torch.bfloat16,
        )
        pascal = build_bnb_quantization_config(
            "bnb_nf4",
            hardware.LEGACY_GTX_SPECS["gtx_1070"],
            torch,
            load_dtype=torch.float16,
        )
        self.assertEqual(
            pascal.quant_mapping["transformer"].bnb_4bit_compute_dtype,
            torch.float32,
        )

    def test_12gb_profile_gets_resident_nf4_tuning(self):
        for total, expected in (
            (6144, "6gb"), (9000, "8gb"), (10240, "12gb"), (12288, "12gb"),
            (16384, "16gb"), (24576, "24gb"), (32607, "high"),
        ):
            with self.subTest(total=total):
                self.assertEqual(hardware.resolve_profile({}, "cuda", total), expected)
        self.assertEqual(hardware.resolve_profile({"vram_profile": "12gb"}, "cuda", 32768), "12gb")
        self.assertEqual(normalize_settings({"vram_profile": "12gb"})["vram_profile"], "12gb")

        tuning = hardware.resolve_small_vram_tuning(
            {}, device="cuda", profile="12gb", total_vram_mb=12288,
            bnb_available=True, torchao_available=False,
        )
        self.assertEqual(tuning.transformer_weight_format, "nf4")
        self.assertEqual(tuning.transformer_placement, "resident")
        self.assertEqual(tuning.text_encoder_image_size, 768)
        self.assertEqual(tuning.qwen_resident_vram_mb, 6000.0)
        fallback = hardware.resolve_small_vram_tuning(
            {}, device="cuda", profile="12gb", total_vram_mb=12288,
            bnb_available=False, torchao_available=False,
        )
        self.assertEqual(fallback.transformer_weight_format, "fp8_storage")
        self.assertEqual(fallback.transformer_placement, "stream")
        self.assertIsNone(
            hardware.resolve_small_vram_tuning(
                {}, device="cuda", profile="12gb", total_vram_mb=32768, bnb_available=True,
            )
        )

    def test_16gb_and_24gb_profiles_keep_a_dense_transformer_resident(self):
        nf4 = hardware.resolve_small_vram_tuning(
            {}, device="cuda", profile="16gb", total_vram_mb=16384, bnb_available=True,
        )
        self.assertEqual((nf4.transformer_weight_format, nf4.transformer_placement), ("nf4", "resident"))
        fp8 = hardware.resolve_small_vram_tuning(
            {}, device="cuda", profile="16gb", total_vram_mb=16384,
            bnb_available=False, torchao_available=False,
        )
        self.assertEqual((fp8.transformer_weight_format, fp8.transformer_placement), ("fp8_storage", "resident"))
        bf16 = hardware.resolve_small_vram_tuning(
            {}, device="cuda", profile="24gb", total_vram_mb=24576, bnb_available=True,
        )
        self.assertEqual((bf16.transformer_weight_format, bf16.transformer_placement), ("native", "resident"))
        self.assertEqual(bf16.qwen_resident_vram_mb, 9000.0)
        # Un FP8 forcé en résident sur 8 Go reste en streaming (il ne tient pas).
        small = hardware.resolve_small_vram_tuning(
            {"transformer_weight_format": "fp8_storage", "transformer_placement": "resident"},
            device="cuda", profile="8gb", total_vram_mb=8192, bnb_available=True,
        )
        self.assertEqual(small.transformer_placement, "stream")
        gib = 1024 ** 3
        self.assertEqual(
            hardware.resolve_transformer_placement(
                "resident", weight_format="native", transformer_bytes=int(15.1 * gib),
                free_vram_mb=21400, activation_mb=1359,
            ),
            "resident",
        )
        self.assertEqual(
            hardware.resolve_transformer_placement(
                "resident", weight_format="native", transformer_bytes=int(15.1 * gib),
                free_vram_mb=14000, activation_mb=1359,
            ),
            "stream",
        )

    def test_serialized_nf4_compute_dtype_follows_lampyre_rule(self):
        from backend.low_vram.quantization import (
            resolve_nf4_compute_dtype,
            set_bnb_compute_dtype,
        )

        class Linear4bit(torch.nn.Linear):
            compute_dtype = torch.bfloat16

        model = torch.nn.Sequential(Linear4bit(2, 2), torch.nn.Linear(2, 2), Linear4bit(2, 2))
        pascal = resolve_nf4_compute_dtype(hardware.LEGACY_GTX_SPECS["gtx_1070_ti"], torch, torch.float16)
        self.assertEqual(pascal, torch.float32)
        self.assertEqual(resolve_nf4_compute_dtype(None, torch, torch.float16), torch.float16)
        self.assertEqual(set_bnb_compute_dtype(model, pascal), 2)
        self.assertEqual(model[0].compute_dtype, torch.float32)
        self.assertEqual(set_bnb_compute_dtype(model, pascal), 0)

    def test_vram_simulation_is_inactive_by_default_and_bounds_memory(self):
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                mem_get_info=lambda: (30000 * 1024 ** 2, 32000 * 1024 ** 2),
            )
        )
        with patch.dict("os.environ", {}, clear=False):
            for key in (hardware.SIMULATE_VRAM_ENV, hardware.SIMULATE_CC_ENV):
                os.environ.pop(key, None)
            self.assertEqual(hardware.query_vram_mb(fake_torch, "cuda"), (32000.0, 30000.0))
            self.assertEqual(hardware.allocator_fraction_for_cap(fake_torch, 6000.0, 0.5), 0.5)
        with patch.dict("os.environ", {hardware.SIMULATE_VRAM_ENV: "12288"}):
            self.assertEqual(hardware.query_vram_mb(fake_torch, "cuda"), (12288.0, 10288.0))
            self.assertAlmostEqual(
                hardware.allocator_fraction_for_cap(fake_torch, 8000.0, 0.65), 8000.0 / 32000.0
            )

    def test_timestep_embedder_is_realigned_when_compute_dtype_differs(self):
        class Linear4bit(torch.nn.Linear):
            compute_dtype = torch.float32

        class _Transformer(torch.nn.Module):
            dtype = torch.float16

            def __init__(self):
                super().__init__()
                self.t_embedder = torch.nn.Sequential(Linear4bit(2, 2), Linear4bit(2, 2))

        engine = FiboTurboEngine()
        engine.pipe = type("_Pipe", (), {"transformer": _Transformer()})()
        self.assertEqual(engine._align_quantized_timestep_embedder(), 2)
        for layer in engine.pipe.transformer.t_embedder:
            self.assertEqual(layer.compute_dtype, torch.float16)
        self.assertEqual(engine._align_quantized_timestep_embedder(), 0)

    def test_first_run_plans_are_valid_for_gtx_1070_and_1660(self):
        cases = (
            (
                "NVIDIA GeForce GTX 1070",
                "6.1",
                8192,
                "gtx_1070",
                "8gb",
                "nf4",
                torch.float32,
            ),
            (
                "NVIDIA GeForce GTX 1660",
                "7.5",
                6144,
                "gtx_1660",
                "6gb",
                "fp8_storage",
                None,
            ),
        )
        for name, cc, vram, tier, profile, weight_format, nf4_dtype in cases:
            with self.subTest(gpu=name):
                legacy_spec = hardware.resolve_legacy_gtx_spec(
                    {},
                    device="cuda",
                    gpu_name=name,
                    compute_capability=cc,
                    total_vram_mb=vram,
                )
                self.assertIsNotNone(legacy_spec)
                self.assertEqual(legacy_spec.tier, tier)
                tuning = hardware.resolve_small_vram_tuning(
                    {},
                    device="cuda",
                    profile=profile,
                    total_vram_mb=vram,
                    legacy_spec=legacy_spec,
                    bnb_available=True,
                    torchao_available=False,
                )
                self.assertIsNotNone(tuning)
                self.assertEqual(
                    tuning.transformer_weight_format, weight_format
                )
                if nf4_dtype is not None:
                    self.assertEqual(
                        resolve_gpu_quantization_mode(
                            {},
                            legacy_spec,
                            tuning=tuning,
                            bnb_available=True,
                        ),
                        "bnb_nf4",
                    )
                    from backend.low_vram.quantization import (
                        build_bnb_quantization_config,
                    )

                    config = build_bnb_quantization_config(
                        "bnb_nf4", legacy_spec, torch
                    )
                    self.assertEqual(
                        config.quant_mapping[
                            "transformer"
                        ].bnb_4bit_compute_dtype,
                        nf4_dtype,
                    )
                else:
                    self.assertEqual(
                        resolve_gpu_quantization_mode(
                            {},
                            legacy_spec,
                            tuning=tuning,
                            bnb_available=True,
                        ),
                        "none",
                    )

    def test_transformer_pinning_and_placement_are_budgeted(self):
        self.assertEqual(
            hardware.vram_before_transformer_mb(
                2000,
                4 * 1024 ** 3,
                already_resident=True,
            ),
            6096.0,
        )
        self.assertEqual(
            hardware.resolve_transformer_pin_mode(
                "auto",
                transformer_bytes=7 * 1024 ** 3,
                pin_budget_bytes=8 * 1024 ** 3,
            ),
            "prepin",
        )
        self.assertEqual(
            hardware.resolve_transformer_pin_mode(
                "auto",
                transformer_bytes=9 * 1024 ** 3,
                pin_budget_bytes=8 * 1024 ** 3,
            ),
            "partial",
        )
        self.assertEqual(
            hardware.resolve_transformer_pin_mode(
                "prepin",
                transformer_bytes=9 * 1024 ** 3,
                pin_budget_bytes=2 * 1024 ** 3,
            ),
            "partial",
        )
        self.assertEqual(
            hardware.resolve_transformer_placement(
                "auto",
                weight_format="nf4",
                transformer_bytes=int(4.2 * 1024 ** 3),
                free_vram_mb=6200,
                activation_mb=350,
            ),
            "resident",
        )
        self.assertEqual(
            hardware.resolve_transformer_placement(
                "auto",
                weight_format="fp8_storage",
                transformer_bytes=7 * 1024 ** 3,
                free_vram_mb=7000,
                activation_mb=350,
            ),
            "stream",
        )

    def test_engine_uses_generic_tuning_for_prompt_cache(self):
        engine = FiboTurboEngine()
        engine.device = "cpu"
        engine._active_legacy_spec = None
        engine._small_vram_tuning = hardware.resolve_small_vram_tuning(
            {},
            device="cuda",
            profile="8gb",
            total_vram_mb=8192,
            bnb_available=False,
            torchao_available=False,
        )
        class _PromptPipe:
            text_encoder_image_size = 768
            default_sample_size = 8
            vae_scale_factor = 8

            def __init__(self):
                self.encode_calls = 0
                self.preprocess_masks = []
                self.image_processor = SimpleNamespace(preprocess=self._preprocess)

            def _preprocess(self, images, mask=None, **_kwargs):
                self.preprocess_masks.append(mask)
                return images, [("qwen", image) for image in images]

            def encode_prompt(self, prompt=None, image=None, device=None):
                self.encode_calls += 1
                assert image[0][0] == "qwen"
                return torch.ones(1, 2, 3)

        pipe = _PromptPipe()
        engine.pipe = pipe
        image = SimpleNamespace(
            tobytes=lambda: b"same-image",
            size=(64, 64),
            mode="RGB",
        )
        mask_a = Image.new("L", (64, 64), 0)
        mask_b = Image.new("L", (64, 64), 255)

        def call(mask):
            kwargs = {"prompt": "test", "image": image, "width": 64, "height": 64, "mask": mask}
            engine._try_apply_cached_prompt_embeds(
                kwargs, {"prompt", "prompt_embeds"}, "test", image, 64, 64, 1,
            )
            return kwargs

        call(mask_a)
        second_kwargs = call(mask_a)
        self.assertEqual(pipe.encode_calls, 1)
        self.assertIn("prompt_embeds", second_kwargs)
        # Qwen3-VL reçoit les images prétraitées par le pipeline avec le masque,
        # et un autre masque n'est pas servi par le cache.
        self.assertIs(pipe.preprocess_masks[0], mask_a)
        call(mask_b)
        self.assertEqual(pipe.encode_calls, 2)

        # Sans prétraitement reproductible, le pipeline encode lui-même (pas de cache).
        del pipe.image_processor
        fallback = {"prompt": "test", "image": image, "width": 64, "height": 64}
        engine._try_apply_cached_prompt_embeds(
            fallback, {"prompt", "prompt_embeds"}, "test", image, 64, 64, 1,
        )
        self.assertNotIn("prompt_embeds", fallback)
        self.assertEqual(fallback["prompt"], "test")

    @patch("backend.hardware.cuda_float8_storage_supported", return_value=True)
    def test_engine_enables_fp8_layerwise_storage(self, _fp8_supported):
        class _Transformer:
            def __init__(self):
                self.calls = []

            def enable_layerwise_casting(self, **kwargs):
                self.calls.append(kwargs)

        class _Pipe:
            def __init__(self):
                self.transformer = _Transformer()

        tuning = hardware.resolve_small_vram_tuning(
            {},
            device="cuda",
            profile="6gb",
            total_vram_mb=6144,
            bnb_available=False,
            torchao_available=False,
        )
        engine = FiboTurboEngine()
        engine.pipe = _Pipe()
        messages = []
        applied = engine._apply_transformer_weight_format(
            tuning, torch.float16, messages.append
        )
        self.assertEqual(applied, "fp8_storage")
        self.assertEqual(engine._transformer_weight_format_applied, "fp8_storage")
        self.assertEqual(
            engine.pipe.transformer.calls[0]["storage_dtype"],
            torch.float8_e4m3fn,
        )
        self.assertEqual(
            engine.pipe.transformer.calls[0]["compute_dtype"], torch.float16
        )

    @patch("backend.hardware.cuda_float8_storage_supported", return_value=False)
    def test_engine_falls_back_when_fp8_storage_is_unsupported(
        self, _fp8_supported
    ):
        class _Transformer:
            def enable_layerwise_casting(self, **_kwargs):
                raise AssertionError("do not install casting without preflight")

        tuning = hardware.resolve_small_vram_tuning(
            {},
            device="cuda",
            profile="6gb",
            total_vram_mb=6144,
            bnb_available=False,
            torchao_available=False,
        )
        engine = FiboTurboEngine()
        engine.pipe = type(
            "_Pipe", (), {"transformer": _Transformer()}
        )()
        applied = engine._apply_transformer_weight_format(
            tuning, torch.float16, lambda _message: None
        )
        self.assertEqual(applied, "native")

    @patch(
        "backend.hardware.subprocess.check_output",
        return_value="3, 8, 4, 16\n",
    )
    @patch("backend.hardware.shutil.which", return_value="nvidia-smi")
    def test_query_pcie_link(self, _which, _check_output):
        self.assertEqual(
            hardware.query_pcie_link(),
            {
                "current_gen": 3,
                "current_width": 8,
                "max_gen": 4,
                "max_width": 16,
            },
        )


if __name__ == "__main__":
    unittest.main()
