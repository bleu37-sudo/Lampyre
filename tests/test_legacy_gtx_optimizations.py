import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
from PIL import Image

from backend import hardware, offload, upscaling
from backend.config import normalize_settings
from backend.engine import FiboTurboEngine
from backend.low_vram.exceptions import LowVRAMConfigError
from backend.low_vram.manager import LowVRAMManager
from backend.low_vram.quantization import (
    build_bnb_quantization_config,
    resolve_gpu_quantization_mode,
)
from tests.test_low_vram_registry_budgets import fake_pipeline


class _FakeQwenTextEncoder(nn.Module):
    def __init__(self, num_layers: int = 3):
        super().__init__()
        self.model = nn.Module()
        self.model.visual = nn.Linear(4, 4)
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Linear(4, 4)
        self.model.language_model.norm = nn.LayerNorm(4)
        self.model.language_model.rotary_emb = nn.Linear(4, 4)
        self.model.language_model.layers = nn.ModuleList(
            [nn.Linear(4, 4) for _ in range(num_layers)]
        )
        self.lm_head = nn.Linear(4, 4)


class LegacyGTXGatingTests(unittest.TestCase):
    def test_detect_legacy_gtx_tier_matches_only_1660_and_1070_ti(self):
        self.assertEqual(
            hardware.detect_legacy_gtx_tier("NVIDIA GeForce GTX 1660", "7.5", 6144),
            "gtx_1660",
        )
        self.assertEqual(
            hardware.detect_legacy_gtx_tier("NVIDIA GeForce GTX 1660 SUPER", "7.5", 6144),
            "gtx_1660",
        )
        self.assertEqual(
            hardware.detect_legacy_gtx_tier("NVIDIA GeForce GTX 1660 Ti", "7.5", 6144),
            "gtx_1660",
        )
        self.assertEqual(
            hardware.detect_legacy_gtx_tier("NVIDIA GeForce GTX 1070 Ti", "6.1", 8192),
            "gtx_1070_ti",
        )
        self.assertEqual(
            hardware.detect_legacy_gtx_tier("NVIDIA GeForce GTX 1070", "6.1", 8192),
            "gtx_1070",
        )
        # Non-target cards MUST return None
        for name, cc, vram in (
            ("NVIDIA GeForce RTX 2060", "7.5", 6144),
            ("NVIDIA GeForce RTX 3060", "8.6", 12288),
            ("NVIDIA GeForce RTX 4070", "8.9", 12288),
            ("NVIDIA GeForce RTX 5090", "12.0", 32768),
            ("NVIDIA GeForce GTX 1080", "6.1", 8192),
            ("NVIDIA GeForce GTX 1650", "7.5", 4096),
            ("Processeur (CPU)", "", 0),
        ):
            with self.subTest(gpu=name):
                self.assertIsNone(hardware.detect_legacy_gtx_tier(name, cc, vram))

    def test_resolve_legacy_gtx_spec_respects_off_switch_and_cpu(self):
        spec = hardware.resolve_legacy_gtx_spec(
            {"legacy_gtx_optimizations": "auto"},
            device="cuda",
            gpu_name="NVIDIA GeForce GTX 1660",
            compute_capability="7.5",
            total_vram_mb=6144,
        )
        self.assertIsNotNone(spec)
        self.assertEqual(spec.tier, "gtx_1660")
        self.assertEqual(spec.default_max_edit_side, 896)
        self.assertEqual(
            hardware.LEGACY_GTX_SPECS["gtx_1070_ti"].default_max_edit_side, 1024
        )
        self.assertEqual(
            FiboTurboEngine._auto_hq_tile_side(
                6200.0, 1024, legacy_spec=hardware.LEGACY_GTX_SPECS["gtx_1070_ti"]
            ),
            1024,
        )
        self.assertEqual(
            FiboTurboEngine._auto_hq_tile_side(
                6200.0, 1024, legacy_spec=hardware.LEGACY_GTX_SPECS["gtx_1070"]
            ),
            1024,
        )
        self.assertEqual(
            FiboTurboEngine._auto_hq_tile_side(
                4600.0, 896, legacy_spec=hardware.LEGACY_GTX_SPECS["gtx_1660"]
            ),
            896,
        )

        self.assertIsNone(
            hardware.resolve_legacy_gtx_spec(
                {"legacy_gtx_optimizations": "off"},
                device="cuda",
                gpu_name="NVIDIA GeForce GTX 1660",
                compute_capability="7.5",
                total_vram_mb=6144,
            )
        )
        self.assertIsNone(
            hardware.resolve_legacy_gtx_spec(
                {"legacy_gtx_optimizations": "auto"},
                device="cpu",
                gpu_name="NVIDIA GeForce GTX 1660",
                compute_capability="7.5",
                total_vram_mb=6144,
            )
        )

    def test_config_normalizes_legacy_gtx_optimizations(self):
        self.assertEqual(
            normalize_settings({"legacy_gtx_optimizations": "off"})["legacy_gtx_optimizations"],
            "off",
        )
        self.assertEqual(
            normalize_settings({"legacy_gtx_optimizations": "invalid"})["legacy_gtx_optimizations"],
            "auto",
        )


class LegacyGTXMathAndOffloadTests(unittest.TestCase):
    def test_legacy_cuda_math_context_noop_for_none(self):
        with hardware.legacy_cuda_math_context(torch, None):
            pass

    def test_legacy_cuda_math_context_sets_and_restores_pascal_fp32_reduction(self):
        matmul = SimpleNamespace(allow_fp16_reduced_precision_reduction=True)
        entered_backends = []

        class _FakeSDPACtx:
            def __init__(self, backends):
                entered_backends.append(list(backends))

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        fake_torch = SimpleNamespace(
            backends=SimpleNamespace(cuda=SimpleNamespace(matmul=matmul)),
            nn=SimpleNamespace(
                attention=SimpleNamespace(
                    SDPBackend=SimpleNamespace(
                        EFFICIENT_ATTENTION="efficient",
                        MATH="math",
                    ),
                    sdpa_kernel=lambda backends: _FakeSDPACtx(backends),
                )
            ),
        )
        spec_1070ti = hardware.LEGACY_GTX_SPECS["gtx_1070_ti"]
        with hardware.legacy_cuda_math_context(fake_torch, spec_1070ti):
            self.assertFalse(matmul.allow_fp16_reduced_precision_reduction)
        self.assertTrue(matmul.allow_fp16_reduced_precision_reduction)
        self.assertEqual(entered_backends, [["math"]])

        entered_backends.clear()
        spec_1660 = hardware.LEGACY_GTX_SPECS["gtx_1660"]
        with hardware.legacy_cuda_math_context(fake_torch, spec_1660):
            self.assertTrue(matmul.allow_fp16_reduced_precision_reduction)
        self.assertEqual(entered_backends, [["efficient", "math"]])

        entered_backends.clear()
        spec_1070 = hardware.LEGACY_GTX_SPECS["gtx_1070"]
        with hardware.legacy_cuda_math_context(fake_torch, spec_1070):
            self.assertFalse(matmul.allow_fp16_reduced_precision_reduction)
        self.assertTrue(matmul.allow_fp16_reduced_precision_reduction)
        self.assertEqual(entered_backends, [["math"]])

    def test_pascal_chunked_sdpa_matches_reference_and_restores_original(self):
        spec_1070ti = hardware.LEGACY_GTX_SPECS["gtx_1070_ti"]
        self.assertFalse(spec_1070ti.vae_resident_cuda)
        self.assertEqual(spec_1070ti.transformer_blocks_per_group, 1)

        torch.manual_seed(0)
        q = torch.randn(1, 2, 1100, 16)
        k = torch.randn(1, 2, 1100, 16)
        v = torch.randn(1, 2, 1100, 16)
        mask_full = torch.zeros(1, 1, 1100, 1100)
        mask_bcast = torch.zeros(1, 1, 1, 1100)

        orig_fn = torch.nn.functional.scaled_dot_product_attention
        ref_none = orig_fn(q, k, v)
        ref_full = orig_fn(q, k, v, attn_mask=mask_full)
        ref_bcast = orig_fn(q, k, v, attn_mask=mask_bcast)

        with hardware.legacy_cuda_math_context(torch, spec_1070ti):
            self.assertIsNot(torch.nn.functional.scaled_dot_product_attention, orig_fn)
            out_none = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            out_full = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask_full
            )
            out_bcast = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask_bcast
            )

        self.assertIs(torch.nn.functional.scaled_dot_product_attention, orig_fn)
        self.assertTrue(torch.allclose(out_none, ref_none, atol=1e-5))
        self.assertTrue(torch.allclose(out_full, ref_full, atol=1e-5))
        self.assertTrue(torch.allclose(out_bcast, ref_bcast, atol=1e-5))

    def test_pin_budget_respects_limit_and_handles_pin_failure(self):
        t = torch.zeros(16, dtype=torch.float32)  # 64 bytes
        budget_small = offload.PinBudget(32)
        self.assertIs(budget_small.try_pin(t), t)
        self.assertEqual(budget_small.used_bytes, 0)

        fake_tensor = MagicMock()
        fake_tensor.device = SimpleNamespace(type="cpu")
        fake_tensor.is_pinned.return_value = False
        fake_tensor.numel.return_value = 16
        fake_tensor.element_size.return_value = 4
        fake_tensor.pin_memory.side_effect = RuntimeError("pin failed")
        budget_ok = offload.PinBudget(1024)
        self.assertIs(budget_ok.try_pin(fake_tensor), fake_tensor)
        self.assertEqual(budget_ok.used_bytes, 0)

    def test_low_vram_manager_uses_qwen_layer_offload_only_with_legacy_spec(self):
        pipe = fake_pipeline()
        pipe.text_encoder = _FakeQwenTextEncoder(num_layers=3)
        calls = []

        def offloader(module, **kwargs):
            calls.append((module, kwargs))

        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False, synchronize=lambda: None),
            device=lambda v: torch.device("cpu"),
        )
        settings = {
            "low_vram_enabled": True,
            "low_vram_profile": "4",
            "working_vram_mb": 512,
            "vram_safety_coefficient": 0.85,
            "pinned_memory": "off",
        }
        manager = LowVRAMManager(
            settings,
            torch_module=fake_torch,
            total_vram_mb=6144,
            free_vram_mb=5000,
            ram_available_mb=12000,
            offloader=offloader,
            legacy_spec=hardware.LEGACY_GTX_SPECS["gtx_1660"],
        )
        manager.prepare().attach(pipe).apply_load_strategy()
        # text_encoder handled via layer offload + QwenLayerStreamer (not leaf_level offloader)
        self.assertIsInstance(
            getattr(pipe.text_encoder, "_lampyre_qwen_streamer", None),
            offload.QwenLayerStreamer,
        )
        self.assertGreaterEqual(len(manager._custom_handles), 5)
        self.assertEqual(len(calls), 2)  # only vae + transformer
        manager.close()
        self.assertEqual(len(manager._custom_handles), 0)
        self.assertIsNone(getattr(pipe.text_encoder, "_lampyre_qwen_streamer", None))

    def test_qwen_layer_streamer_runs_and_cleans_up_cleanly(self):
        te = _FakeQwenTextEncoder(num_layers=3)
        cpu = torch.device("cpu")
        handles = offload.attach_qwen_layer_offload(
            te, cpu, cpu, enable_async_prefetch=True
        )
        self.assertIsNotNone(handles)
        streamer = getattr(te, "_lampyre_qwen_streamer", None)
        self.assertIsInstance(streamer, offload.QwenLayerStreamer)
        x = torch.randn(1, 4)
        for layer in te.model.language_model.layers:
            x = layer(x)
        self.assertEqual(tuple(x.shape), (1, 4))
        with streamer.temporary_vram_residency(3200.0) as count:
            # On CPU device, residency safely yields 0
            self.assertEqual(count, 0)
        for handle in handles:
            handle.remove()
        self.assertIsNone(getattr(te, "_lampyre_qwen_streamer", None))

    def test_full_vram_residency_restores_hooked_host_tensors(self):
        te = _FakeQwenTextEncoder(num_layers=3)
        cpu = torch.device("cpu")
        handles = offload.attach_qwen_layer_offload(te, cpu, cpu, enable_async_prefetch=True)
        registry = te._lampyre_offload_registry
        self.assertEqual(len(registry), 4)  # visual, embed_tokens, norm, lm_head
        before = [list(group) for groups in registry for group in groups]

        with offload.full_vram_residency(te, cpu):
            self.assertEqual(tuple(te.lm_head(torch.randn(1, 4)).shape), (1, 4))

        after = [list(group) for groups in registry for group in groups]
        self.assertEqual(
            [[id(t) for _, t in group] for group in after],
            [[id(t) for _, t in group] for group in before],
        )
        for handle in handles:
            handle.remove()
        self.assertIsNone(getattr(te, "_lampyre_offload_registry", None))


class LegacyGTXQuantizationAndEngineTests(unittest.TestCase):
    def test_quantization_resolution_rejects_int8_on_pascal_1070_ti(self):
        spec_1070 = hardware.LEGACY_GTX_SPECS["gtx_1070"]
        spec_1070ti = hardware.LEGACY_GTX_SPECS["gtx_1070_ti"]
        spec_1660 = hardware.LEGACY_GTX_SPECS["gtx_1660"]

        self.assertEqual(
            resolve_gpu_quantization_mode({"quantization_mode": "auto"}, None, bnb_available=True),
            "none",
        )
        self.assertEqual(
            resolve_gpu_quantization_mode({"quantization_mode": "auto"}, spec_1660, bnb_available=True),
            "bnb_nf4",
        )
        self.assertEqual(
            resolve_gpu_quantization_mode({"quantization_mode": "auto"}, spec_1660, bnb_available=False),
            "none",
        )
        self.assertEqual(
            resolve_gpu_quantization_mode({"quantization_mode": "bnb_int8"}, spec_1660, bnb_available=True),
            "bnb_int8",
        )
        with self.assertRaises(LowVRAMConfigError):
            resolve_gpu_quantization_mode(
                {"quantization_mode": "bnb_int8"}, spec_1070ti, bnb_available=True
            )
        with self.assertRaises(LowVRAMConfigError):
            resolve_gpu_quantization_mode(
                {"quantization_mode": "bnb_int8"}, spec_1070, bnb_available=True
            )
        with self.assertRaises(LowVRAMConfigError):
            build_bnb_quantization_config("bnb_int8", spec_1070ti, torch)

        cfg_nf4_1660 = build_bnb_quantization_config("bnb_nf4", spec_1660, torch)
        self.assertIsNotNone(cfg_nf4_1660)
        self.assertIn("transformer", cfg_nf4_1660.quant_mapping)
        self.assertNotIn("text_encoder", cfg_nf4_1660.quant_mapping)
        self.assertEqual(
            cfg_nf4_1660.quant_mapping["transformer"].bnb_4bit_compute_dtype,
            torch.float16,
        )
        cfg_nf4_1070ti = build_bnb_quantization_config("bnb_nf4", spec_1070ti, torch)
        self.assertIsNotNone(cfg_nf4_1070ti)
        self.assertNotIn("text_encoder", cfg_nf4_1070ti.quant_mapping)
        self.assertEqual(
            cfg_nf4_1070ti.quant_mapping["transformer"].bnb_4bit_compute_dtype,
            torch.float32,
        )
        cfg_nf4_1070 = build_bnb_quantization_config(
            "bnb_nf4", spec_1070, torch
        )
        self.assertIsNotNone(cfg_nf4_1070)
        self.assertEqual(
            cfg_nf4_1070.quant_mapping["transformer"].bnb_4bit_compute_dtype,
            torch.float32,
        )

    def test_text_encoder_image_size_capped_only_when_legacy_spec_active(self):
        engine = FiboTurboEngine()
        engine._active_legacy_spec = None
        self.assertEqual(engine._resolve_text_encoder_image_size(768, upper_bound=768), 768)

        engine._active_legacy_spec = hardware.LEGACY_GTX_SPECS["gtx_1660"]
        self.assertEqual(engine._resolve_text_encoder_image_size(768, upper_bound=768), 512)
        self.assertEqual(engine._resolve_text_encoder_image_size(384, upper_bound=768), 384)

    def test_prompt_embeds_cache_hits_same_image_and_misses_different_tile(self):
        engine = FiboTurboEngine()
        engine.device = "cpu"
        engine._active_legacy_spec = hardware.LEGACY_GTX_SPECS["gtx_1660"]

        encode_calls = []

        class _FakePipe:
            text_encoder_image_size = 512
            default_sample_size = 8
            vae_scale_factor = 8
            image_processor = SimpleNamespace(
                preprocess=lambda images, **_kwargs: (images, images)
            )

            def encode_prompt(self, prompt=None, image=None, device=None):
                assert isinstance(image, list) and len(image) == 1
                assert device == torch.device("cpu")
                encode_calls.append((prompt, image[0].getpixel((0, 0))))
                return (torch.ones(1, 4, 8), torch.ones(1, 4, dtype=torch.bool))

            def __call__(
                self,
                prompt=None,
                prompt_embeds=None,
                prompt_embeds_mask=None,
                image=None,
                num_inference_steps=4,
                guidance_scale=1.0,
                width=64,
                height=64,
                generator=None,
            ):
                del prompt, image, num_inference_steps, guidance_scale, width, height, generator
                assert prompt_embeds is not None
                assert prompt_embeds_mask is not None
                return SimpleNamespace(images=[Image.new("RGB", (64, 64), (10, 20, 30))])

        engine.pipe = _FakePipe()
        img_a = Image.new("RGB", (64, 64), (100, 100, 100))
        img_b = Image.new("RGB", (64, 64), (200, 50, 50))
        mask = Image.new("L", (64, 64), 0)

        engine._call_pipeline_adaptively("make it sunny", img_a, mask, 4, 1.0, 64, 64, None)
        # Second variant (different seed, same image & prompt) -> cache HIT
        engine._call_pipeline_adaptively("make it sunny", img_a, mask, 4, 1.0, 64, 64, None)
        self.assertEqual(len(encode_calls), 1)

        # Different tile image -> cache MISS
        engine._call_pipeline_adaptively("make it sunny", img_b, mask, 4, 1.0, 64, 64, None)
        self.assertEqual(len(encode_calls), 2)

        engine.unload_model()
        self.assertEqual(len(engine._prompt_embeds_cache), 0)

    def test_kandinsky_sr_baked_modulation_accepts_matching_fp16_autocast(self):
        model = upscaling.KandinskyImageSRBakedTransformer3DModel(
            in_visual_dim=4,
            out_visual_dim=4,
            time_dim=8,
            patch_size=(1, 2, 2),
            model_dim=64,
            ff_dim=128,
            num_visual_blocks=1,
            axes_dims=(16, 24, 24),
            visual_cond=False,
            baked_timesteps=(0.15,),
            baked_latent_size=4,
            baked_visual_modulation=True,
        ).to(dtype=torch.float16)

        hidden = torch.zeros(1, 1, 4, 4, 4, dtype=torch.float16)
        t = torch.tensor([150.0], dtype=torch.float32)
        rope_pos = (torch.arange(1), torch.arange(2), torch.arange(2))

        # Without matching autocast -> ValueError
        with self.assertRaises(ValueError):
            model(hidden, None, t, None, rope_pos, None)

        # With matching FP16 autocast -> succeeds cleanly
        with patch.object(torch, "is_autocast_enabled", return_value=True), patch.object(
            torch, "get_autocast_dtype", return_value=torch.float16
        ):
            out = model(hidden, None, t, None, rope_pos, None, return_dict=False)
            tensor_out = out[0] if isinstance(out, tuple) else out
            self.assertEqual(tuple(tensor_out.shape), (1, 1, 4, 4, 4))


if __name__ == "__main__":
    unittest.main()
