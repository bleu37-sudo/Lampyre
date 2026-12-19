import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
from PIL import Image

from backend import hardware, upscaling
from backend.engine import FiboTurboEngine
from backend.low_vram.registry import ModelRegistry


class _TinySRTransformer(nn.Module):
    def __init__(self, num_blocks: int = 3):
        super().__init__()
        self.config = SimpleNamespace(
            visual_cond=False,
            patch_size=(1, 2, 2),
            baked_timesteps=(0.15, 0.244),
            baked_visual_modulation=False,
        )
        self.visual_embeddings = nn.Linear(4, 4)
        self.visual_rope_embeddings = nn.Identity()
        self.visual_transformer_blocks = nn.ModuleList(
            [nn.Linear(4, 4) for _ in range(num_blocks)]
        )
        self.out_layer = nn.Linear(4, 4)
        self.register_buffer("time_embed_table", torch.zeros(2, 4))

    def forward(self, hidden_states, **kwargs):
        del kwargs
        return (torch.zeros_like(hidden_states),)


class _TinyVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(scaling_factor=1.0)
        self.proj = nn.Conv2d(3, 3, kernel_size=1)
        self.tiling_enabled = False
        self.slicing_enabled = False

    def enable_tiling(self):
        self.tiling_enabled = True

    def enable_slicing(self):
        self.slicing_enabled = True

    def encode(self, x):
        # Downsample by 2 for tiny test latents
        latent = x[:, :, ::2, ::2]
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

    def decode(self, z):
        out = torch.nn.functional.interpolate(z, scale_factor=2, mode="nearest")
        return SimpleNamespace(sample=out)


class SrVaeTilingTests(unittest.TestCase):
    # Message réel d'un OOM de l'agrandisseur sur 8 Go (VAE en FP32, tuile 1024 px).
    SR_MESSAGE = (
        "CUDA out of memory. Tried to allocate 4.50 GiB. GPU 0 has a total capacity of "
        "8.00 GiB of which 4.53 GiB is free. 6.43 GiB allowed; Of the allocated memory "
        "2.44 GiB is allocated by PyTorch, and 22.46 MiB is reserved by PyTorch but "
        "unallocated."
    )

    def test_failure_state_comes_from_the_message_not_from_the_current_snapshot(self):
        state = hardware.parse_oom_state(self.SR_MESSAGE)
        self.assertAlmostEqual(state["request_mb"], 4608.0)
        self.assertAlmostEqual(state["free_mb"], 4638.7, delta=1.0)
        self.assertAlmostEqual(state["allowed_mb"], 6584.3, delta=1.0)
        self.assertAlmostEqual(state["allocated_mb"], 2498.6, delta=1.0)
        self.assertAlmostEqual(state["reserved_unused_mb"], 22.46, delta=0.1)
        # Mesure prise APRÈS l'échec, FIBO ayant été rechargé : ne doit pas fausser le diagnostic.
        after = {"total_mb": 8192.0, "free_mb": 5660.0, "allocated_mb": 1472.0, "reserved_mb": 1500.0}
        hints = hardware.diagnose_oom(self.SR_MESSAGE, after, 6584.0)
        joined = " ".join(hints)
        self.assertIn("2521 Mo déjà occupés", joined)
        self.assertIn("Une seule allocation de 4608 Mo", joined)
        self.assertNotIn("1472", joined)

    def test_byte_units_are_parsed(self):
        state = hardware.parse_oom_state(
            "Tried to allocate 20.00 MiB. 0 bytes is reserved by PyTorch but unallocated."
        )
        self.assertEqual(state["reserved_unused_mb"], 0.0)

    def test_vae_tile_side_follows_dtype_and_budget(self):
        self.assertEqual(hardware.pick_vae_tile_side(3484.0, 4), 832)
        self.assertEqual(hardware.pick_vae_tile_side(3484.0, 2), 1024)
        self.assertEqual(hardware.pick_vae_tile_side(-100.0, 4), 512)
        self.assertEqual(hardware.pick_vae_tile_side(5000.0, 4), 1024)

    def test_sr_vae_tile_size_is_configured_only_on_small_cards(self):
        class _Vae(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(1, dtype=torch.float32))
                self.tile_sample_min_size = 1024
                self.tile_latent_min_size = 128

        pipe = SimpleNamespace(vae=_Vae())
        engine = SimpleNamespace(_vram_cap_mb=6584.0)
        notes = []
        side = upscaling._configure_sr_vae_tile_size(
            engine, pipe, "8gb", 8192.0, 7000.0, notes.append
        )
        self.assertEqual(side, 832)
        self.assertEqual(pipe.vae.tile_sample_min_size, 832)
        self.assertEqual(pipe.vae.tile_latent_min_size, 104)
        self.assertIn("832px", notes[0])

        big = SimpleNamespace(vae=_Vae())
        self.assertIsNone(
            upscaling._configure_sr_vae_tile_size(
                engine, big, "high", 32000.0, 30000.0, notes.append
            )
        )
        self.assertEqual(big.vae.tile_sample_min_size, 1024)

    def test_oom_during_upscale_retries_once_with_512px_vae_tiles(self):
        class _Vae:
            tile_sample_min_size = 832
            tile_latent_min_size = 104

        calls = []

        class _SrPipe:
            vae = _Vae()

            def __call__(self, rgb_img, upscale_factor, cancel_check=None, progress_callback=None):
                calls.append(self.vae.tile_sample_min_size)
                if len(calls) == 1:
                    raise torch.cuda.OutOfMemoryError(SrVaeTilingTests.SR_MESSAGE)
                w, h = rgb_img.size
                return SimpleNamespace(
                    images=[Image.new("RGB", (w * upscale_factor, h * upscale_factor))]
                )

        engine = SimpleNamespace(
            pipe=None,
            sr_pipe=_SrPipe(),
            sr_low_vram_manager=None,
            device="cpu",
            last_inference_ms=None,
            last_edit_region=None,
            last_peak_vram_mb=None,
            emit_log=MagicMock(),
            _check_cancelled=MagicMock(),
            _is_cuda_oom=FiboTurboEngine._is_cuda_oom,
            log_oom_diagnostics=MagicMock(),
            molmo_model=None,
            molmo_model_id=None,
            unload_model=MagicMock(),
            unload_sr_model=MagicMock(),
            load_sr_model=MagicMock(),
            load_model=MagicMock(),
            flush_vram=MagicMock(),
        )
        out = upscaling.upscale_image(engine, Image.new("RGB", (12, 10)), scale_factor=2)
        self.assertEqual(out.size, (24, 20))
        self.assertEqual(calls, [832, 512])
        engine.log_oom_diagnostics.assert_not_called()

    def test_oom_is_diagnosed_before_fibo_is_reloaded(self):
        order = []

        class _SrPipe:
            class vae:
                tile_sample_min_size = 512
                tile_latent_min_size = 64

            def __call__(self, *args, **kwargs):
                raise torch.cuda.OutOfMemoryError(SrVaeTilingTests.SR_MESSAGE)

        engine = SimpleNamespace(
            pipe=object(),
            sr_pipe=_SrPipe(),
            sr_low_vram_manager=None,
            device="cpu",
            emit_log=MagicMock(),
            _check_cancelled=MagicMock(),
            _is_cuda_oom=FiboTurboEngine._is_cuda_oom,
            log_oom_diagnostics=lambda exc, context: order.append(("diag", context)),
            molmo_model=None,
            molmo_model_id=None,
            unload_model=MagicMock(),
            unload_sr_model=MagicMock(),
            load_sr_model=MagicMock(),
            load_model=lambda **kwargs: order.append("reload-fibo"),
            flush_vram=MagicMock(),
        )
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            upscaling.upscale_image(engine, Image.new("RGB", (12, 10)), scale_factor=2)
        self.assertEqual(order, [("diag", "l'agrandissement"), "reload-fibo"])


class UpscalingTests(unittest.TestCase):
    def test_is_sr_model_downloaded_checks_required_files_and_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(upscaling.is_sr_model_downloaded(tmp))
            with open(os.path.join(tmp, "model_index.json"), "w", encoding="utf-8") as f:
                f.write("{}")
            for comp in ("transformer", "vae"):
                comp_dir = os.path.join(tmp, comp)
                os.makedirs(comp_dir, exist_ok=True)
                with open(os.path.join(comp_dir, "config.json"), "w", encoding="utf-8") as f:
                    f.write("{}")
            self.assertFalse(upscaling.is_sr_model_downloaded(tmp))

            for comp in ("transformer", "vae"):
                weight_path = os.path.join(tmp, comp, "model.safetensors")
                with open(weight_path, "wb") as f:
                    f.write(b"\0" * (1024 * 1024 + 16))
            self.assertTrue(upscaling.is_sr_model_downloaded(tmp))

    def test_download_sr_model_downloads_once_automatically(self):
        engine = SimpleNamespace(
            emit_log=MagicMock(),
            resolve_token=MagicMock(return_value="hf_test"),
        )
        xet_disabled_during_call = []

        def fake_snapshot_download(**kwargs):
            del kwargs
            xet_disabled_during_call.append(
                bool(upscaling.hf_constants.HF_HUB_DISABLE_XET)
            )

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(
                upscaling, "snapshot_download", side_effect=fake_snapshot_download
            ) as mock_dl:
                upscaling.download_sr_model(engine, models_dir=tmp)
                mock_dl.assert_called_once()
                kwargs = mock_dl.call_args.kwargs
                self.assertEqual(kwargs["repo_id"], upscaling.SR_MODEL_ID)
                self.assertEqual(kwargs["local_dir"], tmp)
                self.assertEqual(kwargs["token"], "hf_test")
                self.assertEqual(
                    kwargs["allow_patterns"],
                    ["model_index.json", "transformer/*", "vae/*"],
                )
                self.assertEqual(kwargs["max_workers"], 2)
                self.assertEqual(xet_disabled_during_call, [True])

    def test_registry_discovers_kandinsky_sr_without_text_encoder(self):
        pipe = upscaling.KandinskyImageSRPipeline(
            transformer=_TinySRTransformer(num_blocks=4),
            vae=_TinyVAE(),
            tile_size=16,
            overlap=0.25,
        )
        registry = ModelRegistry(pipe, require_text_encoder=False).discover()
        self.assertEqual(len(registry.transformer_blocks), 4)
        self.assertIn("transformer.visual_embeddings", registry.registrations)
        self.assertIn("transformer.out_layer", registry.registrations)
        self.assertIn("vae", registry.registrations)
        self.assertNotIn("text_encoder", registry.registrations)

    def test_pipeline_produces_exact_x2_and_x4_dimensions_and_supports_cancel(self):
        pipe = upscaling.KandinskyImageSRPipeline(
            transformer=_TinySRTransformer(num_blocks=2),
            vae=_TinyVAE(),
            tile_size=16,
            overlap=0.25,
        )
        pipe._lampyre_execution_device = torch.device("cpu")
        src = Image.new("RGB", (10, 8), (120, 140, 160))

        out_x2 = pipe(src, upscale_factor=2).images[0]
        self.assertEqual(out_x2.size, (20, 16))

        out_x4 = pipe(src, upscale_factor=4).images[0]
        self.assertEqual(out_x4.size, (40, 32))

        def cancel_now():
            raise InterruptedError("Annulé")

        with self.assertRaises(InterruptedError):
            pipe(src, upscale_factor=2, cancel_check=cancel_now)

    def test_upscale_image_validates_scale_and_handoffs_vram_from_fibo2(self):
        calls = []

        def fake_sr_pipe(rgb_img, upscale_factor, cancel_check=None, progress_callback=None):
            if progress_callback:
                progress_callback(1, 1)
            w, h = rgb_img.size
            return SimpleNamespace(
                images=[Image.new("RGB", (w * upscale_factor, h * upscale_factor), (10, 20, 30))]
            )

        engine = SimpleNamespace(
            pipe=object(),
            sr_pipe=fake_sr_pipe,
            sr_low_vram_manager=None,
            device="cpu",
            last_inference_ms=None,
            last_edit_region=None,
            last_peak_vram_mb=None,
            emit_log=MagicMock(),
            _check_cancelled=MagicMock(),
            molmo_model=None,
            molmo_model_id=None,
            unload_model=lambda: calls.append("unload-fibo"),
            unload_sr_model=lambda: calls.append("unload-sr"),
            load_sr_model=MagicMock(),
            load_model=lambda **kwargs: calls.append(("load-fibo", kwargs)),
            flush_vram=MagicMock(),
        )

        rgba = Image.new("RGBA", (12, 10), (10, 20, 30, 128))
        rgba.info["dpi"] = (300, 300)

        with self.assertRaises(ValueError):
            upscaling.upscale_image(engine, rgba, scale_factor=3)

        out = upscaling.upscale_image(
            engine,
            rgba,
            scale_factor=2,
            settings={"auto_unload_idle": False},
        )
        self.assertEqual(out.size, (24, 20))
        self.assertEqual(out.mode, "RGBA")
        self.assertEqual(out.info.get("dpi"), (300, 300))
        self.assertEqual(calls[0:2], ["unload-fibo", "unload-sr"])
        self.assertEqual(calls[2][0], "load-fibo")
        self.assertEqual(calls[2][1]["settings"]["auto_unload_idle"], False)

    def test_upscale_image_can_defer_model_restore_after_success(self):
        calls = []

        def fake_sr_pipe(rgb_img, upscale_factor, **_kwargs):
            w, h = rgb_img.size
            return SimpleNamespace(
                images=[Image.new("RGB", (w * upscale_factor, h * upscale_factor))]
            )

        engine = SimpleNamespace(
            pipe=object(),
            sr_pipe=fake_sr_pipe,
            sr_low_vram_manager=None,
            device="cpu",
            last_inference_ms=None,
            last_edit_region=None,
            last_peak_vram_mb=None,
            emit_log=MagicMock(),
            _check_cancelled=MagicMock(),
            molmo_model=object(),
            molmo_model_id="allenai/Molmo2-4B",
            unload_model=lambda: calls.append("unload-fibo"),
            unload_sr_model=lambda: calls.append("unload-sr"),
            load_sr_model=MagicMock(),
            load_model=lambda **_kwargs: calls.append("load-fibo"),
            _load_molmo_encoder=lambda choice: calls.append(("load-molmo", choice)),
            flush_vram=MagicMock(),
        )

        out = upscaling.upscale_image(
            engine,
            Image.new("RGB", (12, 10)),
            scale_factor=2,
            defer_model_restore=True,
        )

        self.assertEqual(out.size, (24, 20))
        self.assertEqual(calls, ["unload-fibo", "unload-sr"])

    def test_upscale_restores_fibo_even_when_image_sr_fails(self):
        calls = []
        engine = SimpleNamespace(
            pipe=object(),
            sr_pipe=None,
            sr_low_vram_manager=None,
            device="cpu",
            molmo_model=None,
            molmo_model_id=None,
            emit_log=MagicMock(),
            _check_cancelled=MagicMock(),
            unload_model=lambda: calls.append("unload-fibo"),
            unload_sr_model=lambda: calls.append("unload-sr"),
            load_model=lambda **kwargs: calls.append("load-fibo"),
            flush_vram=MagicMock(),
        )

        def fail_loading(**_kwargs):
            calls.append("load-sr")
            raise RuntimeError("échec ImageSR")

        engine.load_sr_model = fail_loading

        with self.assertRaisesRegex(RuntimeError, "échec ImageSR"):
            upscaling.upscale_image(
                engine,
                Image.new("RGB", (12, 10)),
                scale_factor=2,
            )

        self.assertEqual(
            calls,
            ["unload-fibo", "load-sr", "unload-sr", "load-fibo"],
        )

    def test_apply_sr_memory_optimizations_uses_group_offload_like_fibo2(self):
        pipe = upscaling.KandinskyImageSRPipeline(
            transformer=_TinySRTransformer(num_blocks=2),
            vae=_TinyVAE(),
            tile_size=16,
            overlap=0.25,
        )
        engine = SimpleNamespace(
            device="cuda",
            _configure_vram_fraction=MagicMock(),
            _check_cancelled=MagicMock(),
        )
        offload_calls = []

        def fake_offload(module, **kwargs):
            offload_calls.append((module, kwargs))

        with patch.object(upscaling, "apply_group_offloading", side_effect=fake_offload):
            manager, mode = upscaling.apply_sr_memory_optimizations(
                engine,
                pipe,
                profile="6gb",
                settings={"low_vram_enabled": False},
                total_vram=6144.0,
                free_vram=5500.0,
                cuda_arch={"bf16_supported": True},
                notify=lambda _: None,
            )

        self.assertIsNone(manager)
        self.assertEqual(mode, "async_stream_offload (6gb)")
        self.assertTrue(pipe.vae.tiling_enabled)
        self.assertTrue(pipe.vae.slicing_enabled)
        self.assertEqual(len(offload_calls), 2)
        self.assertEqual(offload_calls[0][1]["offload_type"], "block_level")
        self.assertTrue(offload_calls[0][1]["use_stream"])
        self.assertEqual(offload_calls[1][1]["offload_type"], "leaf_level")


if __name__ == "__main__":
    unittest.main()
