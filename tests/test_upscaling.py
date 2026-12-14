import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
from PIL import Image

from backend import upscaling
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
