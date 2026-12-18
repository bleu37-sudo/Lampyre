import json
import os
import tempfile
import unittest
from unittest.mock import patch

from backend import model_variants as mv


class VariantEligibilityTests(unittest.TestCase):
    def resolve(self, requested, **overrides):
        kwargs = {
            "profile": "12gb",
            "total_vram_mb": 12288,
            "bnb_available": True,
            "small_vram_active": True,
        }
        kwargs.update(overrides)
        return mv.resolve_effective_variant(requested, **kwargs)

    def test_official_and_unknown_values_stay_official(self):
        self.assertEqual(self.resolve("official"), ("official", None))
        self.assertEqual(self.resolve("bogus"), ("official", None))

    def test_nf4_variants_fall_back_when_not_safe(self):
        for overrides in (
            {"bnb_available": False},
            {"small_vram_active": False},
            {"profile": "6gb"},
            {"profile": "high"},
        ):
            with self.subTest(**overrides):
                variant, reason = self.resolve("hybrid_nf4", **overrides)
                self.assertEqual(variant, "official")
                self.assertTrue(reason)

    def test_full_nf4_requires_a_real_12gb_card(self):
        self.assertEqual(self.resolve("full_nf4"), ("full_nf4", None))
        self.assertEqual(self.resolve("full_nf4", profile="8gb", total_vram_mb=8192)[0], "hybrid_nf4")
        self.assertEqual(self.resolve("full_nf4", total_vram_mb=10240)[0], "hybrid_nf4")
        self.assertEqual(self.resolve("hybrid_nf4", profile="8gb", total_vram_mb=8192), ("hybrid_nf4", None))


class VariantPlanTests(unittest.TestCase):
    def test_plans_keep_official_fonts_and_flatten_nf4_paths(self):
        hybrid = {item.dest_path: item for item in mv.variant_file_plan("hybrid_nf4")}
        full = {item.dest_path: item for item in mv.variant_file_plan("full_nf4")}
        for plan in (hybrid, full):
            self.assertEqual(plan["fonts/DejaVuSans.ttf"].source, "official")
            self.assertEqual(plan["vae/diffusion_pytorch_model.safetensors"].source, "official")
            transformer = plan["transformer/diffusion_pytorch_model.safetensors"]
            self.assertEqual(transformer.source, "community")
            self.assertEqual(transformer.repo_path, "nf4/transformer/diffusion_pytorch_model.safetensors")
            self.assertEqual(transformer.expected_size, 4198296547)
        self.assertEqual(hybrid["text_encoder/model.safetensors"].source, "official")
        self.assertEqual(full["text_encoder/model.safetensors"].source, "community")
        self.assertEqual(mv.variant_file_plan("official"), [])

    def test_materialize_links_local_official_files_and_downloads_community_ones(self):
        small_sizes = {
            "COMMUNITY_TRANSFORMER_FILES": {
                "nf4/transformer/config.json": 4,
                "nf4/transformer/diffusion_pytorch_model.safetensors": 8,
            },
        }
        with tempfile.TemporaryDirectory() as root, patch.multiple(mv, **small_sizes):
            official = os.path.join(root, "official")
            for path in mv.OFFICIAL_SHARED_FILES + mv.OFFICIAL_TEXT_ENCODER_FILES:
                target = os.path.join(official, path)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target, "wb") as stream:
                    stream.write(b"official")
            calls = []

            def fake_download(repo_id, filename, revision=None, token=None):
                calls.append((repo_id, filename, revision))
                path = os.path.join(root, "hub", filename)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                size = mv.COMMUNITY_TRANSFORMER_FILES[filename]
                with open(path, "wb") as stream:
                    stream.write(b"x" * size)
                return path

            destination = os.path.join(root, "hybrid")
            counts = mv.materialize_variant(
                "hybrid_nf4", destination, official_dir=official, token=None,
                notify=lambda _msg: None, downloader=fake_download,
            )
            self.assertTrue(mv.is_variant_complete(destination, "hybrid_nf4"))
            self.assertEqual(counts["téléchargé"], 2)
            self.assertEqual(counts["lien"] + counts["copie"], len(mv.variant_file_plan("hybrid_nf4")))
            self.assertTrue(all(repo == mv.COMMUNITY_NF4_REPO for repo, _, _ in calls))
            self.assertTrue(all(rev == mv.COMMUNITY_NF4_REVISION for _, _, rev in calls))
            self.assertTrue(os.path.isfile(os.path.join(destination, "transformer", "config.json")))

            again = mv.materialize_variant(
                "hybrid_nf4", destination, official_dir=official, token=None,
                notify=lambda _msg: None, downloader=fake_download,
            )
            self.assertEqual(again["présent"], len(mv.variant_file_plan("hybrid_nf4")))

            os.remove(os.path.join(destination, "fonts", "DejaVuSans.ttf"))
            self.assertFalse(mv.is_variant_complete(destination, "hybrid_nf4"))

    def test_materialize_rejects_unexpected_community_file_sizes(self):
        sizes = {"COMMUNITY_TRANSFORMER_FILES": {"nf4/transformer/config.json": 4}}
        with tempfile.TemporaryDirectory() as root, patch.multiple(mv, **sizes), patch.object(
            mv, "OFFICIAL_SHARED_FILES", ()
        ), patch.object(mv, "OFFICIAL_TEXT_ENCODER_FILES", ()):
            def wrong_download(**kwargs):
                path = os.path.join(root, "wrong.json")
                with open(path, "wb") as stream:
                    stream.write(b"too long")
                return path

            with self.assertRaises(RuntimeError):
                mv.materialize_variant(
                    "hybrid_nf4", os.path.join(root, "dest"), official_dir=root, token=None,
                    notify=lambda _msg: None, downloader=wrong_download,
                )


class Nf4CacheTests(unittest.TestCase):
    def test_cache_is_valid_only_for_matching_source_and_versions(self):
        class FakeTransformer:
            def save_pretrained(self, directory, safe_serialization=True):
                with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as stream:
                    json.dump({}, stream)
                with open(os.path.join(directory, "diffusion_pytorch_model.safetensors"), "wb") as stream:
                    stream.write(b"weights")

        with tempfile.TemporaryDirectory() as root:
            official = os.path.join(root, "official")
            os.makedirs(os.path.join(official, "transformer"))
            shard = os.path.join(official, "transformer", "shard.safetensors")
            with open(shard, "wb") as stream:
                stream.write(b"bf16")
            cache = mv.nf4_cache_dir(root)
            manifest = mv.nf4_cache_manifest(official, bitsandbytes_version="0.51.0", diffusers_version="0.43.0")
            self.assertFalse(mv.is_nf4_cache_valid(cache, manifest))
            mv.write_nf4_cache(FakeTransformer(), cache, manifest)
            self.assertTrue(mv.is_nf4_cache_valid(cache, manifest))
            self.assertFalse(os.path.exists(cache + ".tmp"))

            newer_bnb = mv.nf4_cache_manifest(official, bitsandbytes_version="0.52.0", diffusers_version="0.43.0")
            self.assertFalse(mv.is_nf4_cache_valid(cache, newer_bnb))
            with open(shard, "wb") as stream:
                stream.write(b"updated bf16 weights")
            changed = mv.nf4_cache_manifest(official, bitsandbytes_version="0.51.0", diffusers_version="0.43.0")
            self.assertFalse(mv.is_nf4_cache_valid(cache, changed))

    def test_failed_save_leaves_no_partial_cache(self):
        class BrokenTransformer:
            def save_pretrained(self, directory, safe_serialization=True):
                raise OSError("disque plein")

        with tempfile.TemporaryDirectory() as root:
            cache = mv.nf4_cache_dir(root)
            with self.assertRaises(OSError):
                mv.write_nf4_cache(BrokenTransformer(), cache, {"source": [["a", 1, 1]]})
            self.assertFalse(os.path.exists(cache))
            self.assertFalse(os.path.exists(cache + ".tmp"))


class MolmoOffloadCleanupTests(unittest.TestCase):
    def test_unloading_molmo_removes_disk_offload(self):
        from backend import engine as engine_module

        with tempfile.TemporaryDirectory() as root:
            offload = os.path.join(root, "offload", "molmo")
            os.makedirs(offload)
            with open(os.path.join(offload, "layer.dat"), "wb") as stream:
                stream.write(b"poids")
            with patch.object(engine_module, "MOLMO_OFFLOAD_DIR", offload):
                engine = engine_module.FiboTurboEngine()
                engine.molmo_model = object()
                engine.unload_model()
            self.assertFalse(os.path.exists(offload))
            self.assertIsNone(engine.molmo_model)


if __name__ == "__main__":
    unittest.main()
