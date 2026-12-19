import base64
import io
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
from PIL import Image
import torch

from backend import server
from backend.low_vram.exceptions import ResolutionPolicyRequiredError


def image_b64(size=(2, 2), mode="RGB") -> str:
    buffer = io.BytesIO()
    Image.new(mode, size, (1, 2, 3)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def image_bytes(size=(2, 2), mode="RGB") -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, size, (1, 2, 3)).save(buffer, format="PNG")
    return buffer.getvalue()


class AuthErrorTests(unittest.TestCase):
    @staticmethod
    def hub_error(error_type, status_code):
        response = SimpleNamespace(status_code=status_code, headers={}, request=object())
        return error_type("hub failure", response=response)

    def test_huggingface_http_statuses_are_classified_precisely(self):
        self.assertTrue(server._is_auth_error(self.hub_error(GatedRepoError, 403)))
        self.assertTrue(server._is_auth_error(self.hub_error(RepositoryNotFoundError, 401)))
        self.assertTrue(server._is_auth_error(self.hub_error(HfHubHTTPError, 403)))
        self.assertFalse(server._is_auth_error(self.hub_error(HfHubHTTPError, 404)))

    def test_tokenizer_text_and_embedded_numbers_are_not_auth_errors(self):
        self.assertFalse(server._is_auth_error("Tokenizer error: token id 1401 is invalid"))
        self.assertFalse(server._is_auth_error("HTTP error 4039 while loading tokenizer"))
        self.assertTrue(server._is_auth_error("Hugging Face returned HTTP 401"))


class ServerEndpointTests(unittest.TestCase):
    def setUp(self):
        self.old_state = server._status_snapshot()
        self.old_config = server._config_cache
        self.old_pipe = server.engine.pipe
        server._config_cache = {
            "hf_token": "",
            "settings": dict(server.DEFAULT_SETTINGS),
        }
        server.engine.pipe = object()
        server._set_status(state="ready", processing=False)

        self.telemetry_patch = patch.object(
            server.engine, "get_vram_and_model_info", return_value={}
        )
        self.flush_patch = patch.object(server.engine, "flush_vram")
        self.telemetry_patch.start()
        self.flush_patch.start()
        self.client = TestClient(
            server.app,
            base_url="http://127.0.0.1:9876",
            raise_server_exceptions=False,
        )
        response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 200)

    def tearDown(self):
        self.telemetry_patch.stop()
        self.flush_patch.stop()
        server.engine.pipe = self.old_pipe
        server.engine.last_vhr_global_image = None
        server._config_cache = self.old_config
        with server._status_lock:
            server.status_state.clear()
            server.status_state.update(self.old_state)
        self.client.close()

    def edit_payload(self):
        encoded = image_b64()
        return {
            "image_b64": encoded,
            "mask_b64": encoded,
            "prompt": "modifier",
            "settings": {},
        }

    def describe_payload(self):
        return {
            "image_b64": image_b64(),
            "mask_b64": image_b64(),
        }

    def test_unready_model_returns_503(self):
        server.engine.pipe = None
        server._set_status(state="loading")
        self.assertEqual(self.client.post("/api/edit", json=self.edit_payload()).status_code, 503)
        self.assertEqual(
            self.client.post("/api/describe-region", json=self.describe_payload()).status_code,
            503,
        )
        self.assertEqual(
            self.client.post(
                "/api/enhance-prompt",
                json={"prompt": "Améliorer la lumière", "mode": "detailed"},
            ).status_code,
            503,
        )

    def test_status_advertises_and_serves_split_frontend_multipart(self):
        status = self.client.get("/api/status")
        self.assertTrue(status.json()["capabilities"]["multipart_images"])
        self.assertTrue(status.json()["capabilities"]["tile_progress"])
        self.assertIn(
            "global_then_hr_tiles", status.json()["capabilities"]["edit_modes"]
        )
        self.assertEqual(self.client.get("/styles.css").status_code, 200)
        for module in (
            "i18n.js",
            "api.js",
            "media.js",
            "versions-utils.js",
            "history.js",
            "versions.js",
            "settings.js",
            "processing.js",
            "prompt-editor.js",
        ):
            self.assertEqual(self.client.get(f"/{module}").status_code, 200)
        self.assertEqual(self.client.get("/app.js").status_code, 200)
        sound = self.client.get("/lampyre_fin_traitement.wav")
        self.assertEqual(sound.status_code, 200)
        self.assertEqual(sound.headers["content-type"], "audio/wav")

        with patch.object(
            server.engine,
            "edit_image",
            return_value=Image.new("RGB", (2, 2), (4, 5, 6)),
        ):
            response = self.client.post(
                "/api/edit-multipart",
                files={
                    "image": ("image.png", image_bytes(), "image/png"),
                    "mask": ("mask.png", image_bytes(), "image/png"),
                },
                data={"prompt": "modifier", "settings": "{}"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn("result_b64", response.json())

    def test_multipart_edit_oom_is_logged_with_diagnostics(self):
        message = (
            "CUDA out of memory. Tried to allocate 742.00 MiB. GPU 0 has a total capacity "
            "of 8.00 GiB of which 2.87 GiB is free. 2.80 GiB allowed; Of the allocated "
            "memory 3.95 GiB is allocated by PyTorch, and 186.22 MiB is reserved by "
            "PyTorch but unallocated."
        )
        snapshot = {
            "total_mb": 8192.0,
            "free_mb": 2939.0,
            "allocated_mb": 4045.0,
            "reserved_mb": 4231.0,
            "peak_mb": 4100.0,
        }
        with server._log_lock:
            server.log_buffer.clear()
        with patch.object(
            server, "_edit_decoded_images", side_effect=torch.cuda.OutOfMemoryError(message)
        ), patch("backend.hardware.cuda_memory_snapshot", return_value=snapshot):
            response = self.client.post(
                "/api/edit-multipart",
                files={
                    "image": ("image.png", image_bytes(), "image/png"),
                    "mask": ("mask.png", image_bytes(), "image/png"),
                },
                data={"prompt": "modifier", "settings": "{}"},
            )
        self.assertEqual(response.status_code, 500)
        self.assertIn("[OOM]", response.json()["detail"])
        with server._log_lock:
            logs = "\n".join(server.log_buffer)
        self.assertIn("[API /edit-multipart ERREUR]", logs)
        self.assertIn("[OOM] Diagnostic : Plafond de l'allocateur atteint", logs)

    def test_edit_api_forwards_global_hr_settings(self):
        request = self.edit_payload()
        request["settings"] = {
            "edit_mode": "global_then_hr_tiles",
            "hr_global_max_side": 896,
            "hr_diff_threshold": 19,
            "hr_tile_min_coverage": 0.025,
        }
        with patch.object(
            server.engine,
            "edit_image",
            return_value=Image.new("RGB", (2, 2), (4, 5, 6)),
        ) as edit:
            response = self.client.post("/api/edit", json=request)
        self.assertEqual(response.status_code, 200)
        forwarded = edit.call_args.kwargs["settings"]
        self.assertEqual(forwarded["edit_mode"], "global_then_hr_tiles")
        self.assertEqual(forwarded["hr_global_max_side"], 896)
        self.assertEqual(forwarded["hr_diff_threshold"], 19)
        self.assertEqual(forwarded["hr_tile_min_coverage"], 0.025)

    def test_edit_response_preserves_available_png_metadata(self):
        output = Image.new("RGB", (2, 2), (4, 5, 6))
        output.info["dpi"] = (300.0, 300.0)
        with patch.object(server.engine, "edit_image", return_value=output):
            response = self.client.post("/api/edit", json=self.edit_payload())
        self.assertEqual(response.status_code, 200)
        encoded = response.json()["result_b64"].split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as saved:
            self.assertAlmostEqual(saved.info["dpi"][0], 299.9994, places=3)
            self.assertEqual(saved.size, output.size)

    def test_edit_response_exposes_vhr_global_image_for_history(self):
        output = Image.new("RGB", (2, 2), (4, 5, 6))
        global_output = Image.new("RGB", (2, 2), (10, 20, 30))
        server.engine.last_vhr_global_image = global_output

        with patch.object(server.engine, "edit_image", return_value=output):
            response = self.client.post("/api/edit", json=self.edit_payload())

        self.assertEqual(response.status_code, 200)
        encoded = response.json()["vhr_global_b64"].split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as saved:
            self.assertEqual(saved.getpixel((0, 0)), (10, 20, 30))
            self.assertEqual(saved.size, (2, 2))
        self.assertEqual(response.json()["vhr_global_size"], [2, 2])
        server.engine.last_vhr_global_image = None

    def test_vhr_mask_proposals_are_serialized_and_can_be_approved(self):
        progress_id = "mask-choice"
        server._begin_tile_progress(progress_id)
        with server._status_lock:
            server.status_state["processing"] = True
        proposal = Image.new("RGB", (20, 10), (244, 63, 94))
        server._publish_tile_progress(progress_id, {
            "kind": "mask_proposals",
            "proposals": [{
                "index": 0,
                "id": "balanced",
                "label": "Équilibré",
                "coverage": 0.02,
                "box": [0, 0, 20, 10],
                "image": proposal,
            }],
        })

        snapshot = server._tile_progress_snapshot(progress_id, 0)
        self.assertTrue(snapshot["events"][0]["proposals"][0]["image_b64"].startswith(
            "data:image/jpeg;base64,"
        ))
        response = self.client.post("/api/edit/mask-approval", json={
            "progress_id": progress_id,
            "proposal_index": 0,
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(server._vhr_mask_selection_state["selected"], 0)

    def test_vhr_mask_proposals_mark_the_balanced_profile_as_recommended(self):
        events = []
        server._vhr_mask_selection_state["event"].set()
        server._vhr_mask_selection_state["selected"] = 1
        with patch.object(server, "_publish_tile_progress", lambda _id, event: events.append(event)):
            selected = server._await_vhr_mask_selection("reco", [
                {"index": 0, "id": "precise"},
                {"index": 1, "id": "balanced"},
                {"index": 2, "id": "context"},
            ])
        self.assertEqual(selected, 1)
        self.assertEqual(events[0]["recommended"], 1)

    def test_tile_progress_returns_incremental_encoded_patches(self):
        progress_id = "test-progress"
        server._begin_tile_progress(progress_id)
        server._publish_tile_progress(
            progress_id,
            {
                "kind": "plan",
                "image_size": [4, 4],
                "total": 1,
                "tiles": [{"index": 0, "box": [0, 0, 4, 4]}],
            },
        )
        server._publish_tile_progress(
            progress_id,
            {
                "kind": "tile",
                "index": 0,
                "completed": 1,
                "total": 1,
                "box": [0, 0, 4, 4],
                "image": Image.new("RGB", (4, 4), (5, 6, 7)),
            },
        )

        first = self.client.get(
            "/api/edit/progress",
            params={"progress_id": progress_id, "after": 0},
        )
        self.assertEqual(first.status_code, 200)
        payload = first.json()
        self.assertTrue(payload["matching"])
        self.assertEqual([event["kind"] for event in payload["events"]], ["plan", "tile"])
        self.assertTrue(payload["events"][1]["image_b64"].startswith("data:image/jpeg"))

        acknowledged = self.client.get(
            "/api/edit/progress",
            params={"progress_id": progress_id, "after": payload["next_sequence"]},
        )
        self.assertEqual(acknowledged.json()["events"], [])
        self.assertFalse(
            self.client.get(
                "/api/edit/progress",
                params={"progress_id": "another-render", "after": 0},
            ).json()["matching"]
        )

    def test_invalid_images_and_engine_value_errors_return_400(self):
        bad = self.edit_payload()
        bad["image_b64"] = "not base64"
        self.assertEqual(self.client.post("/api/edit", json=bad).status_code, 400)

        with patch.object(server.engine, "edit_image", side_effect=ValueError("masque vide")):
            self.assertEqual(
                self.client.post("/api/edit", json=self.edit_payload()).status_code,
                400,
            )
        with patch.object(
            server.engine, "describe_masked_region", side_effect=ValueError("zone invalide")
        ):
            self.assertEqual(
                self.client.post(
                    "/api/describe-region", json=self.describe_payload()
                ).status_code,
                400,
            )

    def test_http_conflicts_are_not_rewritten_as_500(self):
        with patch.object(
            server.engine,
            "edit_image",
            side_effect=HTTPException(status_code=409, detail="traitement annulé"),
        ):
            response = self.client.post("/api/edit", json=self.edit_payload())
        self.assertEqual(response.status_code, 409)

        with patch.object(
            server.engine,
            "describe_masked_region",
            side_effect=HTTPException(status_code=409, detail="GPU occupé"),
        ):
            response = self.client.post(
                "/api/describe-region", json=self.describe_payload()
            )
        self.assertEqual(response.status_code, 409)

    def test_resolution_policy_required_is_a_structured_422(self):
        estimate = {
            "native_work_mp": 1.0,
            "input_megapixels": 2.07,
            "resize_proposal": [1360, 768],
            "resolution_decision_required": True,
        }
        with patch.object(
            server.engine,
            "edit_image",
            side_effect=ResolutionPolicyRequiredError(estimate),
        ):
            response = self.client.post("/api/edit", json=self.edit_payload())
        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.json()["detail"]["code"],
            "RESOLUTION_POLICY_REQUIRED",
        )
        self.assertEqual(response.json()["detail"]["resize_proposal"], [1360, 768])

    def test_second_edit_returns_409_while_first_holds_gpu_lock(self):
        started = threading.Event()
        release = threading.Event()

        def slow_edit(**_kwargs):
            started.set()
            release.wait(timeout=5)
            return Image.new("RGB", (2, 2), (4, 5, 6))

        with patch.object(server.engine, "edit_image", side_effect=slow_edit):
            with ThreadPoolExecutor(max_workers=1) as executor:
                first = executor.submit(
                    self.client.post, "/api/edit", json=self.edit_payload()
                )
                self.assertTrue(started.wait(timeout=2))
                second = self.client.post("/api/edit", json=self.edit_payload())
                self.assertEqual(second.status_code, 409)
                description = self.client.post(
                    "/api/describe-region", json=self.describe_payload()
                )
                self.assertEqual(description.status_code, 409)
                release.set()
                self.assertEqual(first.result(timeout=2).status_code, 200)

    def test_reload_and_update_are_rejected_during_inference(self):
        acquired = server._inference_lock.acquire(blocking=False)
        self.assertTrue(acquired)
        try:
            with patch.object(server, "_save_cached_config") as save:
                reload_response = self.client.post(
                    "/api/settings",
                    json={"settings": {}, "reload_model": True},
                )
            self.assertEqual(reload_response.status_code, 409)
            save.assert_not_called()

            install_response = self.client.post("/api/update/install")
            self.assertEqual(install_response.status_code, 409)
        finally:
            server._inference_lock.release()

    def test_update_endpoint_returns_immediately_and_keeps_gpu_lock_in_background(self):
        callbacks = {}

        def start_update(**kwargs):
            callbacks.update(kwargs)
            return {"ok": True, "started": True, "message": "started"}

        with patch.object(
            server.updater, "start_download_and_apply", side_effect=start_update
        ):
            response = self.client.post("/api/update/install")
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.json()["started"])
            self.assertFalse(server._inference_lock.acquire(blocking=False))

            callbacks["before_download"]()
            server.engine.flush_vram.assert_called_once_with("mise à jour Lampyre")
            callbacks["on_finished"]({"ok": True})

        self.assertTrue(server._inference_lock.acquire(blocking=False))
        server._inference_lock.release()

    def test_session_token_host_and_origin_protect_bodyless_posts(self):
        anonymous = TestClient(
            server.app,
            base_url="http://127.0.0.1:9876",
            raise_server_exceptions=False,
        )
        try:
            self.assertEqual(anonymous.post("/api/flush-vram").status_code, 403)
        finally:
            anonymous.close()

        rejected = self.client.post(
            "/api/open-hf-browser",
            headers={"Origin": "http://evil.example"},
        )
        self.assertEqual(rejected.status_code, 403)

        wrong_host = TestClient(
            server.app,
            base_url="http://evil.example",
            raise_server_exceptions=False,
        )
        try:
            self.assertEqual(wrong_host.get("/api/status").status_code, 403)
        finally:
            wrong_host.close()

        header_client = TestClient(
            server.app,
            base_url="http://127.0.0.1:9876",
            raise_server_exceptions=False,
        )
        try:
            response = header_client.post(
                "/api/flush-vram",
                headers={"X-Lampyre-Session-Token": server.SESSION_TOKEN},
            )
            self.assertEqual(response.status_code, 200)
        finally:
            header_client.close()

    def test_request_body_and_decoded_pixel_limits_are_enforced(self):
        with patch.object(server, "MAX_REQUEST_BYTES", 32):
            response = self.client.post(
                "/api/flush-vram",
                json={"padding": "x" * 100},
            )
        self.assertEqual(response.status_code, 413)

        with patch.object(server, "MAX_IMAGE_PIXELS", 3):
            response = self.client.post("/api/edit", json=self.edit_payload())
        self.assertEqual(response.status_code, 400)
        self.assertIn("trop grande", response.json()["detail"])

    def test_prompt_enhancement_endpoints_validate_and_forward_requests(self):
        empty = self.client.post(
            "/api/enhance-prompt",
            json={"prompt": "  ", "mode": "detailed"},
        )
        self.assertEqual(empty.status_code, 400)

        invalid_mode = self.client.post(
            "/api/enhance-prompt",
            json={"prompt": "Rendre la peau naturelle", "mode": "other"},
        )
        self.assertEqual(invalid_mode.status_code, 400)

        missing_image = self.client.post(
            "/api/enhance-prompt",
            json={"prompt": "Fermer les yeux", "mode": "json"},
        )
        self.assertEqual(missing_image.status_code, 400)
        self.assertIn("image est requise", missing_image.json()["detail"])

        enhanced = {
            "analysis": "Plus de précision est nécessaire.",
            "enhanced_prompt": "Rendre la peau naturelle tout en conservant les pores.",
            "mode": "detailed",
            "valid_json": None,
            "duration_ms": 12.5,
        }
        with patch.object(
            server.engine, "enhance_prompt", return_value=enhanced
        ) as enhance:
            response = self.client.post(
                "/api/enhance-prompt",
                json={
                    "prompt": "Peau naturelle",
                    "mode": "detailed",
                    "language": "fr",
                    "image_b64": image_b64(),
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["enhanced_prompt"], enhanced["enhanced_prompt"])
        self.assertIsNotNone(enhance.call_args.kwargs["image"])
        self.assertEqual(enhance.call_args.kwargs["mode"], "detailed")

        with patch.object(
            server.engine, "enhance_prompt", return_value={
                **enhanced,
                "mode": "json",
                "enhanced_prompt": '{"edit_instruction":"peau naturelle"}',
                "valid_json": True,
            }
        ):
            multipart = self.client.post(
                "/api/enhance-prompt-multipart",
                files={"image": ("image.png", image_bytes(), "image/png")},
                data={"prompt": "Peau naturelle", "mode": "json", "language": "fr"},
            )
        self.assertEqual(multipart.status_code, 200)
        self.assertTrue(multipart.json()["valid_json"])

    def test_prompt_enhancement_returns_409_while_gpu_lock_is_held(self):
        acquired = server._inference_lock.acquire(blocking=False)
        self.assertTrue(acquired)
        try:
            response = self.client.post(
                "/api/enhance-prompt",
                json={"prompt": "Améliorer la lumière", "mode": "detailed"},
            )
            self.assertEqual(response.status_code, 409)
        finally:
            server._inference_lock.release()

    def test_large_image_resolution_metadata_does_not_upload_pixels(self):
        response = self.client.post(
            "/api/edit/estimate-resolution-metadata",
            json={
                "width": 8640,
                "height": 5760,
                "settings": {
                    "native_work_mp": 1.0,
                    "resolution_policy": "ask",
                },
            },
        )
        self.assertEqual(response.status_code, 200)
        estimate = response.json()
        self.assertTrue(estimate["resolution_decision_required"])
        self.assertEqual(estimate["original_size"], [8640, 5760])
        self.assertEqual(estimate["resize_proposal"][0] % 16, 0)
        self.assertEqual(estimate["resize_proposal"][1] % 16, 0)

    def test_large_image_defaults_cover_8k_and_local_uploads(self):
        self.assertGreaterEqual(server.MAX_IMAGE_PIXELS, 64_000_000)
        self.assertGreaterEqual(server.MAX_REQUEST_BYTES, 512 * 1024 * 1024)

    def test_status_uses_cached_config_between_saves(self):
        server._config_cache = None
        config = {
            "hf_token": "",
            "settings": dict(server.DEFAULT_SETTINGS),
        }
        with patch.object(server, "load_config", return_value=config) as load:
            first = self.client.get("/api/status")
            second = self.client.get("/api/status")
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        load.assert_called_once()

    def test_upscale_endpoints_support_json_and_multipart_and_validate_factor(self):
        status = self.client.get("/api/status").json()
        self.assertTrue(status["capabilities"]["upscale"])
        self.assertEqual(status["capabilities"]["upscale_factors"], [2, 4])

        with patch.object(
            server.engine,
            "upscale_image",
            return_value=Image.new("RGB", (4, 4), (7, 8, 9)),
        ) as mock_up:
            json_resp = self.client.post(
                "/api/upscale",
                json={"image_b64": image_b64((2, 2)), "scale_factor": 2, "settings": {}},
            )
            self.assertEqual(json_resp.status_code, 200)
            payload = json_resp.json()
            self.assertEqual(payload["width"], 4)
            self.assertEqual(payload["height"], 4)
            self.assertEqual(payload["scale_factor"], 2)
            self.assertIn("result_b64", payload)
            mock_up.assert_called_once()

        with patch.object(
            server.engine,
            "upscale_image",
            return_value=Image.new("RGB", (8, 8), (7, 8, 9)),
        ):
            mp_resp = self.client.post(
                "/api/upscale-multipart",
                files={"image": ("image.png", image_bytes((2, 2)), "image/png")},
                data={"scale_factor": "4", "settings": "{}"},
            )
            self.assertEqual(mp_resp.status_code, 200)
            self.assertEqual(mp_resp.json()["width"], 8)
            self.assertEqual(mp_resp.json()["scale_factor"], 4)

        bad_resp = self.client.post(
            "/api/upscale",
            json={"image_b64": image_b64((2, 2)), "scale_factor": 3, "settings": {}},
        )
        self.assertEqual(bad_resp.status_code, 400)

    def test_upscale_response_does_not_wait_for_background_model_restore(self):
        restore_started = threading.Event()
        allow_restore = threading.Event()
        restore_finished = threading.Event()

        def fake_upscale(**kwargs):
            self.assertTrue(kwargs["defer_model_restore"])
            server.engine.pipe = None
            return Image.new("RGB", (4, 4), (7, 8, 9))

        def slow_restore(**_kwargs):
            restore_started.set()
            self.assertTrue(allow_restore.wait(2))
            server.engine.pipe = object()
            restore_finished.set()

        try:
            with (
                patch.object(server.engine, "upscale_image", side_effect=fake_upscale),
                patch.object(server.engine, "load_model", side_effect=slow_restore),
            ):
                response = self.client.post(
                    "/api/upscale",
                    json={
                        "image_b64": image_b64((2, 2)),
                        "scale_factor": 2,
                        "settings": {},
                    },
                )

            self.assertEqual(response.status_code, 200)
            self.assertTrue(restore_started.wait(1))
            self.assertFalse(restore_finished.is_set())
            self.assertTrue(response.json()["models_restoring"])
            self.assertTrue(server._status_snapshot()["models_restoring"])
        finally:
            allow_restore.set()
            self.assertTrue(restore_finished.wait(2))


if __name__ == "__main__":
    unittest.main()
