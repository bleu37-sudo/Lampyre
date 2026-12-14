import hashlib
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest.mock import patch

from backend.updater import MAX_ARCHIVE_SIZE, Updater


class Response:
    def __init__(self, data=b"", headers=None):
        self._stream = io.BytesIO(data)
        self.headers = headers or {}

    def read(self, size=-1):
        return self._stream.read(size)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


def complete_release_files(root: Path, marker: str = "new"):
    (root / "backend").mkdir(parents=True)
    (root / "backend" / "prompts").mkdir(parents=True)
    (root / "frontend").mkdir(parents=True)
    (root / "launcher.py").write_text(f"# {marker}", encoding="utf-8")
    (root / "backend" / "server.py").write_text(f"# {marker}", encoding="utf-8")
    (root / "frontend" / "index.html").write_text(marker, encoding="utf-8")
    (root / "frontend" / "styles.css").write_text("/* marker */", encoding="utf-8")
    (root / "frontend" / "app.js").write_text("// marker", encoding="utf-8")
    (root / "frontend" / "prompt-editor.js").write_text("// marker", encoding="utf-8")
    (root / "backend" / "prompts" / "prompt_to_json.md").write_text(
        "Prompt template marker", encoding="utf-8"
    )
    for module in (
        "api.js",
        "media.js",
        "versions-utils.js",
        "history.js",
        "versions.js",
        "settings.js",
    ):
        (root / "frontend" / module).write_text("// marker", encoding="utf-8")
    sound = root / "frontend" / "lampyre_fin_traitement.wav"
    sound.parent.mkdir(parents=True, exist_ok=True)
    sound.write_bytes(f"sound-{marker}".encode())
    (root / "Lancer_Lampyre.bat").write_text(f"@echo off\r\nrem {marker}\r\n", encoding="utf-8")
    (root / "VERSION").write_text("9.9.9", encoding="utf-8")


def make_archive(root: Path, files_root: Path) -> bytes:
    archive_path = root / "release.zip"
    with zipfile.ZipFile(archive_path, "w") as package:
        for source in files_root.rglob("*"):
            if source.is_file():
                package.write(source, source.relative_to(files_root))
    return archive_path.read_bytes()


class UpdaterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.root = Path(self.temporary.name)
        self.app = self.root / "app"
        self.app.mkdir()
        complete_release_files(self.app, "old")
        (self.app / "VERSION").write_text("1.0.0", encoding="utf-8")
        (self.app / "data").mkdir(exist_ok=True)
        self.updater = Updater(str(self.app))

    def tearDown(self):
        self.temporary.cleanup()

    def test_check_uses_release_tag_and_selects_checksum(self):
        release = {
            "version": "2.4.0",
            "download_url": "https://example.test/lampyre.zip",
            "checksum_url": "https://example.test/lampyre.zip.sha256",
            "expected_sha256": "",
            "release_url": "https://example.test/release/2.4.0",
        }
        with patch.object(self.updater, "_release_details", return_value=release), patch.object(
            self.updater, "_branch_details"
        ) as branch_details:
            status = self.updater.check()

        self.assertEqual(status["latest_version"], "2.4.0")
        self.assertTrue(status["update_available"])
        self.assertEqual(self.updater.checksum_url, release["checksum_url"])
        branch_details.assert_not_called()

    def test_release_details_reads_tag_instead_of_branch_version(self):
        payload = {
            "tag_name": "v2.5.0",
            "zipball_url": "https://example.test/source.zip",
            "html_url": "https://example.test/release/2.5.0",
            "assets": [
                {
                    "name": "lampyre.zip",
                    "browser_download_url": "https://example.test/lampyre.zip",
                    "digest": "sha256:" + "b" * 64,
                }
            ],
        }
        with patch.object(
            self.updater,
            "_urlopen",
            return_value=Response(json.dumps(payload).encode("utf-8")),
        ):
            details = self.updater._release_details()
        self.assertEqual(details["version"], "2.5.0")
        self.assertEqual(details["expected_sha256"], "b" * 64)

    def test_check_falls_back_to_branch_version_when_release_missing(self):
        branch = {
            "version": "1.2.0",
            "branch": "main",
            "download_url": "https://example.test/lampyre.zip",
            "checksum_url": "https://example.test/lampyre.zip.sha256",
        }
        with patch.object(
            self.updater,
            "_release_details",
            side_effect=urllib.error.HTTPError(
                "https://example.test/releases/latest", 404, "missing", {}, None
            ),
        ), patch.object(self.updater, "_branch_details", return_value=branch):
            status = self.updater.check()

        self.assertEqual(status["latest_version"], "1.2.0")
        self.assertTrue(status["update_available"])
        self.assertTrue(self.updater.checksum_required)
        self.assertEqual(
            self.updater.checksum_url,
            "https://example.test/lampyre.zip.sha256",
        )

    def test_check_preserves_downloading_during_concurrent_request(self):
        self.updater.downloading = True
        with patch.object(
            self.updater,
            "_release_details",
            return_value={
                "version": "1.1.0",
                "download_url": "https://example.test/lampyre.zip",
                "checksum_url": "",
                "expected_sha256": "a" * 64,
                "release_url": "https://example.test/release",
            },
        ):
            status = self.updater.check()
        self.assertTrue(status["downloading"])

    def test_second_download_is_rejected_while_first_is_locked(self):
        self.updater.downloading = True
        with patch.object(self.updater, "check") as check:
            result = self.updater.download_and_apply()
        self.assertFalse(result["ok"])
        self.assertIn("déjà en cours", result["error"])
        check.assert_not_called()

    def test_async_download_returns_while_background_install_is_running(self):
        worker_started = threading.Event()
        release_worker = threading.Event()
        worker_finished = threading.Event()

        def install():
            worker_started.set()
            release_worker.wait(timeout=2)
            with self.updater.lock:
                self.updater.downloading = False
                self.updater.pending_restart = True
            return {"ok": True, "restart_required": True}

        with patch.object(
            self.updater,
            "_download_and_apply_reserved",
            side_effect=install,
        ):
            result = self.updater.start_download_and_apply(
                on_finished=lambda _result: worker_finished.set()
            )
            self.assertTrue(result["started"], result)
            self.assertTrue(worker_started.wait(timeout=1))
            self.assertTrue(self.updater.status()["downloading"])
            release_worker.set()
            self.assertTrue(worker_finished.wait(timeout=1))

        self.assertTrue(self.updater.status()["pending_restart"])
        self.assertFalse(self.updater.status()["downloading"])

    def test_async_download_reports_thread_start_failure_and_clears_busy_state(self):
        with patch("backend.updater.threading.Thread.start", side_effect=OSError("no thread")):
            result = self.updater.start_download_and_apply()

        self.assertFalse(result["ok"])
        self.assertIn("no thread", result["error"])
        self.assertFalse(self.updater.status()["downloading"])
        self.assertEqual(self.updater.status()["error"], "no thread")

    def test_download_rejects_content_length_before_writing(self):
        opened = []

        def urlopen(_url):
            opened.append(True)
            return Response(headers={"Content-Length": str(MAX_ARCHIVE_SIZE + 1)})

        target = self.root / "archive.zip"
        with patch.object(self.updater, "_urlopen", side_effect=urlopen):
            with self.assertRaisesRegex(RuntimeError, "trop volumineuse"):
                self.updater._download_archive("https://example.test/archive", target)
        self.assertFalse(target.exists())

    def test_download_rejects_incomplete_content(self):
        data = b"short"
        target = self.root / "archive.zip"
        with patch.object(
            self.updater,
            "_urlopen",
            return_value=Response(data, {"Content-Length": "100"}),
        ):
            with self.assertRaisesRegex(RuntimeError, "incomplet"):
                self.updater._download_archive("https://example.test/archive", target)

    def test_download_and_apply_rejects_wrong_sha256_without_changing_app(self):
        package_root = self.root / "package"
        package_root.mkdir()
        complete_release_files(package_root)
        archive = make_archive(self.root, package_root)
        self.updater.download_url = "https://example.test/lampyre.zip"
        self.updater.latest_version = "9.9.9"
        self.updater.expected_sha256 = "0" * 64
        with patch.object(
            self.updater, "_urlopen", return_value=Response(
                archive, {"Content-Length": str(len(archive))}
            )
        ):
            result = self.updater.download_and_apply()

        self.assertFalse(result["ok"])
        self.assertIn("SHA256", result["error"])
        self.assertEqual((self.app / "VERSION").read_text(encoding="utf-8"), "1.0.0")

    def test_download_and_apply_rejects_zip_slip_before_extraction(self):
        archive_path = self.root / "malicious.zip"
        with zipfile.ZipFile(archive_path, "w") as package:
            package.writestr("../outside.txt", "bad")
        archive = archive_path.read_bytes()
        self.updater.download_url = "https://example.test/lampyre.zip"
        self.updater.expected_sha256 = hashlib.sha256(archive).hexdigest()
        with patch.object(
            self.updater, "_urlopen", return_value=Response(
                archive, {"Content-Length": str(len(archive))}
            )
        ):
            result = self.updater.download_and_apply()
        self.assertFalse(result["ok"])
        self.assertIn("chemin invalide", result["error"])
        self.assertFalse((self.root / "outside.txt").exists())

    def test_release_without_any_sha256_is_rejected(self):
        self.updater.download_url = "https://example.test/lampyre.zip"
        self.updater.checksum_required = True
        result = self.updater.download_and_apply()
        self.assertFalse(result["ok"])
        self.assertIn("SHA256", result["error"])

    def test_successful_update_removes_obsolete_manifest_file_but_keeps_data(self):
        package_root = self.root / "package"
        package_root.mkdir()
        complete_release_files(package_root)
        archive = make_archive(self.root, package_root)
        obsolete = self.app / "backend" / "obsolete.py"
        obsolete.write_text("obsolete", encoding="utf-8")
        private = self.app / "data" / "config.json"
        private.write_text("{}", encoding="utf-8")
        manifest = self.app / "data" / ".lampyre-installed-files.json"
        old_files = [
            "launcher.py",
            "VERSION",
            "backend/server.py",
            "backend/obsolete.py",
            "frontend/index.html",
            "Lancer_Lampyre.bat",
        ]
        manifest.write_text(json.dumps({"files": old_files}), encoding="utf-8")

        self.updater.download_url = "https://example.test/lampyre.zip"
        self.updater.expected_sha256 = hashlib.sha256(archive).hexdigest()
        with patch.object(
            self.updater, "_urlopen", return_value=Response(
                archive, {"Content-Length": str(len(archive))}
            )
        ):
            result = self.updater.download_and_apply()

        self.assertTrue(result["ok"], result)
        self.assertFalse(obsolete.exists())
        self.assertTrue(private.exists())
        self.assertEqual(
            (self.app / "frontend" / "lampyre_fin_traitement.wav").read_bytes(),
            b"sound-new",
        )
        self.assertEqual((self.app / "VERSION").read_text(encoding="utf-8"), "9.9.9")
        recorded = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        self.assertNotIn("backend/obsolete.py", recorded)

    def test_first_update_bootstraps_manifest_from_previous_archive(self):
        previous_root = self.root / "previous"
        previous_root.mkdir()
        complete_release_files(previous_root)
        (previous_root / "backend" / "obsolete.py").parent.mkdir(
            parents=True, exist_ok=True
        )
        (previous_root / "backend" / "obsolete.py").write_text(
            "obsolete", encoding="utf-8"
        )
        previous_archive = make_archive(self.root, previous_root)
        (self.app / "lampyre.zip").write_bytes(previous_archive)
        obsolete = self.app / "backend" / "obsolete.py"
        obsolete.write_text("obsolete", encoding="utf-8")

        package_root = self.root / "package"
        package_root.mkdir()
        complete_release_files(package_root)
        archive = make_archive(self.root, package_root)
        self.updater.download_url = "https://example.test/lampyre.zip"
        self.updater.expected_sha256 = hashlib.sha256(archive).hexdigest()
        with patch.object(
            self.updater,
            "_urlopen",
            return_value=Response(
                archive, {"Content-Length": str(len(archive))}
            ),
        ):
            result = self.updater.download_and_apply()

        self.assertTrue(result["ok"], result)
        self.assertFalse(obsolete.exists())

    def test_atomic_update_rolls_back_all_changed_files_on_failure(self):
        package_root = self.root / "package"
        package_root.mkdir()
        complete_release_files(package_root)
        (package_root / "extra.txt").write_text("new", encoding="utf-8")
        archive = make_archive(self.root, package_root)
        old_launcher = (self.app / "launcher.py").read_text(encoding="utf-8")
        self.updater.download_url = "https://example.test/lampyre.zip"
        self.updater.expected_sha256 = hashlib.sha256(archive).hexdigest()

        real_replace = os.replace

        def fail_one_new_file(source, destination):
            if Path(source).name.endswith(".lampyre-new") and Path(source).name == ".server.py.lampyre-new":
                raise OSError("simulated replacement failure")
            return real_replace(source, destination)

        with patch.object(
            self.updater, "_urlopen", return_value=Response(
                archive, {"Content-Length": str(len(archive))}
            )
        ), patch("backend.updater.os.replace", side_effect=fail_one_new_file):
            result = self.updater.download_and_apply()

        self.assertFalse(result["ok"])
        self.assertEqual((self.app / "launcher.py").read_text(encoding="utf-8"), old_launcher)
        self.assertEqual((self.app / "VERSION").read_text(encoding="utf-8"), "1.0.0")
        self.assertFalse((self.app / "extra.txt").exists())

    def test_batch_is_copied_while_active_and_restarts_via_exit_code_three(self):
        batch = Path("Lancer_Lampyre.bat").read_text(encoding="utf-8")
        launcher = Path("launcher.py").read_text(encoding="utf-8")
        self.assertIn("Lancer_Lampyre.active.bat", batch)
        self.assertIn(".lampyre_ready", batch)
        self.assertIn("REQUIREMENTS_HASH", batch)
        self.assertIn("if %APP_EXIT% EQU 3", batch)
        self.assertIn('call "%APP_DIR%\\Lancer_Lampyre.bat"', batch)
        self.assertIn('"torch==%TORCH_VERSION%" "torchvision==%TORCHVISION_VERSION%"', batch)
        self.assertIn("RESTART_EXIT_CODE", launcher)


if __name__ == "__main__":
    unittest.main()
